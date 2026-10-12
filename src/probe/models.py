import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel, Trainer, TrainingArguments
from torch.utils.data import Dataset, DataLoader
from joblib import Parallel, delayed
from tqdm import tqdm
import numpy as np
import pandas as pd


# Which embedding row each screen reads. A row is one assay context, and screens share one only
# when they are also the same experiment: VX09's labels are one run under different QC filters,
# and VX25 is that assay with the other deaminase, so they all read row 6. VX0B, VX01 and VX14 are
# separate experiments, so VX14 takes a row of its own rather than borrowing VX09's level.
#
# VX0B and VX01 share one: they are the same g2000 library, processed the same way, and after the
# better-measured editors are taken from the primary screens VX01 contributes two editors over a
# few hundred rows -- not enough to pay for a scalar and a ceiling of its own.
SCREEN_MAP = {
    'bld_5pmol': 1, 'bld_1pmol': 9, 'bld_02pmol': 10, 'bld_plasmid_10d': 11,
    'VX09-HQ': 6, 'VX09-HQ-se': 6, 'VX09-HQ-se-allpos': 6, 'VX25': 6, 'VX38-allpos': 6,
    'VX0B': 12, 'VX01': 12, 'VX14-HQ-se': 14, 'VX14-HQ-se-allpos': 14,
    'VX35-hek': 8, 'VX38': 8,
}

# mRNA dose, in pmol, for the screens that are the same assay run at a different dose. These
# three stop being three independent labels: they share one scalar and are told apart by the
# dose, so the dose response is a slope rather than three free numbers, and a dose the model
# never saw still lands somewhere sensible.
#
# Plasmid delivery is deliberately absent. It is a change of delivery, not a dose point, and
# it is the arm with a visibly different ceiling.
SCREEN_DOSE_PMOL = {'bld_5pmol': 5.0, 'bld_1pmol': 1.0, 'bld_02pmol': 0.2}


def screen_families():
    """Which scalar each screen row reads, and the log10 dose it carries.

    The dose screens share one scalar; every other row keeps its own. A row outside the dose
    family carries log10 dose 0.0, so `scalar + slope * log10_dose` collapses to its own
    scalar and one expression serves both kinds of screen without a branch. 1 pmol is the
    natural origin -- log10(1) = 0 -- so the shared scalar is the 1 pmol level and the slope
    is what a tenfold change in dose costs.

    Returns (family index per screen row, log10 dose per screen row).
    """
    n_screens = max(SCREEN_MAP.values()) + 1
    dose_rows = {}
    for name, pmol in SCREEN_DOSE_PMOL.items():
        row = SCREEN_MAP[name]
        assert dose_rows.setdefault(row, pmol) == pmol, (
            f'screens sharing embedding row {row} disagree on the dose: {name}')
    shared = min(dose_rows)
    for name, row in SCREEN_MAP.items():
        assert row not in dose_rows or name in SCREEN_DOSE_PMOL, (
            f'{name} shares a row with a dose screen but carries no dose')

    family = [shared if row in dose_rows else row for row in range(n_screens)]
    dense = {f: i for i, f in enumerate(sorted(set(family)))}

    log_dose = [0.0] * n_screens
    for row, pmol in dose_rows.items():
        log_dose[row] = math.log10(pmol)
    return [dense[f] for f in family], log_dose

# Where a screen's learned ceiling starts. Read as the fraction of the library that could be
# edited at all: plasmid delivery leaves part of the population untransfected. The ceiling is
# learned, so this only says where the fit begins.
SCREEN_CEILING = {'bld_plasmid_10d': 0.5}

# Where a screen has no measured ceiling, start it just below 1.0 rather than at it: the
# ceiling is learned through a sigmoid, and 1.0 is only reachable in the limit.
_CEILING_DEFAULT = 0.99

def _logit(p):
    return float(np.log(p / (1.0 - p)))


DEAMINASE_MAP = {'ABEmax': 0, 'ABE8e': 1}

NUC_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'a': 0, 'c': 1, 'g': 2, 't': 3}

def string_to_indices(seq, length):
    indices = [NUC_TO_IDX[nuc] for nuc in seq[:length]]
    return indices


class BaseEditorDataset(Dataset):
    """Every column parsed once at construction; __getitem__ is then pure indexing.

    Parsing per row instead -- an `.iloc` lookup, a `.loc` into the editor table, two sequence
    parses and seven tensor constructions on every access -- costs more per epoch than the
    forward pass of a model this small, which makes batch size and core count nearly irrelevant.
    """

    def __init__(self, data, editors, variant_list, spacer_len=20, pam_len=4, device='cpu'):
        self.data = data
        # `screen` is required only by callers that go through forward. The editor score is
        # read before any screen is applied, so `score_all` builds a dataset without one
        # rather than making its callers invent a label whose value is then discarded.
        assert {'editor', 'PAM', 'spacer', 'edit_position', 'deaminase'}.issubset(data.columns), f'data columns: {data.columns}'
        assert {'editor', 'cas9_variant'}.issubset(editors.columns), f'editors columns: {editors.columns}'
        self.device = device
        variant_to_idx = {variant: idx for idx, variant in enumerate(variant_list)}

        # An editor the catalog does not place on a cas9_variant in `variant_list` has no
        # embedding row, and defaulting it to row 0 would predict it as SpCas9 -- a wrong answer
        # that correlates well enough in aggregate to go unnoticed. Name the editors instead.
        editor_to_variant = editors.fillna('').set_index('editor')['cas9_variant']
        variants = data['editor'].map(editor_to_variant).map(variant_to_idx)
        unresolved = sorted(set(data['editor'][variants.isna()]))
        assert not unresolved, (
            f'{len(unresolved)} editor(s) do not resolve to a cas9_variant in this '
            f"checkpoint's variant_list ({len(variant_to_idx)} entries): {unresolved[:8]}")
        self._cas9_variant = variants.to_numpy(dtype=np.int64)

        self._pam = np.stack(data['PAM'].map(lambda s: string_to_indices(s, pam_len)).to_numpy()).astype(np.int64)
        self._spacer = np.stack(data['spacer'].map(lambda s: string_to_indices(s, spacer_len)).to_numpy()).astype(np.int64)
        self._edit_pos = data['edit_position'].to_numpy(dtype=np.int64) - 1
        self._deaminase = data['deaminase'].map(DEAMINASE_MAP).to_numpy(dtype=np.int64)
        if 'screen' in data.columns:
            screen = data['screen'].map(SCREEN_MAP)
            unknown = sorted(set(data['screen'][screen.isna()]))
            assert not unknown, f'not screens this checkpoint serves: {unknown[:8]}'
            self._screen = screen.to_numpy(dtype=np.int64)
        else:
            self._screen = None

        # A NaN edit_rate means "no label", which is what the prediction frames carry. Emitting
        # it as a label made the loss NaN -- silently so for a loss that does not validate its
        # target, and as a hard error for one that does. Labels stay per row because a frame can
        # be partly labelled, so the mask is kept rather than the column's presence alone.
        if 'edit_rate' in data.columns:
            self._labels = data['edit_rate'].to_numpy(dtype=np.float64)
            self._has_label = ~np.isnan(self._labels)
        else:
            self._labels = None
            self._has_label = np.zeros(len(data), dtype=bool)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = {
            "pam": torch.as_tensor(self._pam[idx], device=self.device),
            "cas9_variant": torch.as_tensor(self._cas9_variant[idx], device=self.device),
            "spacer": torch.as_tensor(self._spacer[idx], device=self.device),
            "edit_pos": torch.as_tensor(self._edit_pos[idx], device=self.device),
            "deaminase": torch.as_tensor(self._deaminase[idx], device=self.device),
        }
        if self._screen is not None:
            item['screen'] = torch.as_tensor(self._screen[idx], device=self.device)
        if self._has_label[idx]:
            item['labels'] = torch.as_tensor(self._labels[idx], dtype=torch.float, device=self.device)
        return item
# BaseEditorConfig with variant support
class BaseEditorConfig(PretrainedConfig):
    model_type = "baseeditor"
    def __init__(
        self,
        variant_list=[],
        # Module sizes. pam_len is 4: the PAM library is a 256-member NNNN plate.
        pam_nt_emb_dim=16, cas9_emb_dim=32,
        pam_cas9_hidden_size=32, pam_cas9_num_layers=4,
        pam_cas9_emb_dim=8,
        spacer_nt_emb_dim=8, spacer_pos_emb=4, edit_pos_emb_dim=4, deam_emb_dim=16,
        deam_hidden_size=16, deam_num_layers=2, cnn_hidden_size=4, cnn_num_layers=2,
        editor_hidden_size=16, editor_num_layers=2, spacer_len=20, pam_len=4,
        # One number per screen. The screen MLP behind it still lets the correction bend with
        # the editor score, so a scalar gives up capacity, not the interaction.
        screen_emb_dim=1, screen_hidden_size=8, screen_num_layers=3,
        activation='relu', cnn_activation='relu', cnn_kernel_size=3, dropout=0.0,
        use_layer_norm=False, do_init_weights=False,
        # Unused by the modules below; accepted so an older checkpoint's config still loads.
        editor_emb_dim=16, attention_num_heads=1, attention_dim=16, variant_attention_dim=16,
        trained_screen_rows=None,
        **kwargs
    ):
        super().__init__(**kwargs)
        # Architecture switches, kept selectable because they were swept.
        self.activation = activation
        self.cnn_activation = cnn_activation
        self.cnn_kernel_size = cnn_kernel_size
        self.dropout = dropout
        self.use_layer_norm = use_layer_norm
        self.do_init_weights = do_init_weights
        # PAM-Cas9 model
        self.variant_list = variant_list
        self.num_cas9_variants = len(self.variant_list)
        self.pam_nt_emb_dim = pam_nt_emb_dim
        self.cas9_emb_dim = cas9_emb_dim
        self.pam_cas9_hidden_size = pam_cas9_hidden_size
        self.pam_cas9_num_layers = pam_cas9_num_layers
        self.pam_cas9_emb_dim = pam_cas9_emb_dim
        self.attention_num_heads = attention_num_heads
        self.attention_dim = attention_dim
        self.variant_attention_dim = variant_attention_dim
        # Deaminase
        self.spacer_nt_emb_dim = spacer_nt_emb_dim
        self.spacer_pos_emb = spacer_pos_emb
        self.edit_pos_emb_dim = edit_pos_emb_dim
        self.deam_hidden_size = deam_hidden_size
        self.deam_num_layers = deam_num_layers
        self.deam_emb_dim = deam_emb_dim
        self.cnn_hidden_size = cnn_hidden_size
        self.cnn_num_layers = cnn_num_layers
        # Editor model
        self.editor_hidden_size = editor_hidden_size
        self.editor_num_layers = editor_num_layers
        self.spacer_len = spacer_len
        self.pam_len = pam_len
        self.screen_emb_dim = screen_emb_dim
        # Two-stage head. editor_emb_dim is the width of the screen-independent editor
        # representation; screen_hidden_size/screen_num_layers size the head that mixes it
        # with the screen embedding.
        self.editor_emb_dim = editor_emb_dim
        self.screen_hidden_size = screen_hidden_size
        self.screen_num_layers = screen_num_layers

        # The label maps, carried in the config so they travel with the weights.
        #
        # Everything the weights index is an integer: a screen is a row of the embedding table,
        # a deaminase is 0 or 1. Which name each index means lives in this module -- but a
        # consumer loads config.json and model.safetensors and never imports it, so without
        # these it has no way to check that the names it is about to pass mean the rows the
        # weights were fitted with. A disagreeing map returns a number rather than an error.
        #
        # Defaults rather than arguments: they are properties of this module, so a checkpoint
        # written by it is self-describing and nothing has to stamp them in afterwards. An
        # older checkpoint whose config.json predates them loads with the current values.
        self.screen_map = dict(sorted(SCREEN_MAP.items()))
        self.screen_ceiling_init = dict(sorted(SCREEN_CEILING.items()))
        self.screen_dose_pmol = dict(sorted(SCREEN_DOSE_PMOL.items()))
        self.deaminase_map = dict(sorted(DEAMINASE_MAP.items()))
        # Which rows some stage has fitted. Stage-dependent, so train.py sets it before saving;
        # empty here because a bare config cannot know which stage it belongs to.
        self.trained_screen_rows = trained_screen_rows or []


class ModelPamCas9(PreTrainedModel):
    """PAM and Cas9 variant -> an 8-dim scaffold embedding.

    A categorical embedding per Cas9 variant, not a genotype vector with cross-attention over
    mutations: the variant identity carries the PAM-determining mutations.

    A scaffold's dead and nickase builds share a cas9_variant and are therefore one input here,
    so the fit sees their average.
    """
    config_class = BaseEditorConfig

    def __init__(self, config: BaseEditorConfig):
        super().__init__(config)
        self.pam_nt_embedding = nn.Embedding(4, config.pam_nt_emb_dim)
        pam_embedding_dim = config.pam_len * config.pam_nt_emb_dim
        # Sized from the variant list the split was built with, not a module constant:
        # which variants exist is a property of the editors this run trains on.
        self.cas9_embedding = nn.Embedding(config.num_cas9_variants, config.cas9_emb_dim)

        mlp_in_dim = pam_embedding_dim + config.cas9_emb_dim
        layers = []
        for _ in range(config.pam_cas9_num_layers):
            layers += [nn.Linear(mlp_in_dim, config.pam_cas9_hidden_size), nn.ReLU()]
            mlp_in_dim = config.pam_cas9_hidden_size
        layers.append(nn.Linear(mlp_in_dim, config.pam_cas9_emb_dim))
        self.mlp = nn.Sequential(*layers)
        self.init_weights()

    def forward(self, pam, cas9_variant):
        pam_emb = self.pam_nt_embedding(pam).view(pam.size(0), -1)
        cas9_emb = self.cas9_embedding(cas9_variant)
        return self.mlp(torch.cat([pam_emb, cas9_emb], dim=1))


class ModelDeaminase(PreTrainedModel):
    
    config_class = BaseEditorConfig

    def __init__(self, config: BaseEditorConfig):
        super().__init__(config)
        self.spacer_nt_embedding = nn.Embedding(4, config.spacer_nt_emb_dim)
        self.edit_pos_embedding = nn.Embedding(config.spacer_len, config.edit_pos_emb_dim)
        self.deam_embedding = nn.Embedding(len(DEAMINASE_MAP), config.deam_emb_dim)
        # Run a CNN on the spacer sequence.
        cnn_in_dim = config.spacer_nt_emb_dim + 1
        cnn_layers = []
        for _ in range(config.cnn_num_layers):
            cnn_layers.append(nn.Conv1d(in_channels=cnn_in_dim, out_channels=config.cnn_hidden_size,
                                        kernel_size=3, stride=1, padding=0))
            cnn_layers.append(nn.ReLU())
            cnn_in_dim = config.cnn_hidden_size
        self.cnn = nn.Sequential(*cnn_layers)
        # Run an MLP on the CNN output.
        cnn_out_len = config.spacer_len - 2 * config.cnn_num_layers
        cnn_out_dim = cnn_out_len * config.cnn_hidden_size
        mlp_in_dim = config.edit_pos_emb_dim + config.deam_emb_dim + cnn_out_dim 
        layers = []
        for _ in range(config.deam_num_layers):
            layers.append(nn.Linear(mlp_in_dim, config.deam_hidden_size))
            layers.append(nn.ReLU())
            mlp_in_dim = config.deam_hidden_size
        layers.append(nn.Linear(mlp_in_dim, config.deam_emb_dim))
        self.deam_mlp = nn.Sequential(*layers)
        self.init_weights()

    def forward(self, spacer, edit_pos, deaminase):
        # spacer: [batch, spacer_len] as integer indices (e.g. [0,1,2,3])
        batch_size = spacer.size(0)
        # compute embeddings
        spacer_nt_embs = self.spacer_nt_embedding(spacer)  # [batch, spacer_len, spacer_nt_emb_dim]
        spacer_pos = torch.arange(self.config.spacer_len, device=spacer.device).unsqueeze(0).expand(batch_size, self.config.spacer_len)
        spacer_pos = spacer_pos - edit_pos.unsqueeze(1) # compute positions relative to the edit position.
        spacer_emb = torch.cat([spacer_nt_embs, spacer_pos.unsqueeze(-1)], dim=-1)  # [batch, spacer_len, spacer_nt_emb_dim + 1]
        spacer_emb = spacer_emb.transpose(1, 2)  # [batch, spacer_nt_emb_dim + 1, spacer_len]
        edit_pos_emb = self.edit_pos_embedding(edit_pos)  # [batch, edit_pos_emb_dim]
        deam_emb = self.deam_embedding(deaminase)  # [batch, deam_emb_dim]
        # run CNN
        cnn_out = self.cnn(spacer_emb)  # [batch, cnn_channels, new_spacer_len]
        cnn_out = cnn_out.flatten(start_dim=1)  # [batch, cnn_channels * new_spacer_len]
        cnn_out = torch.cat([edit_pos_emb, deam_emb, cnn_out], dim=1) # [batch, edit_pos_emb_dim + deam_emb_dim + cnn_channels * new_spacer_len]
        # run MLP
        deam_emb = self.deam_mlp(cnn_out)  # [batch, deam_emb_dim]
        return deam_emb


class BaseEditorModel(PreTrainedModel):
    config_class = BaseEditorConfig
     
    # Floor on the learned sharpness, so a run that drives it to zero still has a gradient.
    SHARPNESS_MIN = 0.1
    # Keeps the rate off the ends before it reaches a log.
    EPS = 1e-6

    def __init__(self, config: BaseEditorConfig, device='cpu'):
        super().__init__(config)
        self.pamcas9 = ModelPamCas9(config)
        self.deaminase = ModelDeaminase(config)
        self.variant_list = config.variant_list

        # The screen-independent editor score, a single number. Everything the model knows
        # about a target has to pass through it before the screen is allowed to touch it,
        # which is what makes the score transferable: there is no width left for it to hide
        # screen-specific structure in.
        self.editor_head = self._make_mlp(
            config.pam_cas9_emb_dim + config.deam_emb_dim,
            config.editor_hidden_size, config.editor_num_layers, 1)

        assert config.screen_emb_dim == 1, 'the screen is one number in this experiment'
        n_screens = max(SCREEN_MAP.values()) + 1
        # Sized from SCREEN_MAP rather than a hardcoded 10. Several screens deliberately
        # share an index (VX35-hek/VX38, the PAM screens), so the table needs
        # max(index)+1 rows, not len(SCREEN_MAP).
        #
        # The scalars are indexed by family, not by screen: the three mRNA doses read one
        # scalar and are separated by the dose term instead. Both tables are constants of the
        # screen index, so they ride along with the weights as buffers and nothing upstream --
        # the dataset, the collator, forward's signature -- has to know about the dose.
        family, log_dose = screen_families()
        self.register_buffer('screen_family', torch.tensor(family, dtype=torch.long))
        self.register_buffer('screen_log_dose', torch.tensor(log_dose, dtype=torch.float))
        self.screen_embedding = nn.Embedding(max(family) + 1, config.screen_emb_dim)
        # Zero, so a fresh model is the no-dose model exactly and the slope is only ever the
        # deviation the data pays for.
        self.dose_slope = nn.Parameter(torch.zeros(1))

        # The screen correction. It sees the editor score and the screen, and nothing else --
        # not the PAM, not the deaminase -- so it can warp the response curve of a screen but
        # cannot re-learn editing biology inside it.
        #
        # Softplus rather than ReLU: the correction is a smooth monotone warp of one scalar,
        # and a piecewise-linear one puts kinks in the response curve at arbitrary places.
        layers, in_dim = [], 1 + config.screen_emb_dim
        for _ in range(config.screen_num_layers):
            layers += [nn.Linear(in_dim, config.screen_hidden_size), nn.Softplus()]
            in_dim = config.screen_hidden_size
        layers.append(nn.Linear(in_dim, 1))
        self.screen_head = nn.Sequential(*layers)
        # Zero-initialised output, so a fresh model starts at exactly the identity: every
        # screen is the same screen until the data says otherwise, and the MLP only ever
        # learns the deviation. Without this the correction is noise at step 0 and it is
        # applied to a score that has not been learned yet.
        nn.init.zeros_(self.screen_head[-1].weight)
        nn.init.zeros_(self.screen_head[-1].bias)

        # How hard the response curve bends at both ends. One global parameter: the ends are
        # the limit of detection and the saturation ceiling, and there is no evidence they
        # differ per screen. softplus(2.5) + 0.1 is about 2.7.
        self.sharpness_raw = nn.Parameter(torch.tensor(2.5))  # softplus(2.5) + 0.1 ≈ 2.7

        # The saturation ceiling, learned, one per screen row. Sigmoid keeps it in (0, 1).
        #
        # Learned rather than fixed because the ceiling is the claim under test. Fixing it
        # and dividing the label by it -- what ceiling-target does -- asserts the answer;
        # here the likelihood has to find it, and a screen whose ceiling drifts far from its
        # measured value is telling us something.
        init = torch.empty(n_screens).fill_(_logit(_CEILING_DEFAULT))
        seen = {}
        for _name, _idx in SCREEN_MAP.items():
            _c = SCREEN_CEILING.get(_name, _CEILING_DEFAULT)
            assert seen.setdefault(_idx, _c) == _c, (
                f'screens sharing embedding row {_idx} disagree on the ceiling: {_name}')
            init[_idx] = _logit(_c)
        self.max_rate_raw = nn.Parameter(init)
        self.loss_fn = nn.MSELoss()

        if config.do_init_weights:
            self.init_weights()
        # Off by default: HuggingFace's initializer_range crushes a narrow deep stack like
        # this one, collapsing the output to a constant. PyTorch's own defaults are fine.
        try:
            self.to(device=device)
        except NotImplementedError:
            # parameters are meta tensors; use to_empty to allocate real storage
            self.to_empty(device=device)
    
    @staticmethod
    def _make_mlp(in_dim, hidden_dim, num_layers, out_dim):
        layers = []
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, out_dim))
        return nn.Sequential(*layers)

    def get_sharpness(self):
        return F.softplus(self.sharpness_raw) + self.SHARPNESS_MIN

    def get_max_rate(self):
        return torch.sigmoid(self.max_rate_raw)

    def screen_term(self, screen):
        """What the screen head is told about the screen: one number per row.

        The family scalar plus the dose. Outside the dose family the log10 dose is 0 and this
        is just that screen's own scalar; inside it, the three doses sit on a line through the
        shared scalar at 1 pmol.

        Args:
            screen: long tensor [N] of SCREEN_MAP indices.
        Returns:
            float tensor [N, 1].
        """
        assert screen.dtype == torch.long, f'screen must be indices, got {screen.dtype}'
        return (self.screen_embedding(self.screen_family[screen])
                + self.dose_slope * self.screen_log_dose[screen].unsqueeze(-1))

    def editor_score(self, pam, cas9_variant, deaminase, spacer, edit_pos):
        """The screen-independent score for a batch of editor-target pairs.

        The first half of `forward`, stopped before any screen or dose is applied. Everything
        the model knows about an editor on a target passes through this one number, which is
        what makes it transferable and what makes it the thing to rank by.

        Args:
            see `forward`; the same tensors, minus the screen.
        Returns:
            float tensor [N, 1].
        """
        pam_emb = self.pamcas9(pam, cas9_variant)
        deam_emb = self.deaminase(spacer, edit_pos, deaminase)
        return self.editor_head(torch.cat([pam_emb, deam_emb], dim=1))

    def dose_term(self, pmol):
        """What the screen head is told about an mRNA dose, for any dose.

        `screen_term` reads the dose from a buffer holding only the arms that were measured,
        so a dose between or beyond them has no row to index. This is the same arithmetic --
        the dose family's scalar plus `dose_slope * log10(pmol)` -- evaluated at an arbitrary
        dose instead of a tabulated one, and it agrees with `screen_term` exactly at the arms.

        Args:
            pmol: float, or float tensor [N, 1], in pmol.
        Returns:
            float tensor broadcastable to [N, 1].
        """
        family = int(self.screen_family[SCREEN_MAP[next(iter(SCREEN_DOSE_PMOL))]])
        scalar = self.screen_embedding.weight[family]
        pmol = torch.as_tensor(pmol, dtype=torch.float)
        assert bool((pmol > 0).all()), f'dose must be positive pmol: {pmol}'
        return scalar + self.dose_slope * torch.log10(pmol)

    def rate_at_dose(self, editor_score, pmol):
        """Predicted editing rate at an mRNA dose, at a ceiling of 1.0.

        The second half of `forward`, with the dose standing in for the screen and no ceiling
        applied. A ceiling says what fraction of a library an assay can edit at all, so it
        belongs to the assay and not to the dose, and a dose no assay measured has none.

        Args:
            editor_score: float tensor [N, 1] from `editor_score`.
            pmol: float, or float tensor [N, 1].
        Returns:
            float tensor [N, 1] in (0, 1).
        """
        assert editor_score.dim() == 2 and editor_score.shape[1] == 1, (
            f'editor_score must be [N, 1], got {tuple(editor_score.shape)}')
        term = self.dose_term(pmol).expand_as(editor_score)
        corrected = editor_score + self.screen_head(
            torch.cat([editor_score, term], dim=1))
        return self.soft_clamp(corrected, self.get_sharpness())

    def screen_correction(self, editor_logit, screen):
        """How far this screen moves the editor score, in score units.

        The only entry point to the screen pathway. Everything that draws a response curve,
        a per-screen bar or a plate goes through here, so a figure cannot drift from the
        model it is describing.

        Args:
            editor_logit: float tensor [N, 1], the screen-independent editor score.
            screen: long tensor [N] of SCREEN_MAP indices.
        Returns:
            float tensor [N, 1].
        """
        assert editor_logit.dim() == 2 and editor_logit.shape[1] == 1, (
            f'editor_logit must be [N, 1], got {tuple(editor_logit.shape)}')
        assert len(editor_logit) == len(screen), (
            f'{len(editor_logit)} scores against {len(screen)} screens')
        return self.screen_head(torch.cat([editor_logit, self.screen_term(screen)], dim=1))

    @staticmethod
    def _softplus_beta(x, beta):
        """softplus with a tensor beta: log(1 + exp(beta * x)) / beta."""
        return F.softplus(beta * x) / beta

    def soft_clamp(self, x, sharpness):
        """Nested softplus: a soft max against 0, then a soft min against 1.

        Monotone, bounded, and smoothly saturating at both ends, so the limit of detection
        and the ceiling are the two ends of one curve rather than two separate mechanisms.
        It approaches the identity on (0, 1) only as sharpness grows: at the initial 2.7 the
        curve is distinctly rounded and maps 0.05 to 0.23. It also overshoots slightly --
        the floor sits near -0.03 -- which is why the rate is clamped before the loss takes
        its log.
        """
        x = self._softplus_beta(x, sharpness)
        return 1 - self._softplus_beta(1 - x, sharpness)

    def forward(self, pam, cas9_variant, deaminase, spacer, edit_pos, screen,
                labels=None):
        # A screen is a response curve, not an offset. Three steps:
        #
        #   editor_logit = f(PAM, variant, spacer, position, deaminase)
        #   screen_logit = editor_logit + g(editor_logit, screen)
        #   rate         = c_s * soft_clamp(screen_logit)
        #
        # The correction g is a function of the score AND the screen, so a screen can
        # compress the top of the range without moving the bottom. A plain per-screen offset
        # cannot: it shifts the whole population together, and screens differ in the shape of
        # their rate distribution, not only in its location and scale.
        pam_emb = self.pamcas9(pam, cas9_variant)
        deam_emb = self.deaminase(spacer, edit_pos, deaminase)
        editor_logit = self.editor_head(torch.cat([pam_emb, deam_emb], dim=1))

        screen_logit = editor_logit + self.screen_correction(editor_logit, screen)

        max_rate = self.get_max_rate()[screen].unsqueeze(-1)
        editing_rate = (max_rate * self.soft_clamp(screen_logit, self.get_sharpness())).squeeze(-1)

        loss = None
        if labels is not None:
            # MSE on the rate rather than a binomial likelihood on it: a large share of the
            # labels are exactly 0, and cross-entropy spends its gradient there rather than
            # at the top of the range, which is where the per-screen ceiling lives.
            loss = self.loss_fn(editing_rate, labels)
        return {"loss": loss, "predictions": editing_rate}
    
    
    def score_all(self, d, editors, batch_size=2 ** 16):
        """The screen-independent editor score for given editor-target pairs.

        `predict_all` for the score instead of the rate: same batching, same inputs, minus the
        screen -- the score is read before any screen is applied, so a dose or an assay cannot
        change it. Pair it with `rate_at_dose` to get a rate at a dose no screen measured.

        Args:
            d: pd.DataFrame with columns: editor, PAM, spacer, edit_position, deaminase
            editors: pd.DataFrame with columns: editor, cas9_variant
            batch_size: int, batch size for scoring

        Returns:
            pd.Series indexed like `d`.
        """
        ds = BaseEditorDataset(d, editors, self.variant_list)
        scores = []
        for batch in DataLoader(ds, batch_size=batch_size):
            batch.pop('labels', None)
            with torch.no_grad():
                scores.append(self.editor_score(**batch).squeeze(-1).cpu().numpy())
        return pd.Series(np.concatenate(scores, axis=0), index=d.index)

    def rate_all(self, d, batch_size=2 ** 16):
        """Predicted editing rate for rows carrying an editor score and an mRNA dose.

        The other half of `score_all`: that one turns editor-target pairs into scores, this
        one turns a score and a dose into a rate. Split because the score does not depend on
        the dose, so a caller sweeping doses scores once and rates many times.

        Args:
            d: pd.DataFrame with columns: editor_score, dose_pmol
            batch_size: int

        Returns:
            pd.Series indexed like `d`.
        """
        missing = {'editor_score', 'dose_pmol'} - set(d.columns)
        assert not missing, f'rate_all needs columns {sorted(missing)}'
        rates = []
        for start in range(0, len(d), batch_size):
            chunk = d.iloc[start:start + batch_size]
            score = torch.as_tensor(chunk['editor_score'].to_numpy(),
                                    dtype=torch.float).unsqueeze(-1)
            pmol = torch.as_tensor(chunk['dose_pmol'].to_numpy(),
                                   dtype=torch.float).unsqueeze(-1)
            with torch.no_grad():
                rates.append(self.rate_at_dose(score, pmol).squeeze(-1).cpu().numpy())
        return pd.Series(np.concatenate(rates, axis=0), index=d.index)

    def predict_all(self, d, editors, batch_size=2 ** 16, n_jobs=1): 
        """ Predict editing rates for given editor-target pairs. 
        Args: 
            d: pd.DataFrame with columns: editor, PAM, spacer, edit_position, deaminase, screen
            editors: pd.DataFrame with columns: editor, cas9_variant
            batch_size: int, batch size for prediction
            n_jobs: int, number of jobs for parallel prediction
        
        Returns: 
            predictions: pd.Series, index is the same as d.index, values are the editing rates
        """
        ds = BaseEditorDataset(d, editors, self.variant_list)
        dataloader = DataLoader(ds, batch_size=batch_size)
        all_preds = []

        def process_batch(batch):
            with torch.no_grad():
                outputs = self(**batch)
                preds = outputs["predictions"]
                return preds.cpu().numpy()
        if n_jobs == 1:
            for batch in tqdm(dataloader, desc="Predicting"):
                all_preds.append(process_batch(batch))
        else:
            all_preds = Parallel(n_jobs=n_jobs)(delayed(process_batch)(batch) for batch in tqdm(dataloader, desc="Predicting"))
        predictions = np.concatenate(all_preds, axis=0)
        return pd.Series(predictions, index=d.index)
