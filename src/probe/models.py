import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel, Trainer, TrainingArguments
from torch.utils.data import Dataset, DataLoader
from joblib import Parallel, delayed
from tqdm import tqdm
import numpy as np
import pandas as pd


SCREEN_MAP = {'VX0A': 0, 'BLD12k': 1, 'VX09-HQ-se': 6,
        'VX00': 2,  'VX02': 3,  'VX06': 4, 'VX06-HQ': 4, 'VX08': 5, 'VX08-HQ': 5, 'VX21':7, 'VX21-HQ': 7, 'VX21-HQ-se': 7, # map indication screens to BLD12k
        'VX0B': 6, 'VX19-se': 6, 'VX01': 6 # map PAM screens to VX09-HQ
}

DEAMINASE_MAP = {'ABEmax': 0, 'ABE8e': 1}
NUC_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'a': 0, 'c': 1, 'g': 2, 't': 3}

# Allowed mutation positions for Cas9 genotype vectors
ALLOWED_MUTATION_POSITIONS = set({61}) # SpRY mutation
ALLOWED_MUTATION_RANGE = (1103, 1368)  # inclusive

def string_to_indices(seq, length):
    indices = [NUC_TO_IDX[nuc] for nuc in seq[:length]]
    return indices

def get_mutation_position(mutation):
    """Extract the numeric position from a mutation string."""
    return int(''.join(filter(str.isdigit, mutation)))

def is_mutation_allowed(mutation):
    """Check if a mutation is at an allowed position."""
    pos = get_mutation_position(mutation)
    return pos in ALLOWED_MUTATION_POSITIONS or (ALLOWED_MUTATION_RANGE[0] <= pos <= ALLOWED_MUTATION_RANGE[1])

def genotype_to_vector(genotype_list, mutation_to_idx):
    """Convert a comma-separated mutation string to a binary vector.
    
    Only includes mutations at allowed positions:
    - Positions in ALLOWED_MUTATION_POSITIONS: {10, 61, 840}
    - Positions in range ALLOWED_MUTATION_RANGE: (1103, 1368) inclusive
    """
    genotype_vector = torch.zeros(len(mutation_to_idx), dtype=torch.float)
    
    if genotype_list == '':
        return genotype_vector
    
    genotype_mutations = genotype_list.split(',')
    genotype_mutations = [m.strip() for m in genotype_mutations]
    
    for mutation in genotype_mutations:
        if is_mutation_allowed(mutation) and mutation in mutation_to_idx:
            genotype_vector[mutation_to_idx[mutation]] = 1.0
    
    return genotype_vector

# BaseEditorDataset with variant support
class BaseEditorDataset(Dataset):
    def __init__(self, data, editors, mutations_list, variant_list, spacer_len=20, pam_len=4, device='cpu'):
        # Process mutation positions
        self.data = data
        assert {'editor', 'PAM', 'spacer', 'edit_position', 'deaminase', 'screen'}.issubset(data.columns), f'data columns: {data.columns}'
        self.mutation_list = [m for m in mutations_list if is_mutation_allowed(m)]
        assert {'editor', 'genotype_list', 'cas9_variant'}.issubset(editors.columns), f'editors columns: {editors.columns}'
        self.editors = editors.fillna('').set_index('editor')
        self.mutation_to_idx = {mutation: idx for idx, mutation in enumerate(self.mutation_list)}  # Map mutation to index
        self.variant_to_idx = {variant: idx for idx, variant in enumerate(variant_list)}  # Map variant to index
        self.pam_len = pam_len
        self.spacer_len = spacer_len
        self.device = device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        editor_name = row['editor']  # Editor name from main df

        genotype_str = self.editors.loc[editor_name, 'genotype_list']
        cas9_variant = self.editors.loc[editor_name, 'cas9_variant']
        
        # Convert genotype string to binary vector
        cas9_genotype_vector = genotype_to_vector(genotype_str, self.mutation_to_idx).to(self.device)
        cas9_variant_idx = torch.tensor(self.variant_to_idx.get(cas9_variant, 0), dtype=torch.long, device=self.device)

        # Existing fields (assuming your df has these columns)
        pam_indices = torch.tensor(string_to_indices(row['PAM'], self.pam_len), dtype=torch.long, device=self.device)
        spacer_indices = torch.tensor(string_to_indices(row['spacer'], self.spacer_len), dtype=torch.long, device=self.device)
        edit_pos = torch.tensor(int(row['edit_position']) - 1, dtype=torch.long, device=self.device)
        try: 
            deam_idx = DEAMINASE_MAP[row["deaminase"]]
        except KeyError as e:
            raise KeyError(
                f"Unknown deaminase '{row['deaminase']}'. Expected one of {list(DEAMINASE_MAP.keys())}."
            ) from e
        deaminase = torch.tensor(deam_idx, dtype=torch.long, device=self.device)
        screen = torch.tensor(SCREEN_MAP[row['screen']], dtype=torch.long, device=self.device)
        # Make labels optional for inference
        item = {
            "pam": pam_indices,
            "cas9": cas9_genotype_vector,  # Binary vector computed on-the-fly
            "cas9_variant": cas9_variant_idx,  # Index of the Cas9 variant
            "spacer": spacer_indices,
            "edit_pos": edit_pos,
            "deaminase": deaminase,
            "screen": screen,   
        }
        if 'edit_rate' in row: 
            item['labels'] = torch.tensor(float(row['edit_rate']), dtype=torch.float, device=self.device)
        
        return item
# BaseEditorConfig with variant support
class BaseEditorConfig(PretrainedConfig):
    model_type = "baseeditor"
    def __init__(
        self,
        mutation_list=[], variant_list=[], pam_nt_emb_dim=8, cas9_hidden_size=16, cas9_num_layers=2, pam_cas9_emb_dim=32,
        attention_num_heads=1, attention_dim=16, variant_attention_dim=16,
        spacer_nt_emb_dim=8, spacer_pos_emb=4, edit_pos_emb_dim=4, deam_emb_dim=16, deam_hidden_size=16, deam_num_layers=2, cnn_hidden_size=4, cnn_num_layers=2,
        editor_hidden_size=32, editor_num_layers=3, spacer_len=20, pam_len=4, screen_emb_dim=8,
        **kwargs
    ):
        super().__init__(**kwargs)
        # PAM-Cas9 model
        print(f'BaseEditorConfig#mutation_list[:10]: {mutation_list[:10]}')
        self.mutation_list = mutation_list
        self.num_cas9_mutations = len(self.mutation_list)
        self.variant_list = variant_list
        self.num_cas9_variants = len(self.variant_list)
        self.pam_nt_emb_dim = pam_nt_emb_dim
        self.cas9_hidden_size = cas9_hidden_size
        self.cas9_num_layers = cas9_num_layers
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


# ModelPamCas9 with cross-attention for mutations and variants
class ModelPamCas9(PreTrainedModel):
    config_class = BaseEditorConfig

    def __init__(self, config: BaseEditorConfig):
        super().__init__(config)
        # PAM nucleotide embedding
        self.pam_nt_embedding = nn.Embedding(4, config.pam_nt_emb_dim)
        pam_embedding_dim = config.pam_len * config.pam_nt_emb_dim
        P = config.num_cas9_mutations  # Number of mutations.
        V = config.num_cas9_variants   # Number of variants.
        if P == 0:
            raise ValueError("Probably a bug, no mutations Cas9 mutations provided.")
        if V == 0:
            raise ValueError("Probably a bug, no Cas9 variants provided.")

        # Mutation attention
        self.attention = nn.MultiheadAttention(
            embed_dim=config.attention_dim,
            num_heads=config.attention_num_heads,
            batch_first=True
        )
        
        # Project PAM embeddings to the right dimension for queries
        self.q_proj = nn.Linear(pam_embedding_dim, config.attention_dim)
        
        # Learnable keys and values for mutations
        self.W_k = nn.Parameter(torch.randn(P, config.attention_dim))
        self.W_v = nn.Parameter(torch.randn(P, config.attention_dim))

        # Variant attention
        self.variant_attention = nn.MultiheadAttention(
            embed_dim=config.variant_attention_dim,
            num_heads=config.attention_num_heads,
            batch_first=True
        )
        
        # Project PAM embeddings for variant queries
        self.q_proj_variant = nn.Linear(pam_embedding_dim, config.variant_attention_dim)
        
        # Learnable keys and values for variants
        self.W_k_variant = nn.Parameter(torch.randn(V, config.variant_attention_dim))
        self.W_v_variant = nn.Parameter(torch.randn(V, config.variant_attention_dim))

        # MLP after attention (now includes variant attention output)
        mlp_in_dim = pam_embedding_dim + config.attention_dim + config.variant_attention_dim
        layers = []
        for _ in range(config.cas9_num_layers):
            layers.append(nn.Linear(mlp_in_dim, config.cas9_hidden_size))
            layers.append(nn.ReLU())
            mlp_in_dim = config.cas9_hidden_size
        layers.append(nn.Linear(mlp_in_dim, config.pam_cas9_emb_dim))
        self.mlp = nn.Sequential(*layers)
        self.init_weights()

    def forward(self, pam, cas9, cas9_variant, output_attentions=False):
        batch_size = pam.size(0)
        # Embed PAM: [batch, pam_len] -> [batch, pam_len * pam_nt_emb_dim]
        pam_emb = self.pam_nt_embedding(pam).view(batch_size, -1)
        
        # --- Mutation attention ---
        # Project PAM embedding to query dimension
        query = self.q_proj(pam_emb).unsqueeze(1)  # [batch, 1, attention_dim]
        
        # Apply mask to learnable weights using cas9 binary vector
        cas9_expanded = cas9.unsqueeze(-1)  # [batch, P, 1]
        keys = cas9_expanded * self.W_k      # [batch, P, attention_dim]
        values = cas9_expanded * self.W_v    # [batch, P, attention_dim]
        
        # Apply MultiheadAttention for mutations
        attended_genotype, attn_weights = self.attention(
            query=query,
            key=keys,
            value=values,
            need_weights=True,
            average_attn_weights=True
        )
        attended_genotype = attended_genotype.squeeze(1)  # [batch, attention_dim]
        
        # --- Variant attention ---
        # Create one-hot encoding for variant
        V = self.W_k_variant.size(0)
        variant_one_hot = torch.zeros(batch_size, V, device=pam.device)
        variant_one_hot.scatter_(1, cas9_variant.unsqueeze(1), 1.0)
        
        # Project PAM embedding to variant query dimension
        query_variant = self.q_proj_variant(pam_emb).unsqueeze(1)  # [batch, 1, variant_attention_dim]
        
        # Apply mask to learnable weights using variant one-hot
        variant_expanded = variant_one_hot.unsqueeze(-1)  # [batch, V, 1]
        keys_variant = variant_expanded * self.W_k_variant      # [batch, V, variant_attention_dim]
        values_variant = variant_expanded * self.W_v_variant    # [batch, V, variant_attention_dim]
        
        # Apply MultiheadAttention for variants
        attended_variant, variant_attn_weights = self.variant_attention(
            query=query_variant,
            key=keys_variant,
            value=values_variant,
            need_weights=True,
            average_attn_weights=True
        )
        attended_variant = attended_variant.squeeze(1)  # [batch, variant_attention_dim]
        
        # Concatenate PAM, mutation attention, and variant attention outputs
        x = torch.cat([pam_emb, attended_genotype, attended_variant], dim=1)
        pam_genotype_emb = self.mlp(x)
        
        if output_attentions:
            return pam_genotype_emb, attn_weights, variant_attn_weights
        return pam_genotype_emb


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
     
    def __init__(self, config: BaseEditorConfig, device='cpu'):
        super().__init__(config)
        self.pamcas9 = ModelPamCas9(config)
        self.deaminase = ModelDeaminase(config)
        self.mutation_list = config.mutation_list
        self.variant_list = config.variant_list
        self.screen_embedding = nn.Embedding(10, config.screen_emb_dim) # TODO Fix this. #len(SCREEN_MAP), config.screen_emb_dim)
        mlp_in_dim = config.screen_emb_dim + config.pam_cas9_emb_dim + config.deam_emb_dim
        layers = []
        for _ in range(config.editor_num_layers):
            layers.append(nn.Linear(mlp_in_dim, config.editor_hidden_size))
            layers.append(nn.ReLU())
            mlp_in_dim = config.editor_hidden_size
        layers.append(nn.Linear(mlp_in_dim, 1))
        self.mlp = nn.Sequential(*layers)
        self.loss_fn = nn.MSELoss()
        self.init_weights()
        # Move off meta if needed
        try:
            self.to(device=device)
        except NotImplementedError:
            # parameters are meta tensors; use to_empty to allocate real storage
            self.to_empty(device=device)
    
    def forward(self, pam, cas9, cas9_variant, deaminase, spacer, edit_pos, screen, labels=None):
        pamcas9_emb = self.pamcas9(pam, cas9, cas9_variant)
        deam_emb = self.deaminase(spacer, edit_pos, deaminase)
        screen_emb = self.screen_embedding(screen)
        x = torch.cat([screen_emb, pamcas9_emb, deam_emb], dim=1)
        logits = self.mlp(x)
        editing_rate = torch.sigmoid(logits).squeeze(-1)
        loss = None
        if labels is not None:
            loss = self.loss_fn(editing_rate, labels)
        return {"loss": loss, "predictions": editing_rate}
    
    
    def predict_all(self, d, editors, batch_size=2 ** 16, n_jobs=1): 
        """ Predict editing rates for given editor-target pairs. 
        Args: 
            d: pd.DataFrame with columns: editor, PAM, spacer, edit_position, deaminase, screen
            editors: pd.DataFrame with columns: editor, genotype_list, cas9_variant
            batch_size: int, batch size for prediction
            n_jobs: int, number of jobs for parallel prediction
        
        Returns: 
            predictions: pd.Series, index is the same as d.index, values are the editing rates
        """
        ds = BaseEditorDataset(d, editors, self.mutation_list, self.variant_list)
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
