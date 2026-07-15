import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
import torch


def predict(model, dataset, batch_size=32):
    """Run model prediction on the dataset and return predictions and labels."""
    dataloader = DataLoader(dataset, batch_size=batch_size)
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            outputs = model(**batch)
            preds = outputs["predictions"]
            all_preds.append(preds.cpu().numpy())
            all_labels.append(batch["labels"].cpu().numpy())
    predictions = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return predictions, labels


def evaluate_and_plot(model, dataset, output_dir: Path, prefix: str = ""):
    """ Evaludate model on the dataset and plot results. """
    predictions, labels = predict(model, dataset, batch_size=32)
    pearson_correlation = np.corrcoef(labels.flatten(), predictions.flatten())[0, 1]
    spearman_correlation, _ = spearmanr(labels.flatten(), predictions.flatten())

    plt.figure(figsize=(6, 6))
    plt.scatter(labels, predictions, alpha=0.5, s=3)  # Set the size of points to be small
    plt.xlabel("Labels")
    plt.ylabel("Predictions")
    plt.title(f"{prefix} Predictions (R: {pearson_correlation:.2f}, r: {spearman_correlation:.2f})")
    min_val = min(labels.min(), predictions.min())
    max_val = max(labels.max(), predictions.max())
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_prediction.png", dpi=300)
    plt.close()
    return predictions


def compute_metrics(eval_pred):
    """ Compute custom metrics during training. """
    predictions = eval_pred.predictions
    # Handle tuple output (e.g., when model returns both logits and predictions)
    if isinstance(predictions, tuple):
        predictions = predictions[0]  # Use logits (normalized) for metrics
    labels = eval_pred.label_ids
    # Compute mean squared error
    mse = ((predictions - labels) ** 2).mean()
    # Compute Pearson correlation coefficient
    pearson_correlation = np.corrcoef(labels.flatten(), predictions.flatten())[0, 1]
    # Compute Spearman correlation coefficient
    spearman_correlation, _ = spearmanr(labels.flatten(), predictions.flatten())
    return {"mse": mse, "pearson_correlation": pearson_correlation, "spearman_correlation": spearman_correlation}



def collect_metrics(trainer, output_dir: Path): 
    epoch_stats = {}
    for entry in trainer.state.log_history:
        epoch = entry['epoch']
        print(entry)
        epoch_num = int(epoch)
        if epoch_num not in epoch_stats:
            epoch_stats[epoch_num] = {}
        # Update fields if present in this log
        for k in ("loss", "eval_loss", "eval_mse", "eval_spearman_correlation", "eval_pearson_correlation"):
            if k in entry:
                assert k not in epoch_stats[epoch_num], f'{k} already in epoch_stats for epoch {epoch_num}'
                epoch_stats[epoch_num][k] = entry[k]

    # Collect data into a DataFrame
    epochs = sorted(epoch_stats.keys())
    print(f'Collected metrics from {len(epoch_stats)} epochs')

    data = {
        'Epoch': epochs,
        'Train Loss': [epoch_stats[e]['loss'] for e in epochs],
        'Eval Loss': [epoch_stats[e]['eval_loss'] for e in epochs],
        'MSE': [epoch_stats[e]['eval_mse'] for e in epochs],
        'Spearman Correlation': [epoch_stats[e]['eval_spearman_correlation'] for e in epochs],
        'Pearson Correlation': [epoch_stats[e]['eval_pearson_correlation'] for e in epochs]
    }
    df = pd.DataFrame(data)
    df.to_csv(output_dir / 'metrics.csv', index=False)
    # Plot using seaborn with separate subplots
    sns.set(style="whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    
    # Plot loss metrics in the first subplot
    sns.lineplot(data=df, x='Epoch', y='Train Loss', label='Train Loss', ax=axes[0])
    sns.lineplot(data=df, x='Epoch', y='Eval Loss', label='Eval Loss', ax=axes[0])
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    
    # Plot correlation metrics in the second subplot
    sns.lineplot(data=df, x='Epoch', y='Spearman Correlation', label='Spearman Correlation', ax=axes[1])
    sns.lineplot(data=df, x='Epoch', y='Pearson Correlation', label='Pearson Correlation', ax=axes[1])
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Correlation")
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'metrics.png', dpi=300)
    plt.close()


def num_params(model):
    return sum(p.numel() for p in model.parameters())

def num_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
