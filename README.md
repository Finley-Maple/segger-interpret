# Segger Interpret: Tools for Analyzing Segger Model Outputs and Attention

This repository contains analysis tools for the [Segger](https://github.com/Finley-Maple/segger) model, including attention weight analysis and embedding visualization. It accompanies the preprint *Segger: Fast and accurate cell segmentation of imaging-based spatial omics data*.

## Repository Structure

- **`attention_analysis/`** – Tools for analyzing and visualizing attention weights from the Segger model.
- **`embedding_analysis/`** – Tools for training downstream tasks and visualizing gene/cell embeddings.

## Model Modification for Attention Output

To use the attention analysis tools, the Segger model must be modified to output attention weights. The forward method in `segger_model.py` should return a tuple of `(embeddings, attention_weights)`:

```python
def forward(self, x: Tensor, edge_index: Tensor) -> tuple[Tensor, list]:
    """
    Forward pass for the Segger model.
    
    Returns:
        Tensor: (Output node embeddings, list of (edge_index, attention_weights) tuples).
    """
    attention_weights = []
    
    x = torch.nan_to_num(x, nan=0)
    # ... input processing ...
    
    # First layer - capture attention weights
    x, (edge_index_first, alpha_first) = self.conv_first(x, edge_index, return_attention_weights=True)
    attention_weights.append((edge_index_first, alpha_first))
    x = x.relu()

    # Middle layers
    if self.num_mid_layers > 0:
        for conv_mid in self.conv_mid_layers:
            x, (edge_index_mid, alpha_mid) = conv_mid(x, edge_index, return_attention_weights=True)
            attention_weights.append((edge_index_mid, alpha_mid))
            x = x.relu()

    # Last layer
    x, (edge_index_last, alpha_last) = self.conv_last(x, edge_index, return_attention_weights=True)
    attention_weights.append((edge_index_last, alpha_last))

    return x, attention_weights
```

## Attention Analysis Module

The `attention_analysis/` folder contains tools for:

- **Gene-Gene Attention Analysis**: Analyze attention patterns between genes using UMAP, clustering, and heatmaps.
- **Gene-Cell Attention Analysis**: Analyze attention patterns from genes to cells with clustering comparisons.
- **Spatial Attention Processing**: Process attention weights for spatial transcriptomics data.
- **Batch Visualization**: Extract and visualize attention dataframes from model outputs.

### Key Scripts

- `process_dataset_attention.py` - Main script for processing datasets and extracting attention matrices
- `scripts/gene_gene_attention_analysis.py` - Gene-gene attention pattern analyzer
- `scripts/gene_cell_attention_analysis.py` - Gene-cell attention pattern analyzer
- `scripts/spatial_attention_processing.py` - Spatial attention processing utilities

### Example Usage

```bash
python attention_analysis/process_dataset_attention.py \
    --dataset CRC \
    --edge_type tx-tx \
    --model_type seq \
    --checkpoint_path /path/to/checkpoint.ckpt
```

## Embedding Analysis Module

The `embedding_analysis/` folder contains tools for:

- **Training**: Train downstream tasks with embedding visualization callbacks.
- **Embedding Visualization**: UMAP/t-SNE visualizations, interactive Plotly dashboards, gene-level plots.
- **Post-training Analysis**: Visualize embeddings from trained models.

### Key Scripts

- `train.py` - Training script with embedding visualization callbacks
- `post_embedding_visualization.py` - Post-training visualization for trained models
- `visualization/embedding_visualization.py` - Main visualization module

### Example Usage

```bash
# Training with embedding visualization
python embedding_analysis/train.py \
    --dataset CRC \
    --enable_embedding_viz \
    --learning_rate 1e-3 \
    --model_size large

# Post-training visualization
python embedding_analysis/post_embedding_visualization.py \
    --dataset CRC \
    --model_type seq \
    --all_regions \
    --create_gene_level_plot \
    --segger_model_path /path/to/checkpoints
```

## Installation

```bash
pip install -e .
```

## License

MIT License
