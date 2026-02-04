"""
Embedding Visualization Module for Segger Model

This module provides tools for visualizing the final transcript ('tx') node embeddings from the Segger model
using dimensionality reduction techniques like UMAP, along with interactive Plotly dashboards
for synchronized selection across multiple visualization types.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
import pickle
import warnings

from .embedding_extraction import EmbeddingExtractor

try:
    from .utils import load_cell_type_color_palette
except ImportError:
    try:
        from utils import load_cell_type_color_palette
    except ImportError:
        warnings.warn("Could not import color palette utilities. Using default colors.")
        def load_cell_type_color_palette():
            return {}

try:
    import umap
except ImportError:
    warnings.warn("UMAP not installed. Please install with: pip install umap-learn")
    umap = None

try:
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
except ImportError:
    warnings.warn("scikit-learn not installed. Please install with: pip install scikit-learn")
    TSNE = None
    PCA = None
    NearestNeighbors = None

try:
    import leidenalg
    import igraph as ig
except ImportError:
    warnings.warn("leidenalg or igraph not installed. Please install with: pip install leidenalg python-igraph")
    leidenalg = None
    ig = None

try:
    import scanpy as sc
    import scipy.sparse as sp
except ImportError:
    warnings.warn("scanpy not installed. Please install with: pip install scanpy")
    sc = None
    sp = None

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px
except ImportError:
    warnings.warn("Plotly not installed. Please install with: pip install plotly")
    go = None
    make_subplots = None
    px = None

@dataclass
class EmbeddingVisualizationConfig:
    """Configuration for embedding visualization."""
    method: str = 'tsne'  # 'umap', 'tsne', 'pca'
    n_components: int = 2
    random_state: int = 42
    figsize: Tuple[int, int] = (12, 8)
    dpi: int = 300
    cmap: str = 'tab10'
    point_size: float = 3.0
    alpha: float = 0.7
    save_format: str = 'png'

    # UMAP-specific parameters
    umap_n_neighbors: int = 50
    umap_min_dist: float = 0.3
    metric: str = 'euclidean'

    # t-SNE-specific parameters
    tsne_perplexity: float = 30.0
    tsne_n_iter: int = 1000

    # Sampling for large datasets
    max_points_per_type: int = 10000
    subsample_method: str = 'random'  # 'random', 'balanced'
    max_points_interactive: int = 100000  # Max total points for interactive dashboard

    # Spatial visualization parameters
    spatial_max_points_per_gene_type: int = 1000  # Max points per gene type for spatial plots
    spatial_alpha: float = 0.6
    spatial_tx_size: float = 2.0

    # Jitter settings
    jitter_amount: float = 0


class EmbeddingVisualizer:
    """Visualizes node embeddings using dimensionality reduction techniques."""
    
    def __init__(self, config: EmbeddingVisualizationConfig = None):
        """
        Initialize the embedding visualizer.
        
        Args:
            config: Configuration for visualization parameters
        """
        self.config = config or EmbeddingVisualizationConfig()
        # Store fitted reducers for consistent coordinates across epochs
        self.fitted_reducers = {}
        
        
    def _apply_dimensionality_reduction(self, 
                                      embeddings: torch.Tensor,
                                      method: str = None,
                                      node_type: str = None,
                                      fit_reducer: bool = False,
                                      shared_reducer_key: Optional[str] = None) -> np.ndarray:
        """
        Apply dimensionality reduction to embeddings.
        
        Args:
            embeddings: Input embeddings tensor
            method: Dimensionality reduction method ('umap', 'tsne', 'pca')
            node_type: Type of node ('tx' or 'bd') for storing fitted reducers
            fit_reducer: Whether to fit a new reducer (for reference epoch)
            shared_reducer_key: Optional explicit key to share reducers across node types
            
        Returns:
            Reduced embeddings as numpy array
        """
        method = method or self.config.method
        if torch.is_tensor(embeddings):
            embeddings_np = embeddings.detach().cpu().numpy()
        else:
            embeddings_np = np.asarray(embeddings, dtype=np.float32)
        
        # If dimension of embedding is too large, use PCA first as preprocessing
        if embeddings_np.shape[1] > 64:
            print(f"Embedding dimension is too large ({embeddings_np.shape[1]}), using PCA as preprocessing...")
            reducer = PCA(
                n_components= 64,
                random_state=self.config.random_state
            )
            embeddings_np = reducer.fit_transform(embeddings_np)
        
        # Apply jitter for improved UMAP performance if enabled
        embeddings_np = self._apply_jitter(embeddings_np)
        
        # Create reducer key for storing fitted reducers
        reducer_key = shared_reducer_key or (f"{method}_{node_type}" if node_type else method)
        
        # If we already have a fitted reducer and not explicitly fitting, use it
        if reducer_key in self.fitted_reducers and not fit_reducer:
            try:
                return self.fitted_reducers[reducer_key].transform(embeddings_np)
            except Exception as e:
                print(f"Warning: Failed to transform using fitted reducer: {e}")
                print("Falling back to fitting new reducer...")
        
        # Create new reducer
        if method == 'umap':
            if umap is None:
                raise ImportError("UMAP not available. Please install with: pip install umap-learn")
            reducer = umap.UMAP(
                n_components=self.config.n_components,
                n_neighbors=self.config.umap_n_neighbors,
                min_dist=self.config.umap_min_dist,
                metric=self.config.metric,
                random_state=self.config.random_state
            )
        elif method == 'tsne':
            if TSNE is None:
                raise ImportError("t-SNE not available. Please install scikit-learn")
            reducer = TSNE(
                n_components=self.config.n_components,
                perplexity=self.config.tsne_perplexity,
                # n_iter=self.config.tsne_n_iter,
                random_state=self.config.random_state,
                metric=self.config.metric
            )
        elif method == 'pca':
            if PCA is None:
                raise ImportError("PCA not available. Please install scikit-learn")
            reducer = PCA(
                n_components=self.config.n_components,
                random_state=self.config.random_state
            )
        else:
            raise ValueError(f"Unknown dimensionality reduction method: {method}")
        
        # Fit and transform with error handling for UMAP spectral initialization
        try:
            reduced_embeddings = reducer.fit_transform(embeddings_np)
        except Exception as e:
            if method == 'umap' and 'spectral' in str(e).lower():
                print(f"Warning: UMAP spectral initialization failed: {e}")
                print("Retrying with random initialization...")
                reducer = umap.UMAP(
                    n_components=self.config.n_components,
                    n_neighbors=self.config.umap_n_neighbors,
                    min_dist=self.config.umap_min_dist,
                    metric=self.config.metric,
                    random_state=self.config.random_state,
                    init='spectral'
                )
                reduced_embeddings = reducer.fit_transform(embeddings_np)
            else:
                raise e
        
        # Store fitted reducer if requested
        if fit_reducer and reducer_key:
            self.fitted_reducers[reducer_key] = reducer
            
        return reduced_embeddings
    
    def _apply_jitter(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Apply jitter to embeddings for improved UMAP performance.
        
        Args:
            embeddings: Input embeddings numpy array
    
        Returns:
            Jittered embeddings numpy array
        """
        if self.config.jitter_amount > 0:
            return embeddings + np.random.normal(0, self.config.jitter_amount, embeddings.shape)
        return embeddings
    
    def _apply_clustering(self, raw_embeddings: np.ndarray, n_neighbors: int = 15, n_clusters: int = [12]) -> np.ndarray:
        """
        Apply clustering to raw embeddings using euclidean metric via graph-based spectral clustering.
        
        Args:
            raw_embeddings: Raw embedding vectors (n_samples, n_features)
            n_neighbors: Number of neighbors for KNN graph construction
            n_clusters: Number of clusters to find
            
        Returns:
            Array of cluster labels
        """
        # Convert to numpy array if it's a torch tensor
        if hasattr(raw_embeddings, 'detach'):
            raw_embeddings = raw_embeddings.detach().cpu().numpy()
        elif hasattr(raw_embeddings, 'numpy'):
            raw_embeddings = raw_embeddings.numpy()
        
        n_samples, n_features = raw_embeddings.shape
        print(f"Processing {n_samples} points ({n_features} dims) for clustering...")
        
        try:
            from sklearn.cluster import SpectralClustering, MiniBatchKMeans
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import normalize
            from sklearn.metrics import silhouette_score
            
            # L2-normalize for euclidean similarity equivalence
            normalized_embeddings = normalize(raw_embeddings, norm='l2', axis=1)
            
            # Optional PCA if features high
            if n_features > 50:
                n_components = min(50, n_features)
                pca = PCA(n_components=n_components, random_state=42)
                reduced_embeddings = pca.fit_transform(normalized_embeddings)
                print(f"Reduced from {n_features} to {n_components} dims via PCA.")
            else:
                reduced_embeddings = normalized_embeddings
                print("Skipping PCA as dims are low.")
            
            # Handle single vs multiple n_clusters
            if not isinstance(n_clusters, list):
                n_clusters_list = [n_clusters]
            else:
                n_clusters_list = n_clusters
            results = {}
            for n in n_clusters_list:
                kmeans = MiniBatchKMeans(
                    n_clusters=n,
                    random_state=42,
                    batch_size=max(1000, n_samples // 100),  # Adaptive for large data
                    max_iter=100,  # Increased for better convergence
                    init='k-means++'
                )
                labels = kmeans.fit_predict(reduced_embeddings)
                actual_n = len(set(labels))
                # Silhouette on subsample for speed (euclidean metric)
                sil = silhouette_score(reduced_embeddings, labels, metric='euclidean', sample_size=min(10000, n_samples), random_state=42) if actual_n > 1 else 0.0
                results[n] = {'labels': labels, 'n_clusters': actual_n, 'silhouette': sil}
                print(f"MiniBatchKMeans (n={n}): {n_samples} points -> {actual_n} clusters, silhouette={sil:.4f}")
            
            return results[n_clusters_list[0]]['labels']
        
        except Exception as e:
            print(f"Critical error in clustering: {e}. Returning dummy labels.")
            return np.full(n_samples, -1, dtype=int)  # Use -1 for unassigned instead of zeros
    
    def _aggregate_embeddings_by_gene(self, 
                                     embeddings: torch.Tensor, 
                                     metadata: pd.DataFrame) -> Tuple[torch.Tensor, pd.DataFrame]:
        """
        Aggregate transcript embeddings by gene name to create gene-level embeddings.
        
        Args:
            embeddings: Transcript embeddings tensor (n_transcripts, embedding_dim)
            metadata: Transcript metadata containing gene_name and gene_type columns
            
        Returns:
            Tuple of (gene_embeddings, gene_metadata)
        """
        if 'gene_name' not in metadata.columns:
            raise ValueError("gene_name column not found in metadata")
        
        # Group by gene name and calculate mean embeddings
        gene_embeddings_list = []
        gene_metadata_list = []
        
        for gene_name, group in metadata.groupby('gene_name'):
            # Get indices for this gene
            gene_indices = group.index.tolist()
            
            # Average embeddings for this gene
            gene_embedding = embeddings[gene_indices].mean(dim=0)
            gene_embeddings_list.append(gene_embedding)
            
            # Create metadata for this gene
            gene_meta = {
                'gene_name': gene_name,
                'transcript_count': len(gene_indices),
            }
            
            # Get gene type (should be the same for all transcripts of the same gene)
            if 'gene_type' in group.columns:
                gene_types = group['gene_type'].dropna().unique()
                if len(gene_types) > 0:
                    gene_meta['gene_type'] = gene_types[0]  # Take first non-NaN gene type
                else:
                    gene_meta['gene_type'] = 'Unknown'
            else:
                gene_meta['gene_type'] = 'Unknown'
            
            # Add spatial information if available (average coordinates)
            if 'x' in group.columns and 'y' in group.columns:
                gene_meta['x'] = group['x'].mean()
                gene_meta['y'] = group['y'].mean()
            
            gene_metadata_list.append(gene_meta)
        
        # Convert to tensors and DataFrame
        gene_embeddings = torch.stack(gene_embeddings_list, dim=0)
        gene_metadata = pd.DataFrame(gene_metadata_list)
        
        print(f"Aggregated {len(metadata)} transcripts into {len(gene_metadata)} genes")
        print(f"Average transcripts per gene: {gene_metadata['transcript_count'].mean():.1f}")
        
        return gene_embeddings, gene_metadata

    def _compute_leiden_clusters(self,
                                 embeddings: torch.Tensor,
                                 resolution: float = 1.0,
                                 n_neighbors: int = 15) -> np.ndarray:
        """
        Compute Leiden clusters for the provided embeddings.

        Args:
            embeddings: Cell-level embeddings tensor
            resolution: Leiden resolution parameter
            n_neighbors: Number of neighbors for KNN graph construction

        Returns:
            Array of Leiden cluster labels as strings
        """
        if torch.is_tensor(embeddings):
            embeddings_np = embeddings.detach().cpu().numpy()
        else:
            embeddings_np = np.asarray(embeddings, dtype=np.float32)

        n_samples = embeddings_np.shape[0]
        if n_samples == 0:
            return np.array([])
        if n_samples == 1:
            return np.array(['0'])

        # Ensure neighbor count is valid
        n_neighbors = max(2, min(n_neighbors, n_samples - 1))

        # Prefer scanpy if available
        if sc is not None:
            try:
                adata = sc.AnnData(embeddings_np)
                sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep='X', metric=self.config.metric)
                sc.tl.leiden(adata, resolution=resolution, key_added='leiden_clusters')
                return adata.obs['leiden_clusters'].astype(str).to_numpy()
            except Exception as e:
                print(f"Warning: scanpy Leiden clustering failed ({e}); falling back to igraph backend.")

        if NearestNeighbors is not None and leidenalg is not None and ig is not None:
            try:
                knn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric=self.config.metric)
                knn.fit(embeddings_np)
                _, indices = knn.kneighbors()
                edges = set()
                for idx, neighbors in enumerate(indices):
                    for neighbor_idx in neighbors[1:]:
                        if idx < neighbor_idx:
                            edges.add((idx, neighbor_idx))
                if not edges:
                    return np.array([str(i) for i in range(n_samples)])
                graph = ig.Graph(n=n_samples, edges=list(edges), directed=False)
                partition = leidenalg.find_partition(
                    graph,
                    leidenalg.RBConfigurationVertexPartition,
                    resolution_parameter=resolution
                )
                return np.array([str(label) for label in partition.membership])
            except Exception as e:
                print(f"Warning: Leiden clustering via igraph failed ({e}); using fallback labels.")

        print("Warning: Leiden clustering dependencies missing - returning sequential labels.")
        return np.array([str(i) for i in range(n_samples)])

    def _create_cell_level_plot(self,
                                cell_embeddings: torch.Tensor,
                                cell_metadata: pd.DataFrame,
                                save_dir: Path,
                                title_prefix: str = "") -> Dict[str, str]:
        """
        Create a UMAP visualization for cell-level embeddings.

        Args:
            cell_embeddings: Cell-level embeddings tensor
            cell_metadata: Metadata describing the cells
            save_dir: Directory to save the resulting plot
            title_prefix: Optional prefix for plot title

        Returns:
            Dictionary mapping plot identifiers to saved file paths
        """
        if cell_embeddings is None or cell_embeddings.numel() == 0:
            print("No cell embeddings available for plotting.")
            return {}

        metadata = cell_metadata.copy()
        color_column = 'cell_type'
        if 'cell_type' not in metadata.columns or metadata['cell_type'].dropna().empty():
            clusters = self._compute_leiden_clusters(cell_embeddings)
            metadata['leiden_cluster'] = clusters
            cell_metadata['leiden_cluster'] = clusters
            color_column = 'leiden_cluster'
        else:
            metadata['cell_type'] = metadata['cell_type'].fillna('Unknown')
            cell_metadata['cell_type'] = metadata['cell_type']

        # Attempt UMAP first; fall back to configured method if unavailable
        preferred_method = 'umap' if umap is not None else self.config.method
        try:
            reduced_embeddings = self._apply_dimensionality_reduction(
                cell_embeddings,
                method=preferred_method,
                node_type='cell'
            )
        except Exception as e:
            fallback_method = self.config.method
            print(f"Warning: Failed to compute {preferred_method.upper()} for cells ({e}); trying {fallback_method.upper()} instead.")
            reduced_embeddings = self._apply_dimensionality_reduction(
                cell_embeddings,
                method=fallback_method,
                node_type='cell'
            )
            preferred_method = fallback_method

        unique_labels = sorted(metadata[color_column].dropna().unique())
        palette = load_cell_type_color_palette()
        if not unique_labels:
            unique_labels = ['Unknown']
            metadata[color_column] = ['Unknown'] * len(metadata)

        fallback_colors = sns.color_palette("tab20", max(1, len(unique_labels)))
        label_to_color: Dict[str, Any] = {}
        for idx, label in enumerate(unique_labels):
            label_to_color[label] = palette.get(label, fallback_colors[idx % len(fallback_colors)])

        fig, ax = plt.subplots(figsize=self.config.figsize)
        for label in unique_labels:
            mask = metadata[color_column] == label
            if mask.any():
                ax.scatter(
                    reduced_embeddings[mask, 0],
                    reduced_embeddings[mask, 1],
                    s=self.config.point_size * 2.5,
                    alpha=self.config.alpha,
                    label=label,
                    c=label_to_color[label]
                )

        ax.set_xlabel(f'{preferred_method.upper()} 1')
        ax.set_ylabel(f'{preferred_method.upper()} 2')
        descriptor = "Cell Type" if color_column == 'cell_type' else 'Leiden Cluster'
        ax.set_title(f'{title_prefix}Cell Embeddings by {descriptor} ({len(metadata)} cells)')
        ax.grid(False)
        ax.legend(bbox_to_anchor=(1.04, 1), loc='upper left', fontsize=10)

        plt.tight_layout()
        plot_filename = f'cell_embeddings_{preferred_method.lower()}.{self.config.save_format}'
        plot_path = save_dir / plot_filename
        plt.savefig(plot_path, dpi=self.config.dpi)
        plt.close(fig)

        return {'cell_embeddings': str(plot_path)}

    def _reduce_tx_and_bd_jointly(self,
                                  tx_embeddings: torch.Tensor,
                                  bd_embeddings: Optional[torch.Tensor] = None,
                                  method: Optional[str] = None) -> Dict[str, Optional[np.ndarray]]:
        """
        Reduce transcript and nuclei embeddings jointly to ensure aligned coordinate systems.

        Args:
            tx_embeddings: Transcript embeddings tensor
            bd_embeddings: Optional nuclei embeddings tensor
            method: Dimensionality reduction method to use

        Returns:
            Dictionary containing reduced embeddings for tx and bd node types
        """
        if tx_embeddings is None or tx_embeddings.numel() == 0:
            return {'tx': None, 'bd': None}

        method = method or self.config.method
        tx_tensor = tx_embeddings.detach().cpu()

        if bd_embeddings is not None and bd_embeddings.numel() > 0:
            bd_tensor = bd_embeddings.detach().cpu()
            if tx_tensor.shape[1] != bd_tensor.shape[1]:
                print(
                    f"Warning: Cannot jointly reduce tx ({tx_tensor.shape[1]} dims) and bd ({bd_tensor.shape[1]} dims) "
                    "due to dimensionality mismatch. Falling back to independent reductions."
                )
                tx_reduced = self._apply_dimensionality_reduction(tx_tensor, method=method, node_type='tx')
                bd_reduced = self._apply_dimensionality_reduction(bd_tensor, method=method, node_type='bd')
                return {'tx': tx_reduced, 'bd': bd_reduced}

            combined = torch.cat([tx_tensor, bd_tensor], dim=0)
            reduced = self._apply_dimensionality_reduction(combined, method=method, node_type='tx')
            n_tx = tx_tensor.shape[0]
            return {'tx': reduced[:n_tx], 'bd': reduced[n_tx:]}

        tx_reduced = self._apply_dimensionality_reduction(tx_tensor, method=method, node_type='tx')
        return {'tx': tx_reduced, 'bd': None}
    
    def fit_reference_reducers(self, reference_embeddings_data: Dict[str, Dict]) -> None:
        """
        Fit dimensionality reducers on reference embeddings for consistent coordinates.
        
        Args:
            reference_embeddings_data: Reference embeddings data (typically from final epoch)
        """
        print("Fitting reference reducers for consistent coordinates across epochs...")
        
        for node_type, data in reference_embeddings_data.items():
            embeddings = data['embeddings']
            metadata = data['metadata']
            
            print(f"Fitting reducer for {node_type} nodes ({len(embeddings)} nodes)...")
            
            # For gene embeddings, we might need to filter or aggregate first
            if node_type == 'gene':
                # Gene embeddings are already aggregated, use them directly
                self._apply_dimensionality_reduction(
                    embeddings, 
                    node_type=node_type, 
                    fit_reducer=True
                )
            elif node_type == 'tx' and 'gene_name' in metadata.columns:
                # For transcript embeddings, also fit a gene reducer based on aggregated data
                try:
                    gene_embeddings, gene_metadata = self._aggregate_embeddings_by_gene(
                        embeddings, metadata
                    )
                    print(f"Fitting gene reducer from {len(gene_embeddings)} aggregated genes...")
                    self._apply_dimensionality_reduction(
                        gene_embeddings, 
                        node_type='gene', 
                        fit_reducer=True
                    )
                except Exception as e:
                    print(f"Warning: Could not fit gene reducer from transcript data: {e}")
                
                # Also fit the transcript reducer
                self._apply_dimensionality_reduction(
                    embeddings, 
                    node_type=node_type, 
                    fit_reducer=True
                )
            else:
                # Standard fitting for other node types
                self._apply_dimensionality_reduction(
                    embeddings, 
                    node_type=node_type, 
                    fit_reducer=True
                )
    
    def visualize_embeddings(self,
                           embeddings_data: Dict[str, Dict],
                           save_dir: Path,
                           title_prefix: str = "",
                           gene_types_dict: Optional[Dict] = None,
                           cell_types_dict: Optional[Dict] = None) -> Dict[str, str]:
        """
        Create visualization plots for node embeddings.
        
        Args:
            embeddings_data: Dictionary containing embeddings and metadata
            save_dir: Directory to save plots
            title_prefix: Prefix for plot titles
            gene_types_dict: Mapping from gene name to gene type
            cell_types_dict: Mapping from cell ID to cell type label
            
        Returns:
            Dictionary mapping plot names to file paths
        """
        save_dir.mkdir(parents=True, exist_ok=True)
        saved_plots = {}
        cell_type_lookup = {str(k): v for k, v in cell_types_dict.items()} if cell_types_dict else None
        
        # Create interactive dashboard if tx data is available and requested
        if 'tx' in embeddings_data:
            # For interactive dashboard, we need spatial data, so extract it if not provided
            if 'x' in embeddings_data['tx']['metadata'].columns:
                # Use embeddings_data as spatial_data since it contains spatial coordinates
                spatial_data_for_dashboard = {
                    'tx': {
                        'positions': torch.column_stack([
                            torch.tensor(embeddings_data['tx']['metadata']['x'].values),
                            torch.tensor(embeddings_data['tx']['metadata']['y'].values)
                        ]),
                        'metadata': embeddings_data['tx']['metadata']
                    }
                }
                
                # Adding bd nodes (nuclei) to spatial data
                if 'bd' in embeddings_data and 'x' in embeddings_data['bd']['metadata'].columns:
                    spatial_data_for_dashboard['bd'] = {
                        'positions': torch.column_stack([
                            torch.tensor(embeddings_data['bd']['metadata']['x'].values),
                            torch.tensor(embeddings_data['bd']['metadata']['y'].values)
                        ]),
                        'metadata': embeddings_data['bd']['metadata']
                }
                
                # Pre-compute reduced embeddings once to ensure consistency between dashboards
                print("Computing reduced embeddings for consistent visualization...")
                tx_embeddings = embeddings_data['tx']['embeddings']
                bd_embeddings = None
                if 'bd' in embeddings_data and 'embeddings' in embeddings_data['bd']:
                    bd_embeddings = embeddings_data['bd']['embeddings']

                tx_has_signal = tx_embeddings.numel() > 0 and float(tx_embeddings.abs().sum().item()) != 0.0
                bd_has_signal = bd_embeddings is not None and bd_embeddings.numel() > 0 and float(bd_embeddings.abs().sum().item()) != 0.0

                if tx_has_signal:
                    method_for_dashboard = self.config.method
                    if method_for_dashboard.lower() != 'umap' and umap is not None:
                        method_for_dashboard = 'umap'
                    precomputed = self._reduce_tx_and_bd_jointly(
                        tx_embeddings,
                        bd_embeddings if bd_has_signal else None,
                        method=method_for_dashboard
                    )
                else:
                    x_coords = embeddings_data['tx']['metadata']['x'].values
                    y_coords = embeddings_data['tx']['metadata']['y'].values
                    precomputed = np.column_stack([x_coords, y_coords])
                
                # Create gene type dashboard
                gene_type_dashboard_path = self.create_interactive_dashboard(
                    embeddings_data=embeddings_data,
                    spatial_data=spatial_data_for_dashboard,
                    save_dir=save_dir,
                    title_prefix=title_prefix,
                    gene_types_dict=gene_types_dict,
                    dashboard_type='gene_type',
                    precomputed_reduced_embeddings=precomputed
                )
                if gene_type_dashboard_path:
                    saved_plots['gene_type_dashboard'] = gene_type_dashboard_path
                
                # Create cluster dashboard
                cluster_dashboard_path = self.create_interactive_dashboard(
                    embeddings_data=embeddings_data,
                    spatial_data=spatial_data_for_dashboard,
                    save_dir=save_dir,
                    title_prefix=title_prefix,
                    gene_types_dict=gene_types_dict,
                    dashboard_type='cluster',
                    precomputed_reduced_embeddings=precomputed
                )
                if cluster_dashboard_path:
                    saved_plots['cluster_dashboard'] = cluster_dashboard_path
            
        # Create cell-level visualization
        cell_data = embeddings_data.get('bd')

        if cell_data is not None:
            cell_metadata = cell_data['metadata'].copy()
            if 'cell_id' not in cell_metadata.columns and 'node_id' in cell_metadata.columns:
                cell_metadata['cell_id'] = cell_metadata['node_id'].astype(str)
            if 'segger_cell_id' not in cell_metadata.columns and 'cell_id' in cell_metadata.columns:
                cell_metadata['segger_cell_id'] = cell_metadata['cell_id']
            if cell_type_lookup and ('cell_type' not in cell_metadata.columns or cell_metadata['cell_type'].isna().all()):
                cell_metadata['cell_type'] = cell_metadata['cell_id'].map(cell_type_lookup)

            # cell_plots = self._create_cell_level_plot(
            #     cell_data['embeddings'],
            #     cell_metadata,
            #     save_dir,
            #     title_prefix=title_prefix
            # )
            # saved_plots.update(cell_plots)

        return saved_plots

    def _create_gene_level_plots(self,
                                gene_embeddings: torch.Tensor,
                                gene_metadata: pd.DataFrame,
                                save_dir: Path,
                                title_prefix: str,
                                min_transcript_count: int = 1,
                                exclude_unknown: bool = False) -> Dict[str, str]:
        """Create plots for gene-level embeddings with gene names as labels."""
        plots = {}
        
        # Apply gene filtering
        print(f"Original gene count: {len(gene_metadata)}")
        
        # Filter by minimum transcript count
        transcript_count_mask = gene_metadata['transcript_count'] >= min_transcript_count
        
        # Filter by excluding unknown genes if requested
        if exclude_unknown:
            unknown_mask = ~gene_metadata['gene_type'].str.contains('Unknown', case=False, na=False)
        else:
            unknown_mask = pd.Series([True] * len(gene_metadata), index=gene_metadata.index)
        
        # Combine filters
        final_mask = transcript_count_mask & unknown_mask
        
        # Apply dimensionality reduction to the whole gene embeddings with reference coordinates and then filter the embeddings
        reduced_embeddings = self._apply_dimensionality_reduction(
            gene_embeddings, 
            node_type='gene',
            fit_reducer=False  # Use existing reducer if available for consistency
        )
        
        # filter the embeddings
        reduced_embeddings = reduced_embeddings[final_mask]
        
        filtered_gene_metadata = gene_metadata[final_mask].reset_index(drop=True)
        
        print(f"Filtered gene count: {len(filtered_gene_metadata)} "
              f"(min_transcript_count={min_transcript_count}, exclude_unknown={exclude_unknown})")
        
        # Create plot colored by gene type with gene name labels
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        # Get unique gene types from filtered data
        gene_types = sorted(filtered_gene_metadata['gene_type'].unique())
        
        # Load cell type color palette from Excel file
        cell_type_color_palette = load_cell_type_color_palette()
        
        # Fallback colors for additional gene types not in the palette
        fallback_colors = [
            '#999999',  # Gray
            '#1f77b4',  # Blue2
            '#ff7f0e',  # Orange2
            '#2ca02c',  # Green2
            '#d62728',  # Red2
            '#e377c2',  # Pink2
            '#7f7f7f',  # Gray2
            '#bcbd22',  # Olive
            '#aec7e8'   # Light Blue
        ]
        # Assign colors: use specific palette first, then fallback colors
        gene_type_colors = {}
        fallback_index = 0
        for gene_type in gene_types:
            if gene_type in cell_type_color_palette:
                gene_type_colors[gene_type] = cell_type_color_palette[gene_type]
            else:
                gene_type_colors[gene_type] = fallback_colors[fallback_index % len(fallback_colors)]
                fallback_index += 1

        # Decide how many labels to render to keep plotting fast
        label_threshold = 50
        if len(filtered_gene_metadata) > label_threshold:
            print(f"Labeling top {label_threshold} genes by transcript count to keep plotting responsive.")
            label_metadata = filtered_gene_metadata.nlargest(label_threshold, 'transcript_count')
        else:
            label_metadata = filtered_gene_metadata

        # Plot each gene type FIRST (before labels)
        for gene_type in gene_types:
            color = gene_type_colors[gene_type]
            mask = filtered_gene_metadata['gene_type'] == gene_type
            gene_subset = filtered_gene_metadata[mask]
            embeddings_subset = reduced_embeddings[mask]
            
            # Scatter plot
            ax.scatter(embeddings_subset[:, 0], embeddings_subset[:, 1],
                      c=color, label=gene_type, s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        # Set axis limits based on actual data range (with small padding)
        x_min, x_max = reduced_embeddings[:, 0].min(), reduced_embeddings[:, 0].max()
        y_min, y_max = reduced_embeddings[:, 1].min(), reduced_embeddings[:, 1].max()
        x_padding = (x_max - x_min) * 0.1
        y_padding = (y_max - y_min) * 0.1
        ax.set_xlim(x_min - x_padding, x_max + x_padding)
        ax.set_ylim(y_min - y_padding, y_max + y_padding)
        
        # Add labels AFTER setting limits and plotting data
        texts = []
        if len(label_metadata) > 0 and 'gene_name' in filtered_gene_metadata.columns:
            label_indices = label_metadata.index.to_numpy()
            for idx in label_indices:
                x, y = reduced_embeddings[idx]
                gene_name = filtered_gene_metadata.loc[idx, 'gene_name']
                text = ax.annotate(
                    gene_name,
                    (x, y),
                    fontsize=8,
                    alpha=0.8,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, edgecolor='none')
                )
                texts.append(text)

            # adjust_text can be expensive; only run when label counts are manageable
            if len(texts) <= 50:
                try:
                    from adjustText import adjust_text
                    # Constrain label movement to stay within plot limits
                    adjust_text(
                        texts, 
                        only_move={'points': 'y', 'objects': 'y'},
                        lim=100,  # Limit maximum displacement
                        force_points=(0.5, 0.5),  # Moderate repulsion from points
                        force_text=(0.5, 0.5),    # Moderate repulsion between labels
                        expand_points=(1.2, 1.2), # Small expansion around points
                        ax=ax
                    )
                except ImportError:
                    pass
        
        ax.set_xlabel(f'{self.config.method.upper()} 1')
        ax.set_ylabel(f'{self.config.method.upper()} 2')
        ax.set_title(f'{title_prefix}Gene Embeddings by Gene Type ({len(filtered_gene_metadata)} genes)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12, markerscale=1.5)
        # Remove grid lines as requested
        ax.grid(False)
        
        plt.tight_layout()
        plot_path = save_dir / f'gene_embeddings_by_type.{self.config.save_format}'
        # Remove bbox_inches='tight' since we've set explicit limits
        plt.savefig(plot_path, dpi=self.config.dpi)
        plt.close()
        plots['gene_embeddings_by_type'] = str(plot_path)
        
        print(f"Created gene-level plot with {len(filtered_gene_metadata)} genes")
        
        return plots
    
    def create_gene_level_plots(self,
                               embeddings_data: Dict[str, Dict],
                               save_dir: Path,
                               title_prefix: str = "",
                               gene_types_dict: Optional[Dict] = None,
                               min_transcript_count: int = 1,
                               exclude_unknown: bool = True) -> Dict[str, str]:
        """
        Create gene-level plots from embeddings data that may include pre-computed gene embeddings.
        
        Args:
            embeddings_data: Dictionary containing embeddings and metadata (may include 'gene' key)
            save_dir: Directory to save plots
            title_prefix: Prefix for plot titles
            gene_types_dict: Mapping from gene name to gene type
            min_transcript_count: Minimum transcript count for genes to include
            exclude_unknown: Whether to exclude unknown genes
            
        Returns:
            Dictionary mapping plot names to file paths
        """
        save_dir.mkdir(parents=True, exist_ok=True)
        plots = {}
        
        # Check if we have pre-computed gene embeddings
        if 'gene' in embeddings_data:
            print("Using pre-computed gene embeddings for visualization...")
            gene_data = embeddings_data['gene']
            gene_embeddings = gene_data['embeddings']
            gene_metadata = gene_data['metadata'].copy()
            
            # Add gene types if available
            if gene_types_dict and 'gene_name' in gene_metadata.columns:
                gene_metadata['gene_type'] = gene_metadata['gene_name'].map(gene_types_dict)
                
                # Fill NA values
                is_negative_control = gene_metadata['gene_name'].str.contains('BLANK|Neg', case=False, na=False)
                gene_metadata['gene_type'] = np.where(
                    gene_metadata['gene_type'].isna() & ~is_negative_control,
                    'Unknown',
                    gene_metadata['gene_type']
                )
            
            # Create gene-level plots
            if ('gene_name' in gene_metadata.columns and 
                'gene_type' in gene_metadata.columns):
                
                gene_plots = self._create_gene_level_plots(
                    gene_embeddings=gene_embeddings,
                    gene_metadata=gene_metadata,
                    save_dir=save_dir,
                    title_prefix=title_prefix,
                    min_transcript_count=min_transcript_count,
                    exclude_unknown=exclude_unknown
                )
                plots.update(gene_plots)
            else:
                print("Warning: Missing gene information for gene-level plots")
        
        # Fallback: aggregate from transcript embeddings if available
        elif 'tx' in embeddings_data:
            print("Aggregating gene embeddings from transcript data...")
            tx_data = embeddings_data['tx']
            tx_embeddings = tx_data['embeddings']
            tx_metadata = tx_data['metadata'].copy()
            
            # Add gene types if available
            if gene_types_dict and 'gene_name' in tx_metadata.columns:
                tx_metadata['gene_type'] = tx_metadata['gene_name'].map(gene_types_dict)
                
                # Fill NA values
                is_negative_control = tx_metadata['gene_name'].str.contains('BLANK|Neg', case=False, na=False)
                tx_metadata['gene_type'] = np.where(
                    tx_metadata['gene_type'].isna() & ~is_negative_control,
                    'Unknown',
                    tx_metadata['gene_type']
                )
            
            # Only create gene-level plots if we have gene information and non-dummy embeddings
            if ('gene_name' in tx_metadata.columns and 
                'gene_type' in tx_metadata.columns and 
                tx_embeddings.sum() != 0):  # Check if embeddings are not all zeros (dummy)
                
                # Aggregate transcript embeddings by gene
                gene_embeddings, gene_metadata = self._aggregate_embeddings_by_gene(
                    tx_embeddings, tx_metadata
                )
                
                # Create gene-level plots
                gene_plots = self._create_gene_level_plots(
                    gene_embeddings=gene_embeddings,
                    gene_metadata=gene_metadata,
                    save_dir=save_dir,
                    title_prefix=title_prefix,
                    min_transcript_count=min_transcript_count,
                    exclude_unknown=exclude_unknown
                )
                plots.update(gene_plots)
            else:
                print("Warning: Missing gene information or dummy embeddings for gene-level plots")
        else:
            print("Warning: No suitable data found for gene-level plots")
        
        return plots
    
    def create_interactive_dashboard(self,
                                   embeddings_data: Dict[str, Dict],
                                   spatial_data: Dict[str, Dict],
                                   save_dir: Path,
                                   title_prefix: str = "",
                                   gene_types_dict: Optional[Dict] = None,
                                   epoch_data: Optional[Dict[str, Dict[str, Dict]]] = None,
                                   dashboard_type: str = 'gene_type',
                                   precomputed_reduced_embeddings: Optional[np.ndarray] = None) -> str:
        """
        Create an interactive Plotly dashboard with two synchronized plots.
        
        Args:
            embeddings_data: Dictionary containing embeddings and metadata
            spatial_data: Dictionary containing spatial coordinates and metadata
            save_dir: Directory to save the interactive plot
            title_prefix: Prefix for plot titles
            gene_types_dict: Mapping from gene name to gene type
            epoch_data: Optional dict with format {epoch_name: {embeddings_data: {...}, spatial_data: {...}}}
                       for multi-epoch visualization
            dashboard_type: Type of dashboard ('gene_type' or 'cluster')
            
        Returns:
            Path to the saved interactive HTML file
        """
        if go is None or make_subplots is None:
            raise ImportError("Plotly not available. Please install with: pip install plotly")
        
        # Check if we have multi-epoch data or single epoch data
        if epoch_data is not None:
            # Multi-epoch mode not supported - fallback to single epoch
            print("Warning: Multi-epoch mode not supported. Using first epoch only.")
            if epoch_data:
                first_epoch_key = next(iter(epoch_data.keys()))
                embeddings_data = epoch_data[first_epoch_key]['embeddings_data']
                spatial_data = epoch_data[first_epoch_key]['spatial_data']
        
        # Single epoch mode (existing functionality)
        # Only process tx nodes
        if 'tx' not in embeddings_data:
            print("Warning: No tx embeddings data available for interactive dashboard")
            return ""
            
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Get embeddings data
        embeddings = embeddings_data['tx']['embeddings']
        metadata = embeddings_data['tx']['metadata'].copy()

        # Ensure embeddings live on CPU tensors for downstream numpy conversion
        if torch.is_tensor(embeddings):
            embeddings = embeddings.detach().cpu().float()
        else:
            embeddings = torch.as_tensor(embeddings, dtype=torch.float32)

        # Guarantee gene type metadata so dashboards don't fail when the column is missing
        if 'gene_type' in metadata.columns:
            gene_type_series = metadata['gene_type'].copy()
        else:
            gene_type_series = pd.Series([np.nan] * len(metadata), index=metadata.index, dtype=object)
        gene_type_series = gene_type_series.astype('object')

        if gene_types_dict and 'gene_name' in metadata.columns:
            mapped_gene_types = metadata['gene_name'].map(gene_types_dict)
            gene_type_series = gene_type_series.fillna(mapped_gene_types)

        if 'gene_name' in metadata.columns:
            is_negative_control = metadata['gene_name'].str.contains('BLANK|Neg', case=False, na=False)
        else:
            is_negative_control = pd.Series(False, index=metadata.index)

        missing_mask = gene_type_series.isna()
        gene_type_series.loc[missing_mask & ~is_negative_control] = 'Unknown'
        metadata['gene_type'] = gene_type_series

        # Check for nuclei embeddings (bd nodes) and ensure they are ready for plotting
        bd_embeddings = None
        bd_metadata = None
        has_bd = False
        if 'bd' in embeddings_data:
            bd_data = embeddings_data['bd']
            bd_embeddings_raw = bd_data.get('embeddings')
            bd_metadata_raw = bd_data.get('metadata')
            if bd_embeddings_raw is not None and bd_metadata_raw is not None:
                try:
                    has_bd = len(bd_embeddings_raw) > 0 and len(bd_metadata_raw) > 0
                except TypeError:
                    has_bd = False
            if has_bd:
                bd_embeddings = bd_embeddings_raw
                if isinstance(bd_metadata_raw, pd.DataFrame):
                    bd_metadata = bd_metadata_raw.copy()
                else:
                    bd_metadata = pd.DataFrame(bd_metadata_raw)
                if 'node_id' not in bd_metadata.columns:
                    bd_metadata['node_id'] = bd_metadata.index.astype(str)
                if torch.is_tensor(bd_embeddings):
                    bd_embeddings = bd_embeddings.detach().cpu().float()
                else:
                    bd_embeddings = torch.as_tensor(bd_embeddings, dtype=torch.float32)
        
        # Get spatial coordinates
        x_coords = metadata['x'].values
        y_coords = metadata['y'].values
        
        method_for_dashboard = self.config.method
        if method_for_dashboard.lower() != 'umap' and umap is not None:
            method_for_dashboard = 'umap'

        reduced_embeddings = None
        reduced_embeddings_bd = None
        if precomputed_reduced_embeddings is not None:
            if isinstance(precomputed_reduced_embeddings, dict):
                reduced_embeddings = precomputed_reduced_embeddings.get('tx')
                reduced_embeddings_bd = precomputed_reduced_embeddings.get('bd')
            else:
                reduced_embeddings = precomputed_reduced_embeddings
                print(f"Using precomputed reduced embeddings: {np.shape(reduced_embeddings)}")
        else:
            tx_has_signal = embeddings.numel() > 0 and float(embeddings.abs().sum().item()) != 0.0
            bd_has_signal = has_bd and bd_embeddings is not None and bd_embeddings.numel() > 0 and float(bd_embeddings.abs().sum().item()) != 0.0

            if tx_has_signal:
                joint_result = self._reduce_tx_and_bd_jointly(
                    embeddings,
                    bd_embeddings if bd_has_signal else None,
                    method=method_for_dashboard
                )
                reduced_embeddings = joint_result.get('tx')
                reduced_embeddings_bd = joint_result.get('bd')
            else:
                x_coords = metadata['x'].values if 'x' in metadata.columns else np.zeros(len(metadata))
                y_coords = metadata['y'].values if 'y' in metadata.columns else np.zeros(len(metadata))
                reduced_embeddings = np.column_stack([x_coords, y_coords])

        if has_bd and reduced_embeddings_bd is None and bd_embeddings is not None and bd_embeddings.numel() > 0:
            try:
                reduced_embeddings_bd = self._apply_dimensionality_reduction(
                    bd_embeddings, method=method_for_dashboard, node_type='bd'
                )
            except Exception as e:
                print(f"Warning: Unable to compute reduced embeddings for nuclei: {e}")
                reduced_embeddings_bd = None

        # Disable any bd reduced embeddings computation

        # Apply scanpy clustering only for cluster dashboard using raw embeddings
        if dashboard_type == 'cluster':
            # apply clustering to the embeddings of the known tx nodes (without 'Unknown' gene types)
            known_embeddings = embeddings[metadata['gene_type'] != 'Unknown']            
            cluster_labels = self._apply_clustering(known_embeddings)
            metadata['cluster'] = pd.Series(index=metadata.index, dtype='object')
            metadata.loc[metadata['gene_type'] != 'Unknown', 'cluster'] = cluster_labels
            metadata.loc[metadata['gene_type'] == 'Unknown', 'cluster'] = 'Unknown'
        else:
            cluster_labels = None
        
        # Calculate counts for subplot titles
        total_transcripts = len(metadata)
        gene_type_transcripts = metadata['gene_type'].notna().sum() if 'gene_type' in metadata.columns else 0
        nuclei_count = len(spatial_data['bd']['metadata']) if 'bd' in spatial_data else 0 
        n_clusters = len(set(cluster_labels)) if cluster_labels is not None else 0
        
        # Create subplot figure with 1 row, 2 columns (16:9 optimized)
        if dashboard_type == 'gene_type':
            subplot_titles = [
                f'{title_prefix}Embeddings by Gene Type ({gene_type_transcripts:,} transcripts)',
                f'{title_prefix}Spatial by Gene Type ({total_transcripts:,} transcripts' + (f', {nuclei_count:,} nuclei' if nuclei_count > 0 else '') + ')'
            ]
        else:  # cluster
            subplot_titles = [
                f'{title_prefix}Embeddings by Cluster ({n_clusters} clusters)',
                f'{title_prefix}Spatial by Cluster ({n_clusters} clusters' + (f', {nuclei_count:,} nuclei' if nuclei_count > 0 else '') + ')'
            ]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.08
        )
        
        print("gene types: ", metadata['gene_type'].unique())
        # Prepare colors for gene types using the same palette as static plots
        # Filter gene types to only include valid ones (not NA) for consistent coloring
        if 'gene_type' in metadata.columns:
            valid_gene_type_mask = metadata['gene_type'].notna()
            gene_types = sorted(metadata[valid_gene_type_mask]['gene_type'].unique()) if valid_gene_type_mask.sum() > 0 else []
        else:
            gene_types = []
        
        # Load cell type color palette from Excel file
        cell_type_color_palette = load_cell_type_color_palette()
        
        # Fallback colors for additional gene types not in the palette
        fallback_colors = [
            '#999999', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
            '#e377c2', '#7f7f7f', '#bcbd22', '#aec7e8'
        ]
        
        # Assign colors: use specific palette first, then fallback colors
        gene_type_colors = {}
        fallback_index = 0
        for gene_type in gene_types:
            if gene_type in cell_type_color_palette:
                gene_type_colors[gene_type] = cell_type_color_palette[gene_type]
            else:
                gene_type_colors[gene_type] = fallback_colors[fallback_index % len(fallback_colors)]
                print(f"Fallback color for gene type {gene_type}: {gene_type_colors[gene_type]}")
                fallback_index += 1
        
        # Prepare cluster colors using discrete palette
        cluster_colors = {}
        unique_clusters = []
        if cluster_labels is not None:
            unique_clusters = sorted(set(cluster_labels))
            if px is not None:
                # Use plotly's discrete color sequence
                color_sequence = px.colors.qualitative.Set3 + px.colors.qualitative.Pastel + px.colors.qualitative.Set1
            else:
                # Fallback colors
                color_sequence = ['#8dd3c7', '#ffffb3', '#bebada', '#fb8072', '#80b1d3', '#fdb462', '#b3de69', '#fccde5']
            
            for i, cluster in enumerate(unique_clusters):
                cluster_colors[cluster] = color_sequence[i % len(color_sequence)]
        
        # Create unique IDs for each transcript for selection synchronization
        transcript_ids = list(range(len(metadata)))
        # Prepare nuclei ids right after transcript ids for consistent selection space
        bd_ids_for_embedding = []
        if has_bd and bd_metadata is not None:
            bd_ids_for_embedding = list(range(len(transcript_ids), len(transcript_ids) + len(bd_metadata)))
        
        # Create plots based on dashboard type
        if dashboard_type == 'gene_type':
            # Plot 1: Embeddings by Gene Type
            if gene_types and 'gene_type' in metadata.columns:
                # Apply gene type filtering as the final step to match static plots
                valid_gene_type_mask = metadata['gene_type'].notna()
                
                for gene_type in gene_types:
                    # Only include transcripts with valid gene types (not NA)
                    mask = (metadata['gene_type'] == gene_type) & valid_gene_type_mask
                    if mask.any():
                        indices = np.where(mask)[0]
                        # Validate indices to prevent out-of-bounds errors
                        valid_indices = [i for i in indices if i < len(metadata) and i < len(transcript_ids) and i < len(x_coords) and i < len(y_coords)]
                        if len(valid_indices) == 0:
                            continue
                            
                        # Create valid mask for the valid indices
                        valid_mask = np.zeros(len(metadata), dtype=bool)
                        valid_mask[valid_indices] = True
                        
                        fig.add_trace(
                            go.Scatter(
                                x=reduced_embeddings[valid_mask, 0],
                                y=reduced_embeddings[valid_mask, 1],
                                mode='markers',
                                marker=dict(
                                    color=gene_type_colors[gene_type],
                                    size=5,
                                    opacity=0.7
                                ),
                                name=gene_type,
                                text=[f"ID: {transcript_ids[i]}<br>Gene: {metadata.iloc[i]['gene_name']}<br>Type: {gene_type}<br>X: {x_coords[i]:.1f}<br>Y: {y_coords[i]:.1f}" 
                                      for i in valid_indices],
                                hovertemplate='%{text}<extra></extra>',
                                customdata=valid_indices,  # Store indices for selection sync
                                legendgroup=gene_type,
                                showlegend=True
                            ),
                            row=1, col=1
                        )
                # Nuclei in embedding space
                if has_bd and reduced_embeddings_bd is not None and len(bd_ids_for_embedding) == len(reduced_embeddings_bd):
                    fig.add_trace(
                        go.Scatter(
                            x=reduced_embeddings_bd[:, 0],
                            y=reduced_embeddings_bd[:, 1],
                            mode='markers',
                            marker=dict(
                                color='black',
                                size=8,
                                opacity=0.7,
                                symbol='circle'
                            ),
                            name='Nuclei',
                            text=[f"Nucleus ID: {bd_metadata.iloc[i]['node_id']}" for i in range(len(bd_metadata))],
                            hovertemplate='%{text}<extra></extra>',
                            customdata=bd_ids_for_embedding,
                            showlegend=True,
                            legendgroup='nuclei'
                        ),
                        row=1, col=1
                    )
        
        else:  # cluster dashboard
            # Plot 1: Embeddings by Cluster
            for cluster in unique_clusters:
                cluster_mask = metadata['cluster'] == cluster
                if cluster_mask.any():
                    indices = np.where(cluster_mask)[0]
                    valid_indices = [i for i in indices if i < len(metadata)]
                    if len(valid_indices) == 0:
                        continue
                        
                    fig.add_trace(
                        go.Scatter(
                            x=reduced_embeddings[cluster_mask, 0],
                            y=reduced_embeddings[cluster_mask, 1],
                            mode='markers',
                            marker=dict(
                                color=cluster_colors[cluster],
                                size=5,
                                opacity=0.7
                            ),
                            name=f'Cluster {cluster}',
                            text=[f"ID: {transcript_ids[i]}<br>Cluster: {cluster}<br>Gene: {metadata.iloc[i]['gene_name']}<br>X: {x_coords[i]:.1f}<br>Y: {y_coords[i]:.1f}" 
                                  for i in valid_indices],
                            hovertemplate='%{text}<extra></extra>',
                            customdata=valid_indices,
                            legendgroup=f'cluster_{cluster}',
                            showlegend=True
                        ),
                        row=1, col=1
                    )
            # Nuclei in embedding space for cluster dashboard
            if has_bd and reduced_embeddings_bd is not None and len(bd_ids_for_embedding) == len(reduced_embeddings_bd):
                fig.add_trace(
                    go.Scatter(
                        x=reduced_embeddings_bd[:, 0],
                        y=reduced_embeddings_bd[:, 1],
                        mode='markers',
                        marker=dict(
                            color='black',
                            size=8,
                            opacity=0.7,
                            symbol='circle'
                        ),
                        name='Nuclei',
                        text=[f"Nucleus ID: {bd_metadata.iloc[i]['node_id']}" for i in range(len(bd_metadata))],
                        hovertemplate='%{text}<extra></extra>',
                        customdata=bd_ids_for_embedding,
                        showlegend=True,
                        legendgroup='nuclei'
                    ),
                    row=1, col=1
                )
        # Plot 2: Spatial Distribution (conditional based on dashboard type)
        if dashboard_type == 'gene_type':
            # Spatial Distribution colored by Gene Type
            if gene_types and 'gene_type' in metadata.columns:
                valid_gene_type_mask = metadata['gene_type'].notna()
                for gene_type in gene_types:
                    mask = (metadata['gene_type'] == gene_type) & valid_gene_type_mask
                    if mask.any():
                        indices = np.where(mask)[0]
                        valid_indices = [i for i in indices if i < len(metadata)]
                        if len(valid_indices) == 0:
                            continue
                        fig.add_trace(
                            go.Scatter(
                                x=x_coords[valid_indices],
                                y=y_coords[valid_indices],
                                mode='markers',
                                marker=dict(
                                    color=gene_type_colors[gene_type],
                                    size=5,
                                    opacity=0.7
                                ),
                                name=gene_type,
                                text=[f"ID: {transcript_ids[i]}<br>Gene: {metadata.iloc[i]['gene_name']}<br>Type: {gene_type}<br>X: {x_coords[i]:.1f}<br>Y: {y_coords[i]:.1f}" for i in valid_indices],
                                hovertemplate='%{text}<extra></extra>',
                                customdata=valid_indices,
                                legendgroup=gene_type,
                                showlegend=False
                            ),
                            row=1, col=2
                        )
            else:
                # Fallback: single trace when gene types are unavailable
                fig.add_trace(
                    go.Scatter(
                        x=x_coords,
                        y=y_coords,
                        mode='markers',
                        marker=dict(
                            color='#999999',
                            size=5,
                            opacity=0.7
                        ),
                        name='Spatial Distribution',
                        text=[f"ID: {transcript_ids[i]}<br>Gene: {metadata.iloc[i]['gene_name']}<br>X: {x_coords[i]:.1f}<br>Y: {y_coords[i]:.1f}" for i in range(len(metadata))],
                        hovertemplate='%{text}<extra></extra>',
                        customdata=transcript_ids,
                        showlegend=False
                    ),
                    row=1, col=2
                )
        
        else:  # cluster dashboard
            # Spatial Distribution colored by Cluster
            for cluster in unique_clusters:
                cluster_mask = metadata['cluster'] == cluster
                if cluster_mask.any():
                    indices = np.where(cluster_mask)[0]
                    valid_indices = [i for i in indices if i < len(metadata)]
                    if len(valid_indices) == 0:
                        continue
                        
                    fig.add_trace(
                        go.Scatter(
                            x=x_coords[valid_indices],
                            y=y_coords[valid_indices],
                            mode='markers',
                            marker=dict(
                                color=cluster_colors[cluster],
                                size=5,
                                opacity=0.7
                            ),
                            name=f'Cluster {cluster}',
                            text=[f"ID: {transcript_ids[i]}<br>Cluster: {cluster}<br>Gene: {metadata.iloc[i]['gene_name']}<br>X: {x_coords[i]:.1f}<br>Y: {y_coords[i]:.1f}" 
                                  for i in valid_indices],
                            hovertemplate='%{text}<extra></extra>',
                            customdata=valid_indices,
                            legendgroup=f'cluster_{cluster}',
                            showlegend=False
                        ),
                        row=1, col=2
                    )
        
        # Adding nuclei (bd nodes) to spatial plot
        if 'bd' in spatial_data:
            bd_data = spatial_data['bd']
            bd_positions = bd_data['positions']
            bd_metadata = bd_data['metadata']
            bd_ids = list(range(len(transcript_ids), len(transcript_ids) + len(bd_metadata)))
            fig.add_trace(
                go.Scatter(
                    x=bd_positions[:, 0].numpy(),
                    y=bd_positions[:, 1].numpy(),
                    mode='markers',
                    marker=dict(
                        color='black',
                        size=8,
                        opacity=0.7,
                        symbol='circle'
                    ),
                    name='Nuclei',
                    text=[f"Nucleus ID: {bd_metadata.iloc[i]['node_id']}<br>X: {bd_positions[i, 0]:.1f}<br>Y: {bd_positions[i, 1]:.1f}" for i in range(len(bd_metadata))],
                    hovertemplate='%{text}<extra></extra>',
                    customdata=bd_ids,
                    showlegend=True,
                    legendgroup='nuclei'
                ),
                row=1, col=2
            )
        
        # Update layout with 16:9 optimized size for 1x2
        dashboard_title = f'{title_prefix}Interactive {dashboard_type.replace("_", " ").title()} Dashboard ({len(metadata):,} transcripts'
        if dashboard_type == 'cluster':
            dashboard_title += f', {n_clusters} clusters'
        if nuclei_count > 0:
            dashboard_title += f', {nuclei_count:,} nuclei'
        dashboard_title += ')'
        
        fig.update_layout(
            title=dashboard_title,
            height=900,   # Reduced height for 1x2
            width=1800,   # Reduced width for 1x2
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02,
                font=dict(size=12),
                itemsizing="constant",
                itemwidth=30  
            ),
            dragmode='lasso'
        )
        
        # Update axes labels for 1x2 layout
        # Col 1: Embeddings
        fig.update_xaxes(title_text=f'{self.config.method.upper()} 1', row=1, col=1)
        fig.update_yaxes(title_text=f'{self.config.method.upper()} 2', row=1, col=1)
        
        # Col 2: Spatial
        fig.update_xaxes(title_text='X Coordinate (µm)', row=1, col=2)
        fig.update_yaxes(title_text='Y Coordinate (µm)', row=1, col=2)
        
        # Save the base figure with appropriate filename
        filename = f'interactive_{"gene_types" if dashboard_type == "gene_type" else "clusters"}.html'
        plot_path = save_dir / filename
        fig.write_html(str(plot_path))
        
        # Read the HTML and add improved JavaScript for cross-plot synchronization
        with open(plot_path, 'r') as f:
            html_content = f.read()
        
        # Add enhanced JavaScript for selection synchronization and legend interaction
        dashboard_name = dashboard_type.replace('_', ' ').title()
        item_type = 'gene type' if dashboard_type == 'gene_type' else 'cluster'
        item_types = 'gene types' if dashboard_type == 'gene_type' else 'clusters'
        
        selection_js = f"""
        <script>
        // Enhanced interactive dashboard with legend controls and selection synchronization
        var plotDiv = document.getElementsByClassName('plotly-graph-div')[0];
        var isUpdating = false;
        var selectedPoints = new Set();
        var hiddenGeneTypes = new Set();
        var exclusiveGeneType = null;
        var clickTimer = null;
        var DOUBLE_CLICK_DELAY = 300; // milliseconds
        
        // Track original visibility state for all traces
        var originalVisibility = {{}};
        
        function initializeTraceVisibility() {{
            for (var i = 0; i < plotDiv.data.length; i++) {{
                originalVisibility[i] = plotDiv.data[i].visible !== false;
            }}
        }}
        
        function getGeneTypeFromTraceName(traceName) {{
            // Extract gene type from trace name (assumes trace name is the gene type)
            return traceName;
        }}
        
        function getTracesByGeneType(geneType) {{
            var traces = [];
            for (var i = 0; i < plotDiv.data.length; i++) {{
                if (plotDiv.data[i].name === geneType || 
                    (plotDiv.data[i].legendgroup && plotDiv.data[i].legendgroup === geneType)) {{
                    traces.push(i);
                }}
            }}
            return traces;
        }}
        
        function updateTraceVisibility() {{
            var updates = {{visible: []}};
            var traceIndices = [];
            
            for (var i = 0; i < plotDiv.data.length; i++) {{
                var trace = plotDiv.data[i];
                var geneType = trace.name || trace.legendgroup;
                var shouldBeVisible = true;
                
                // Always keep nuclei visible
                if (geneType === 'Nuclei' || trace.legendgroup === 'nuclei') {{
                    shouldBeVisible = true;
                }} else if (exclusiveGeneType !== null) {{
                    // Exclusive mode: only show the selected gene type (but always show nuclei)
                    shouldBeVisible = (geneType === exclusiveGeneType);
                }} else {{
                    // Normal mode: hide explicitly hidden gene types (but always show nuclei)
                    shouldBeVisible = !hiddenGeneTypes.has(geneType);
                }}
                
                updates.visible.push(shouldBeVisible);
                traceIndices.push(i);
            }}
            
            Plotly.restyle(plotDiv, updates, traceIndices);
        }}
        
        function updateTraceOpacity(traceIndex, selectedIds) {{
            var trace = plotDiv.data[traceIndex];
            if (!trace.customdata || trace.visible === false) return;
            
            var opacities = [];
            var hasSelection = selectedIds.size > 0;
            
            if (Array.isArray(trace.customdata)) {{
                for (var i = 0; i < trace.customdata.length; i++) {{
                    if (selectedIds.has(trace.customdata[i])) {{
                        opacities.push(1.0);  // Full opacity for selected points
                    }} else {{
                        // Much lower opacity for unselected when there's a selection
                        opacities.push(hasSelection ? 0.00 : 0.7);
                    }}
                }}
            }} else {{
                // Single value customdata
                if (selectedIds.has(trace.customdata)) {{
                    opacities = 1.0;
                }} else {{
                    opacities = hasSelection ? 0.00 : 0.7;
                }}
            }}
            
            // Always update opacity when there's a selection or when clearing selection
            if (hasSelection || (!hasSelection && trace.marker && trace.marker.opacity !== 0.7)) {{
                Plotly.restyle(plotDiv, {{'marker.opacity': [opacities]}}, [traceIndex]);
            }}
        }}
        
        function toggleGeneTypeVisibility(geneType) {{
            // Don't allow hiding nuclei
            if (geneType === 'Nuclei') {{
                console.log('Nuclei cannot be hidden - always visible for spatial reference');
                return;
            }}
            
            if (exclusiveGeneType !== null) {{
                // Exit exclusive mode first
                exclusiveGeneType = null;
            }}
            
            if (hiddenGeneTypes.has(geneType)) {{
                hiddenGeneTypes.delete(geneType);
                console.log('Showing {item_type}:', geneType);
            }} else {{
                hiddenGeneTypes.add(geneType);
                console.log('Hiding {item_type}:', geneType);
            }}
            
            updateTraceVisibility();
        }}
        
        function showOnlyGeneType(geneType) {{
            exclusiveGeneType = geneType;
            hiddenGeneTypes.clear();
            console.log('Exclusive view for {item_type}:', geneType);
            updateTraceVisibility();
        }}
        
        function showAllGeneTypes() {{
            exclusiveGeneType = null;
            hiddenGeneTypes.clear();
            console.log('Showing all {item_types}');
            updateTraceVisibility();
        }}
        
        // Initialize when plot is ready
        plotDiv.on('plotly_afterplot', function() {{
            initializeTraceVisibility();
        }});
        
        // Handle legend clicks with single/double-click detection
        plotDiv.on('plotly_legendclick', function(eventData) {{
            var geneType = eventData.data[eventData.curveNumber].name || 
                          eventData.data[eventData.curveNumber].legendgroup;
            
            if (clickTimer) {{
                // Double click detected
                clearTimeout(clickTimer);
                clickTimer = null;
                showOnlyGeneType(geneType);
            }} else {{
                // Single click - wait to see if double click follows
                clickTimer = setTimeout(function() {{
                    clickTimer = null;
                    toggleGeneTypeVisibility(geneType);
                }}, DOUBLE_CLICK_DELAY);
            }}
            
            return false; // Prevent default legend click behavior
        }});
        
        // Handle plot area clicks to restore all gene types
        plotDiv.on('plotly_click', function(eventData) {{
            if (!eventData.points || eventData.points.length === 0) {{
                // Clicked on empty area
                showAllGeneTypes();
            }}
        }});
        
        // Selection synchronization with enhanced visual contrast
        plotDiv.on('plotly_selected', function(eventData) {{
            if (!eventData || !eventData.points || isUpdating) return;
            
            isUpdating = true;
            selectedPoints.clear();
            
            // Collect all selected point IDs
            eventData.points.forEach(function(pt) {{
                if (pt.customdata !== undefined) {{
                    if (Array.isArray(pt.customdata)) {{
                        selectedPoints.add(pt.customdata[pt.pointIndex]);
                    }} else {{
                        selectedPoints.add(pt.customdata);
                    }}
                }}
            }});
            
            console.log('🎯 Selected', selectedPoints.size, 'points across all plots');
            
            // Update all traces with enhanced contrast
            for (var i = 0; i < plotDiv.data.length; i++) {{
                updateTraceOpacity(i, selectedPoints);
            }}
            
            // Provide user feedback about the selection
            if (selectedPoints.size > 0) {{
                console.log('💡 Selected points are highlighted with full opacity (1.0)');
                console.log('💡 Unselected points are dimmed with low opacity (0.00)');
            }}
            
            isUpdating = false;
        }});
        
        plotDiv.on('plotly_deselect', function() {{
            if (isUpdating) return;
            
            isUpdating = true;
            selectedPoints.clear();
            
            // Reset all visible traces to normal opacity using the updateTraceOpacity function
            // This ensures consistent opacity handling
            for (var i = 0; i < plotDiv.data.length; i++) {{
                if (plotDiv.data[i].visible !== false) {{
                    updateTraceOpacity(i, selectedPoints);  // Empty set will restore normal opacity
                }}
            }}
            
            console.log('🔄 Selection cleared - all points restored to normal opacity (0.7)');
            isUpdating = false;
        }});
        
        // Add instructions
        console.log('📊 Enhanced Interactive {dashboard_name} Dashboard Loaded!');
        console.log('🔍 Use lasso or box select to highlight points with high contrast');
        console.log('✨ Selected points: Full opacity (1.0), Unselected: Dimmed (0.00)');
        console.log('👆 Single click legend: Toggle {item_type} visibility');
        console.log('👆👆 Double click legend: Show only that {item_type} (exclusive view)');
        console.log('🎯 Click plot background: Restore all {item_types}');
        console.log('💡 All selection interactions work across both plots simultaneously');
        </script>
        """
        
        # Insert the JavaScript before the closing body tag
        html_content = html_content.replace('</body>', f'{selection_js}</body>')
        
        # Write back the modified HTML
        with open(plot_path, 'w') as f:
            f.write(html_content)
        
        print(f"Saved interactive dashboard with cross-plot synchronization to {plot_path}")
        print(f"Dashboard contains {len(metadata):,} transcripts after filtering and subsampling")
        return str(plot_path)
    
    def save_embeddings(self, 
                       embeddings_data: Dict[str, Dict], 
                       save_path: Path) -> None:
        """
        Save embeddings and metadata to disk.
        
        Args:
            embeddings_data: Dictionary containing embeddings and metadata
            save_path: Path to save the data
        """
        save_data = {}
        for node_type, data in embeddings_data.items():
            embeddings_value = data['embeddings']
            if torch.is_tensor(embeddings_value):
                embeddings_array = embeddings_value.cpu().numpy()
            else:
                embeddings_array = np.asarray(embeddings_value)
            save_data[node_type] = {
                'embeddings': embeddings_array,
                'metadata': data['metadata']
            }
            
        with open(save_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"Embeddings saved to {save_path}")
    
    def load_embeddings(self, load_path: Path) -> Dict[str, Dict]:
        """
        Load embeddings and metadata from disk.
        
        Args:
            load_path: Path to load the data from
            
        Returns:
            Dictionary containing embeddings and metadata
        """
        with open(load_path, 'rb') as f:
            save_data = pickle.load(f)
            
        embeddings_data = {}
        for node_type, data in save_data.items():
            embeddings_data[node_type] = {
                'embeddings': torch.tensor(data['embeddings']),
                'metadata': data['metadata']
            }
            
        return embeddings_data


def _apply_spatial_filtering(embeddings_data: Dict[str, Dict], 
                           spatial_region: List[float]) -> Dict[str, Dict]:
    """
    Apply spatial filtering to embeddings data.
    
    Args:
        embeddings_data: Dictionary containing embeddings and metadata
        spatial_region: List [x_min, x_max, y_min, y_max] for spatial filtering
        
    Returns:
        Filtered embeddings data
    """
    if len(spatial_region) != 4:
        raise ValueError("spatial_region must be a list of 4 values: [x_min, x_max, y_min, y_max]")
    
    x_min, x_max, y_min, y_max = spatial_region
    filtered_data = {}
    
    for node_type, data in embeddings_data.items():
        embeddings = data['embeddings']
        metadata = data['metadata']
        
        # Check if spatial coordinates are available
        if 'x' not in metadata.columns or 'y' not in metadata.columns:
            print(f"Warning: No spatial coordinates found for {node_type} nodes, skipping spatial filtering")
            filtered_data[node_type] = data
            continue
            
        # Apply spatial filtering
        x_coords = metadata['x'].values
        y_coords = metadata['y'].values
        
        spatial_mask = (
            (x_coords >= x_min) & (x_coords <= x_max) &
            (y_coords >= y_min) & (y_coords <= y_max)
        )
        
        n_original = len(metadata)
        n_filtered = spatial_mask.sum()
        
        print(f"Spatial filtering {node_type}: {n_original:,} -> {n_filtered:,} nodes "
              f"(region: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}])")
        
        if n_filtered == 0:
            print(f"Warning: No {node_type} nodes found in spatial region")
            filtered_data[node_type] = {
                'embeddings': torch.empty((0, embeddings.shape[1])),
                'metadata': metadata.iloc[:0].copy()
            }
        else:
            if hasattr(embeddings, 'shape') and embeddings.shape[0] == len(metadata):
                filtered_embeddings = embeddings[spatial_mask, :]
            else:
                print(f"Warning: Embeddings shape f{embeddings.shape} does not match metadata shape {len(metadata)}")
                # Safety: if embeddings are missing or mismatched, keep as empty tensor
                filtered_embeddings = torch.empty((0, embeddings.shape[1] if hasattr(embeddings, 'shape') and len(embeddings.shape) == 2 else 0))
                print(f"Warning: {node_type} embeddings shape mismatch with metadata, keeping as empty tensor")
            filtered_data[node_type] = {
                'embeddings': filtered_embeddings,
                'metadata': metadata[spatial_mask].reset_index(drop=True)
            }
    
    return filtered_data


def visualize_embeddings_from_model(model: torch.nn.Module,
                                   dataloader,
                                   save_dir: Path,
                                   transcripts_df: pd.DataFrame,
                                   gene_types_dict: Optional[Dict] = None,
                                   cell_types_dict: Optional[Dict] = None,
                                   max_batches: Optional[int] = None,
                                   config: EmbeddingVisualizationConfig = None,
                                   spatial_region: Optional[List[float]] = None) -> Dict[str, str]:
    """
    Convenience function to extract and visualize embeddings from a trained model.
    
    Args:
        model: Trained Segger model
        dataloader: DataLoader containing batches
        save_dir: Directory to save visualizations
        transcripts_df: DataFrame containing transcript information
        gene_types_dict: Mapping from gene name to gene type
        cell_types_dict: Mapping from cell ID to cell type
        max_batches: Maximum number of batches to process
        config: Visualization configuration
        spatial_region: Optional list [x_min, x_max, y_min, y_max] to filter transcripts by spatial coordinates
        
    Returns:
        Dictionary mapping plot names to file paths
    """
    # Create gene names dictionary from transcripts
    gene_names_dict = dict(zip(transcripts_df['transcript_id'], transcripts_df['feature_name']))
    
    # Prepare visualizer
    visualizer = EmbeddingVisualizer(config)

    # If the embeddings are already saved, load them; otherwise extract them
    if spatial_region is not None and (save_dir / f'embeddings_data_{spatial_region[0]}_{spatial_region[1]}_{spatial_region[2]}_{spatial_region[3]}.pkl').exists():
        embeddings_data = visualizer.load_embeddings(save_dir / f'embeddings_data_{spatial_region[0]}_{spatial_region[1]}_{spatial_region[2]}_{spatial_region[3]}.pkl')
        print(f"Embeddings loaded from {save_dir / f'embeddings_data_{spatial_region[0]}_{spatial_region[1]}_{spatial_region[2]}_{spatial_region[3]}.pkl'}")
    elif spatial_region is None and (save_dir / f'embeddings_data.pkl').exists():
        embeddings_data = visualizer.load_embeddings(save_dir / f'embeddings_data.pkl')
        print(f"Embeddings loaded from {save_dir / f'embeddings_data.pkl'}")
    else:
        extractor = EmbeddingExtractor()
        embeddings_data = extractor.extract_embeddings_from_batches(
            model=model,
            dataloader=dataloader,
            max_batches=max_batches,
            gene_names_dict=gene_names_dict,
            cell_types_dict=cell_types_dict,
            transcripts_df=transcripts_df
        )
        if spatial_region is not None:
            print(f"Embeddings extracted and saved to {save_dir / f'embeddings_data_{spatial_region[0]}_{spatial_region[1]}_{spatial_region[2]}_{spatial_region[3]}.pkl'}")
        else:
            print(f"Embeddings extracted and saved to {save_dir / f'embeddings_data.pkl'}")
    
    # Check the bd embeddings
    if 'bd' in embeddings_data:
        print(f"BD embeddings shape: {embeddings_data['bd']['embeddings'].shape}")
        print(f"BD metadata shape: {embeddings_data['bd']['metadata'].shape}")
    
    # Apply spatial filtering if specified
    if spatial_region is not None:
        embeddings_data = _apply_spatial_filtering(embeddings_data, spatial_region)
    
    plots = visualizer.visualize_embeddings(
        embeddings_data=embeddings_data,
        save_dir=save_dir,
        gene_types_dict=gene_types_dict,
        cell_types_dict=cell_types_dict
    )
    
    # Save embeddings
    if spatial_region is not None:
        visualizer.save_embeddings(embeddings_data, save_dir / f'embeddings_data_{spatial_region[0]}_{spatial_region[1]}_{spatial_region[2]}_{spatial_region[3]}.pkl')
    else:
        visualizer.save_embeddings(embeddings_data, save_dir / f'embeddings_data.pkl')
    
    return plots


def visualize_gene_embeddings_from_model(model: torch.nn.Module,
                                        dataloader,
                                        save_dir: Path,
                                        transcripts_df: pd.DataFrame,
                                        gene_types_dict: Optional[Dict] = None,
                                        max_batches: Optional[int] = None,
                                        config: EmbeddingVisualizationConfig = None,
                                        spatial_region: Optional[List[float]] = None,
                                        min_transcript_count: int = 1,
                                        exclude_unknown: bool = False) -> Dict[str, str]:
    """
    Memory-efficient gene-only visualization workflow.
    
    Args:
        model: Trained Segger model
        dataloader: DataLoader containing batches
        save_dir: Directory to save visualizations
        transcripts_df: DataFrame containing transcript information
        gene_types_dict: Mapping from gene name to gene type
        max_batches: Maximum number of batches to process
        config: Visualization configuration
        spatial_region: Optional list [x_min, x_max, y_min, y_max] to filter genes by spatial coordinates
        min_transcript_count: Minimum transcript count for genes to include
        exclude_unknown: Whether to exclude unknown genes
        
    Returns:
        Dictionary mapping plot names to file paths
    """
    # Create gene names dictionary from transcripts
    gene_names_dict = dict(zip(transcripts_df['transcript_id'], transcripts_df['feature_name']))
    
    # Prepare visualizer and extractor
    visualizer = EmbeddingVisualizer(config)
    extractor = EmbeddingExtractor()
    
    # Check if gene embeddings are already saved
    if spatial_region is not None:
        embeddings_file = save_dir / f'gene_embeddings_{spatial_region[0]}_{spatial_region[1]}_{spatial_region[2]}_{spatial_region[3]}.pkl'
    else:
        embeddings_file = save_dir / 'gene_embeddings.pkl'
    
    if embeddings_file.exists():
        gene_data = visualizer.load_embeddings(embeddings_file)['gene']  # Extract gene data from dict
        print(f"Gene embeddings loaded from {embeddings_file}")
    else:
        # Extract gene embeddings using memory-efficient method
        gene_data = extractor.extract_gene_embeddings_from_batches(
            model=model,
            dataloader=dataloader,
            max_batches=max_batches,
            gene_names_dict=gene_names_dict,
            transcripts_df=transcripts_df
        )
        
        # Check if any gene embeddings were successfully extracted
        if len(gene_data['embeddings']) == 0:
            print("Error: No gene embeddings were successfully extracted. Cannot create visualizations.")
            return {}
        
        print(f"Gene embeddings extracted")
    
    # Add gene types if available
    if gene_types_dict and 'gene_name' in gene_data['metadata'].columns:
        gene_data['metadata']['gene_type'] = gene_data['metadata']['gene_name'].map(gene_types_dict)
        
        # Fill NA values
        is_negative_control = gene_data['metadata']['gene_name'].str.contains('BLANK|Neg', case=False, na=False)
        gene_data['metadata']['gene_type'] = np.where(
            gene_data['metadata']['gene_type'].isna() & ~is_negative_control,
            'Unknown',
            gene_data['metadata']['gene_type']
        )
    
    # Apply spatial filtering if specified
    if spatial_region is not None:
        gene_data = _apply_spatial_filtering({'gene': gene_data}, spatial_region)['gene']
    
    # Create gene-level plots only
    save_dir.mkdir(parents=True, exist_ok=True)
    
    if ('gene_name' in gene_data['metadata'].columns and 
        'gene_type' in gene_data['metadata'].columns):
        
        plots = visualizer._create_gene_level_plots(
            gene_embeddings=gene_data['embeddings'],
            gene_metadata=gene_data['metadata'],
            save_dir=save_dir,
            title_prefix="",
            min_transcript_count=min_transcript_count,
            exclude_unknown=exclude_unknown
        )
        
        # Save gene embeddings
        visualizer.save_embeddings({'gene': gene_data}, embeddings_file)
        print(f"Gene embeddings saved to {embeddings_file}")
        
        return plots
    else:
        print("Warning: Missing gene information for visualization")
        return {}
