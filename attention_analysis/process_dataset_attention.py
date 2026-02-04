import sys
from pathlib import Path
import argparse

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import torch
import pandas as pd
import pickle
import scanpy as sc
from segger.data.utils import calculate_gene_celltype_abundance_embedding
from segger.training.segger_data_module import SeggerDataModule
from visualization.batch_visualization import extract_attention_df
from visualization.gene_visualization import AttentionSummarizer
from visualization.utils import safe_divide_sparse_numpy, infer_model_params_from_checkpoint
from segger.models.segger_model import Segger
from torch_geometric.nn import to_hetero
from segger.training.train import LitSegger
from scipy.sparse import lil_matrix
import numpy as np
from segger.data.parquet.sample import STSampleParquet
import os
import threading
from queue import Queue
from tqdm import tqdm

DATA_DIR = Path('/dkfz/cluster/gpu/data/OE0606/fengyun')

# usage: python attention_analysis/process_dataset_attention.py --dataset CRC --edge_type tx-tx --model_type seq --checkpoint_path /path/to/checkpoint.ckpt


def process_batch_on_device(batch, model, device, id_to_gene, edge_type, cell_types_dict,
                            gene_to_idx, cell_to_idx, layers, heads):
    """
    Process a single batch: run inference and summarize attention.
    This function is designed to be run in parallel on different devices.
    
    Returns:
        Dictionary with accumulated attention matrices for this batch
    """
    try:
        batch = batch.to(device)
        
        # Run model inference
        with torch.no_grad():
            x_dict = batch.x_dict
            edge_index_dict = batch.edge_index_dict
            _, attention_weights = model(x_dict, edge_index_dict)
        
        # Extract gene names and cell IDs
        transcript_ids = batch['tx'].id.cpu().numpy()
        gene_names_batch = [id_to_gene[id] for id in transcript_ids]
        cell_ids_batch = batch['bd'].id
        
        # Extract attention dataframe
        attention_df = extract_attention_df(
            attention_weights=attention_weights,
            gene_names=gene_names_batch,
            cell_ids=cell_ids_batch,
            edge_type=edge_type,
            cell_types_dict=cell_types_dict
        )
        
        # Initialize attention summarizer for this batch
        attention_summarizer = AttentionSummarizer(
            edge_type=edge_type,
            gene_to_idx=gene_to_idx,
            cell_to_idx=cell_to_idx
        )
        
        # Summarize attention for each layer and head
        batch_results = {
            'adj_matrices': [[None for _ in range(heads)] for _ in range(layers)],
            'count_matrices': [[None for _ in range(heads)] for _ in range(layers)]
        }
        
        for layer_idx in range(layers):
            for head_idx in range(heads):
                adj_matrix, count_matrix = attention_summarizer.summarize_attention_by_gene_df(
                    attention_df,
                    layer_idx=layer_idx,
                    head_idx=head_idx
                )
                batch_results['adj_matrices'][layer_idx][head_idx] = adj_matrix
                batch_results['count_matrices'][layer_idx][head_idx] = count_matrix
        
        return batch_results
        
    except Exception as e:
        print(f"Error processing batch: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def process_batches_multi_gpu_simple(batches, model_state_dict, model_params, num_tx_tokens,
                                    id_to_gene, edge_type, cell_types_dict, gene_to_idx,
                                    cell_to_idx, layers, heads, num_gpus):
    """
    Simpler approach: Round-robin through GPUs sequentially.
    More robust but slightly slower than true parallel processing.
    """
    print(f"Initializing models on {num_gpus} GPUs...")
    
    # Create model instances on each GPU
    models_dict = {}
    for gpu_id in range(num_gpus):
        device = torch.device(f'cuda:{gpu_id}')
        model = Segger(
            num_tx_tokens=num_tx_tokens,
            init_emb=model_params['init_emb'],
            hidden_channels=model_params['hidden_channels'],
            out_channels=model_params['out_channels'],
            heads=model_params['heads'],
            num_mid_layers=model_params['num_mid_layers'],
        )
        model = to_hetero(model, (["tx", "bd"], [("tx", "belongs", "bd"), ("tx", "neighbors", "tx")]), aggr="sum")
        ls = LitSegger(model=model).to(device)
        ls.load_state_dict(model_state_dict, strict=False)
        ls.eval()
        models_dict[gpu_id] = (ls.model, device)
        print(f"  ✓ Model loaded on GPU {gpu_id}")
    
    # Process batches round-robin
    results = []
    for batch_idx, batch in enumerate(tqdm(batches, desc="Processing batches")):
        gpu_id = batch_idx % num_gpus
        model, device = models_dict[gpu_id]
        
        result = process_batch_on_device(
            batch, model, device, id_to_gene, edge_type, cell_types_dict,
            gene_to_idx, cell_to_idx, layers, heads
        )
        results.append(result)
    
    return results


def process_batches_multi_gpu(batches, model_state_dict, model_params, num_tx_tokens,
                              id_to_gene, edge_type, cell_types_dict, gene_to_idx,
                              cell_to_idx, layers, heads, num_gpus):
    """
    Process batches in parallel across multiple GPUs using a simple round-robin approach.
    
    This implementation avoids complex multiprocessing by loading models on each GPU
    and processing batches in a simple loop with explicit GPU assignment.
    
    Args:
        batches: List of batches to process
        model_state_dict: Model state dictionary for loading on each GPU
        model_params: Model architecture parameters
        num_tx_tokens: Number of transcript tokens
        id_to_gene: Mapping from transcript ID to gene name
        edge_type: 'tx-tx' or 'tx-bd'
        cell_types_dict: Mapping from cell ID to cell type
        gene_to_idx: Mapping from gene name to index
        cell_to_idx: Mapping from cell ID to index (for tx-bd)
        layers: Number of layers
        heads: Number of attention heads
        num_gpus: Number of GPUs to use
        
    Returns:
        List of batch results
    """
    import threading
    from queue import Queue
    
    print(f"Initializing {num_gpus} models on GPUs...")
    
    # Create model instances on each GPU
    models_dict = {}
    for gpu_id in range(num_gpus):
        device = torch.device(f'cuda:{gpu_id}')
        model = Segger(
            num_tx_tokens=num_tx_tokens,
            init_emb=model_params['init_emb'],
            hidden_channels=model_params['hidden_channels'],
            out_channels=model_params['out_channels'],
            heads=model_params['heads'],
            num_mid_layers=model_params['num_mid_layers'],
        )
        model = to_hetero(model, (["tx", "bd"], [("tx", "belongs", "bd"), ("tx", "neighbors", "tx")]), aggr="sum")
        ls = LitSegger(model=model).to(device)
        ls.load_state_dict(model_state_dict, strict=False)
        ls.eval()
        models_dict[gpu_id] = (ls.model, device)
        print(f"  ✓ Model loaded on GPU {gpu_id}")
    
    # Shared structures
    results = [None] * len(batches)
    results_lock = threading.Lock()
    batch_queue = Queue()
    
    # Fill the queue with batch indices
    for i in range(len(batches)):
        batch_queue.put(i)
    
    # Worker function for each GPU
    def gpu_worker(gpu_id):
        model, device = models_dict[gpu_id]
        processed = 0
        
        while True:
            try:
                # Get next batch index
                if batch_queue.empty():
                    break
                batch_idx = batch_queue.get(timeout=1)
            except:
                break
            
            try:
                batch = batches[batch_idx]
                
                # Process batch on this GPU
                result = process_batch_on_device(
                    batch, model, device, id_to_gene, edge_type, cell_types_dict,
                    gene_to_idx, cell_to_idx, layers, heads
                )
                
                # Store result
                with results_lock:
                    results[batch_idx] = result
                    processed += 1
                
                batch_queue.task_done()
                
            except Exception as e:
                print(f"Error on GPU {gpu_id} processing batch {batch_idx}: {e}")
                with results_lock:
                    results[batch_idx] = None
                batch_queue.task_done()
        
        print(f"  GPU {gpu_id} processed {processed} batches")
    
    # Start worker threads
    print(f"Starting {num_gpus} worker threads...")
    threads = []
    for gpu_id in range(num_gpus):
        t = threading.Thread(target=gpu_worker, args=(gpu_id,), daemon=True)
        t.start()
        threads.append(t)
    
    # Monitor progress
    total_batches = len(batches)
    with tqdm(total=total_batches, desc="Processing batches") as pbar:
        last_completed = 0
        while any(t.is_alive() for t in threads):
            completed = sum(1 for r in results if r is not None)
            if completed > last_completed:
                pbar.update(completed - last_completed)
                last_completed = completed
            threading.Event().wait(0.5)  # Check every 0.5 seconds
        
        # Final update
        completed = sum(1 for r in results if r is not None)
        pbar.update(completed - last_completed)
    
    # Wait for all threads to finish
    for t in threads:
        t.join(timeout=10)
    
    print(f"✅ Completed processing {sum(1 for r in results if r is not None)}/{total_batches} batches")
    
    return results


def accumulate_batch_results(batch_results_list, num_genes, num_cells_or_genes, 
                            layers, heads, edge_type):
    """
    Accumulate results from multiple batches into final attention matrices.
    
    Args:
        batch_results_list: List of batch result dictionaries
        num_genes: Number of genes
        num_cells_or_genes: Number of cells (for tx-bd) or genes (for tx-tx)
        layers: Number of layers
        heads: Number of heads
        edge_type: 'tx-tx' or 'tx-bd'
        
    Returns:
        Dictionary with accumulated attention matrices
    """
    # Initialize accumulation matrices
    if edge_type == 'tx-tx':
        attention_gene_matrix = {
            "adj_matrix": [[lil_matrix((num_genes, num_genes), dtype=np.float32) 
                          for _ in range(heads)] for _ in range(layers)],
            "count_matrix": [[lil_matrix((num_genes, num_genes), dtype=np.float32) 
                            for _ in range(heads)] for _ in range(layers)]
        }
    else:  # tx-bd
        attention_gene_matrix = {
            "adj_matrix": [[lil_matrix((num_genes, num_cells_or_genes), dtype=np.float32) 
                          for _ in range(heads)] for _ in range(layers)],
            "count_matrix": [[lil_matrix((num_genes, num_cells_or_genes), dtype=np.float32) 
                            for _ in range(heads)] for _ in range(layers)]
        }
    
    # Accumulate results
    print("Accumulating batch results...")
    for batch_result in tqdm(batch_results_list, desc="Accumulating"):
        if batch_result is None:
            continue
            
        for layer_idx in range(layers):
            for head_idx in range(heads):
                attention_gene_matrix["adj_matrix"][layer_idx][head_idx] += \
                    batch_result['adj_matrices'][layer_idx][head_idx]
                attention_gene_matrix["count_matrix"][layer_idx][head_idx] += \
                    batch_result['count_matrices'][layer_idx][head_idx]
    
    return attention_gene_matrix


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Process dataset with specified edge type and model type')
    parser.add_argument('--dataset', type=str, choices=['colon', 'CRC', 'pancreas', 'breast'], required=True, default='colon',
                       help='Dataset: "colon", "CRC", or "pancreas"')
    parser.add_argument('--edge_type', type=str, choices=['tx-bd', 'tx-tx'], required=True,
                       help='Edge type: "tx-bd" or "tx-tx"')
    parser.add_argument('--model_type', type=str, choices=['seq', 'no_seq'], required=True, default='no_seq',
                       help='Model type: "seq" or "no_seq"')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                       help='Path to the model')
    parser.add_argument('--test_mode', action='store_true',
                       help='Test mode: if True, only process the first 10 batches')
    parser.add_argument('--parallel', action='store_true',
                       help='Enable parallel processing across multiple GPUs/CPUs')
    parser.add_argument('--num_gpus', type=int, default=None,
                       help='Number of GPUs to use for parallel processing (default: auto-detect)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of CPU workers for parallel processing (default: 4)')
    args = parser.parse_args()
    
    # Configuration
    edge_type = args.edge_type
    model_type = args.model_type
    max_cells = None  # Maximum number of cells to process
    test_mode = args.test_mode
    
    # Print configuration
    print("=" * 80)
    print("🔧 CONFIGURATION")
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Edge type: {edge_type}")
    print(f"Model type: {model_type}")
    print(f"Test mode: {test_mode}")
    print(f"Parallel processing: {'✅ ENABLED' if args.parallel else '❌ DISABLED'}")
    if args.parallel:
        available_gpus = torch.cuda.device_count()
        requested_gpus = args.num_gpus if args.num_gpus else available_gpus
        print(f"GPUs available: {available_gpus}")
        print(f"GPUs to use: {min(requested_gpus, available_gpus)}")
        if min(requested_gpus, available_gpus) > 1:
            print(f"⚡ Expected speedup: ~{min(requested_gpus, available_gpus)}x")
    print("=" * 80)
    print()
    
    # Paths to data
    XENIUM_DATA_DIR=DATA_DIR / 'data' / f'xenium_{args.dataset}'
    SEGGER_DATA_DIR=DATA_DIR / 'segger_data' / f'segger_{args.dataset}_{model_type}'
    
    results_dir = DATA_DIR / 'attention_results' / args.dataset
    results_dir.mkdir(parents=True, exist_ok=True)
    
    if args.model_type == 'seq':
        if args.dataset == 'colon' or args.dataset == 'CRC':
            SCRNASEQ_FILE = DATA_DIR / 'data' / 'xenium_colon' / 'scRNAseq.h5ad'
            CELLTYPE_COLUMN = "Level1"
        elif args.dataset == 'breast':
            SCRNASEQ_FILE = DATA_DIR / 'data' / 'xenium_breast' / 'scRNAseq.h5ad'
            CELLTYPE_COLUMN = "celltype_major"
        elif args.dataset == 'pancreas':
            raise ValueError(f"Pancreas is not supported for {args.model_type} model")
        scrnaseq = sc.read(SCRNASEQ_FILE)
        sc.pp.subsample(scrnaseq, 0.1)
        scrnaseq.var_names_make_unique()
        
        # Preprocess scRNA-seq data for marker finding (log-transform as recommended)
        sc.pp.normalize_total(scrnaseq)
        sc.pp.log1p(scrnaseq)
        
        # Calculate gene-celltype embeddings from reference data
        gene_celltype_abundance_embedding = calculate_gene_celltype_abundance_embedding(
            scrnaseq,
            CELLTYPE_COLUMN
        )
    else:
        gene_celltype_abundance_embedding = None
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # only run once if you want to create the dataset
    if not os.path.exists(SEGGER_DATA_DIR):
        print(f"Creating the dataset in {SEGGER_DATA_DIR}")
        sample = STSampleParquet(
            base_dir=XENIUM_DATA_DIR,
            n_workers=4,
            sample_type="xenium",
            # scale_factor=0.8,
            weights=gene_celltype_abundance_embedding
        )
        
        sample.save(
            data_dir=SEGGER_DATA_DIR,
            k_bd=3,
            dist_bd=15.0,
            k_tx=3,
            dist_tx=5.0,
            tile_width=120,
            tile_height=120,
            neg_sampling_ratio=5.0,
            frac=1.0,
            val_prob=0.1,
            test_prob=0.2,
        )
    
    # Initialize the Lightning data module
    dm = SeggerDataModule(
        data_dir=SEGGER_DATA_DIR,
        batch_size=3,
        num_workers=2,
    )
    dm.setup()
    
    if model_type == 'no_seq':
        num_tx_tokens = 500
        print(f"No RNA seq data is used. Using {num_tx_tokens} tokens for tx nodes")
    elif model_type == 'seq':
        num_tx_tokens = dm.train[0].x_dict["tx"].shape[1]
        print(f"RNA seq data is used. Using {num_tx_tokens} tokens for tx nodes")
    else:
        raise ValueError(f"Model type {model_type} is not supported")
    
    # Determine checkpoint path
    print(f"Loading the model from {args.checkpoint_path}")
    
    # Infer model parameters from checkpoint
    print(f"Inferring model architecture from checkpoint: {args.checkpoint_path}")
    model_params = infer_model_params_from_checkpoint(args.checkpoint_path, device=device)
    print(f"Inferred model parameters: init_emb={model_params['init_emb']}, "
          f"hidden_channels={model_params['hidden_channels']}, out_channels={model_params['out_channels']}, "
          f"heads={model_params['heads']}, num_mid_layers={model_params['num_mid_layers']}")
    
    # Create model with inferred parameters
    model = Segger(
        num_tx_tokens=num_tx_tokens,
        init_emb=model_params['init_emb'],
        hidden_channels=model_params['hidden_channels'],
        out_channels=model_params['out_channels'],
        heads=model_params['heads'],
        num_mid_layers=model_params['num_mid_layers'],
    )
    model = to_hetero(model, (["tx", "bd"], [("tx", "belongs", "bd"), ("tx", "neighbors", "tx")]), aggr="sum")
    
    # Wrap the model in LitSegger
    ls = LitSegger(model=model).to(device)
    
    # Load the checkpoint state dict
    ls.load_state_dict(model_params['checkpoint']["state_dict"], strict=False)
    ls.eval()

    # Load transcripts
    transcripts = pd.read_parquet(Path(XENIUM_DATA_DIR) / 'transcripts.parquet')

    # Get cell types and gene types
    if args.dataset == 'pancreas':
        # Get classified genes (it contains the gene names and groups)
        gene_types = pd.read_csv(XENIUM_DATA_DIR / 'gene_groups.csv')
        gene_types_dict = dict(zip(gene_types['gene'], gene_types['group']))
            
        # Get cell types
        cell_types = pd.read_csv(XENIUM_DATA_DIR / 'cell_groups.csv')
        cell_types_dict = dict(zip(cell_types['cell_id'], cell_types['group']))
    else:
        gene_types_dict = None
        cell_types_dict = None

    if edge_type == 'tx-bd':
        cell_num = 0
        cell_ids = []
        for batch in dm.train:
            cell_id_batch = batch['bd'].id
            cell_num += len(cell_id_batch)
            cell_ids.extend(cell_id_batch)
        if max_cells is not None and cell_num > max_cells:
            selected_cell_ids = []
            # Use the first max_cells cells
            for batch_idx, batch in enumerate(dm.train):
                cell_ids_batch = batch['bd'].id
                # add the cell ids to the selected_cell_ids
                selected_cell_ids = np.concatenate([selected_cell_ids, cell_ids_batch])
                # if the number of selected cells is greater than max_cells, break
                if len(selected_cell_ids) >= max_cells:
                    print(f"The first {batch_idx} batches are used to select {max_cells} cells")
                    max_batch_idx = batch_idx
                    break
        else:
            selected_cell_ids = np.unique(np.array(cell_ids))
            print(f"Using all {len(selected_cell_ids)} cells")
            max_batch_idx = len(dm.train) - 1
    
        # Create cell ID to index mapping for selected cells
        cell_to_idx = {cell: idx for idx, cell in enumerate(selected_cell_ids)}
    else:
        cell_to_idx = None
        max_batch_idx = len(dm.train) - 1
    
    # Get a sample batch ------------------------------------------------------------
    batch = dm.train[0].to(device)
    
    # Get gene names
    transcript_ids = batch['tx'].id.cpu().numpy()
    id_to_gene = dict(zip(transcripts['transcript_id'], transcripts['feature_name']))
    gene_names_batch = [id_to_gene[id] for id in transcript_ids]
    cell_ids_batch = batch['bd'].id

    # Run forward pass to get attention weights
    with torch.no_grad():
        hetero_model = ls.model
        x_dict = batch.x_dict
        edge_index_dict = batch.edge_index_dict
        _, attention_weights = hetero_model(x_dict, edge_index_dict)

    # Extract attention weights
    attention_df = extract_attention_df(attention_weights = attention_weights, gene_names = gene_names_batch, cell_ids = cell_ids_batch, edge_type = edge_type, cell_types_dict=cell_types_dict)

    # Gene-level visualization
    print("Computing gene-level attention patterns...")
    num_genes = len(transcripts['feature_name'].unique())
    gene_names = transcripts['feature_name'].unique().tolist()
    gene_to_idx = {gene: idx for idx, gene in enumerate(gene_names)}
    
    # Use inferred parameters
    layers = model_params['num_mid_layers'] + 2  # mid layers + first layer + last layer
    heads = model_params['heads']
    
    # Initialize attention matrix dictionary for both cases
    if edge_type == 'tx-tx':
        num_genes = len(gene_names)
        attention_gene_matrix_dict = {
            "adj_matrix": [[lil_matrix((num_genes, num_genes), dtype=np.float32) for _ in range(heads)] for _ in range(layers)],
            "count_matrix": [[lil_matrix((num_genes, num_genes), dtype=np.float32) for _ in range(heads)] for _ in range(layers)],
            "adj_avg_matrix": [[lil_matrix((num_genes, num_genes), dtype=np.float32) for _ in range(heads)] for _ in range(layers)],
            "gene_names": gene_names,
            "gene_types_dict": gene_types_dict
        }
    elif edge_type == 'tx-bd':
        num_cells = len(selected_cell_ids)
        attention_gene_matrix_dict = {
            "adj_matrix": [[lil_matrix((num_genes, num_cells), dtype=np.float32) for _ in range(heads)] for _ in range(layers)],
            "count_matrix": [[lil_matrix((num_genes, num_cells), dtype=np.float32) for _ in range(heads)] for _ in range(layers)],
            "adj_avg_matrix": [[lil_matrix((num_genes, num_cells), dtype=np.float32) for _ in range(heads)] for _ in range(layers)],
            "cell_ids": selected_cell_ids.tolist(),
            "cell_types_dict": cell_types_dict,
            "gene_names": gene_names,
            "gene_types_dict": gene_types_dict
        }
    else:
        raise ValueError(f"Only tx-bd and tx-tx edge types are supported in this version")
    
    if test_mode:
        max_batch_idx = 80 # for testing

    # Process each batch ------------------------------------------------------------
    # If not file exists, process the batches and save the results
    if not (results_dir / f'attention_gene_matrix_dict_{model_type}_{edge_type}_{test_mode}.pkl').exists():
        
        # Determine number of GPUs to use
        if args.parallel:
            available_gpus = torch.cuda.device_count()
            if args.num_gpus is None:
                num_gpus_to_use = available_gpus
            else:
                num_gpus_to_use = min(args.num_gpus, available_gpus)
            
            if num_gpus_to_use > 1:
                print(f"🚀 Using PARALLEL processing with {num_gpus_to_use} GPUs")
                
                try:
                    # Collect all batches
                    print(f"Collecting {max_batch_idx} batches from dataloader...")
                    batches = [batch for batch in dm.train[:max_batch_idx]]
                    print(f"✓ Collected {len(batches)} batches")
                    
                    # Process batches in parallel across GPUs
                    # Use simple round-robin approach (more robust)
                    batch_results = process_batches_multi_gpu_simple(
                        batches=batches,
                        model_state_dict=ls.state_dict(),
                        model_params=model_params,
                        num_tx_tokens=num_tx_tokens,
                        id_to_gene=id_to_gene,
                        edge_type=edge_type,
                        cell_types_dict=cell_types_dict,
                        gene_to_idx=gene_to_idx,
                        cell_to_idx=cell_to_idx,
                        layers=layers,
                        heads=heads,
                        num_gpus=num_gpus_to_use
                    )
                    
                    # Accumulate results
                    print("Accumulating results from all batches...")
                    num_cells_or_genes = len(selected_cell_ids) if edge_type == 'tx-bd' else num_genes
                    accumulated_matrices = accumulate_batch_results(
                        batch_results,
                        num_genes=num_genes,
                        num_cells_or_genes=num_cells_or_genes,
                        layers=layers,
                        heads=heads,
                        edge_type=edge_type
                    )
                    
                    # Update the main dictionary
                    attention_gene_matrix_dict["adj_matrix"] = accumulated_matrices["adj_matrix"]
                    attention_gene_matrix_dict["count_matrix"] = accumulated_matrices["count_matrix"]
                    print("✓ Results accumulated successfully")
                    
                except Exception as e:
                    print(f"❌ Error during parallel processing: {e}")
                    import traceback
                    traceback.print_exc()
                    print("⚠️ Falling back to sequential processing...")
                    args.parallel = False
                
            else:
                print(f"⚠️ Only 1 GPU available, falling back to sequential processing")
                args.parallel = False
        
        if not args.parallel:
            print(f"🐌 Using SEQUENTIAL processing on device: {device}")
            # Initialize attention summarizer
            attention_summarizer = AttentionSummarizer(
                edge_type=edge_type,
                gene_to_idx=gene_to_idx,
                cell_to_idx=cell_to_idx
            )
            # Process each batch sequentially
            for batch_idx, batch in enumerate(tqdm(dm.train[:max_batch_idx], desc="Processing batches")):
                with torch.no_grad():
                    batch = batch.to(device)
                    x_dict = batch.x_dict
                    edge_index_dict = batch.edge_index_dict
                    _, attention_weights = hetero_model(x_dict, edge_index_dict)
                    
                    transcript_ids = batch['tx'].id.cpu().numpy()
                    gene_names_batch = [id_to_gene[id] for id in transcript_ids]
                    
                    cell_ids_batch = batch['bd'].id
                    
                    attention_df = extract_attention_df(
                        attention_weights=attention_weights,
                        gene_names=gene_names_batch,
                        cell_ids=cell_ids_batch,
                        edge_type=edge_type,
                        cell_types_dict=cell_types_dict
                    )
                    
                    for layer_idx in range(layers):
                        for head_idx in range(heads):
                            adj_matrix, count_matrix = attention_summarizer.summarize_attention_by_gene_df(
                                attention_df, 
                                layer_idx=layer_idx, 
                                head_idx=head_idx
                            )
                            attention_gene_matrix_dict["adj_matrix"][layer_idx][head_idx] += adj_matrix
                            attention_gene_matrix_dict["count_matrix"][layer_idx][head_idx] += count_matrix
        
        # Compute the average attention matrix
        for layer_idx in range(layers):
            for head_idx in range(heads):
                attention_gene_matrix_dict["adj_avg_matrix"][layer_idx][head_idx] = safe_divide_sparse_numpy(attention_gene_matrix_dict["adj_matrix"][layer_idx][head_idx], attention_gene_matrix_dict["count_matrix"][layer_idx][head_idx])
        
        # path suffix if checkpoint_path is provided
        if str(args.checkpoint_path).endswith('.ckpt'):
            path_suffix = str(args.checkpoint_path).split('/')[-3] # reserve the folder align_05_type_2
        else:
            path_suffix = None
        
        # Save results
        with open(results_dir / f'attention_gene_matrix_dict_{model_type}_{edge_type}_test_{test_mode}_{path_suffix}.pkl', 'wb') as f:
                pickle.dump(attention_gene_matrix_dict, f)
    else:
        print(f"Loading results from {results_dir / f'attention_gene_matrix_dict_{model_type}_{edge_type}_{test_mode}.pkl'}")
        # Load results
        with open(results_dir / f'attention_gene_matrix_dict_{model_type}_{edge_type}_{test_mode}_{path_suffix}.pkl', 'rb') as f:
            attention_gene_matrix_dict = pickle.load(f)
    
    # Print summary statistics
    print(f"\nSummary:")
    print(f"Model type: {model_type}")
    print(f"Edge type: {edge_type}")
    print(f"Number of genes: {num_genes}")
    print(f"Number of layers: {layers}")
    print(f"Number of heads: {heads}")
    if edge_type == 'tx-bd':
        print(f"Number of cells: {len(selected_cell_ids)}")
        print(f"Matrix shape: {num_genes} x {len(selected_cell_ids)}")
    else:
        print(f"Matrix shape: {num_genes} x {num_genes}")
    

if __name__ == '__main__':
    main() 
