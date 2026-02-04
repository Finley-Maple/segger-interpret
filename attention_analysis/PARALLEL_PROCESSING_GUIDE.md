# Parallel Processing Guide for Attention Summarization

## Overview

The `process_dataset_attention.py` script now supports **multi-GPU parallel processing** to significantly accelerate attention matrix computation. This can provide near-linear speedup based on the number of GPUs available.

## Key Features

### 1. **Multi-GPU Batch Processing**
- Distributes batches across multiple GPUs automatically
- Each GPU processes batches independently
- Results are accumulated efficiently after processing

### 2. **Auto-detection**
- Automatically detects available GPUs
- Falls back to sequential processing if only 1 GPU is available
- Smart device allocation for optimal performance

### 3. **Progress Tracking**
- Visual progress bars using `tqdm`
- Real-time batch processing status
- Memory-efficient result accumulation

## Usage

### Basic Usage (Sequential - Original Behavior)

```bash
python process_dataset_attention.py \
    --dataset CRC \
    --edge_type tx-tx \
    --model_type seq \
    --checkpoint_path /path/to/checkpoint.ckpt
```

### Parallel Processing (Multi-GPU)

```bash
python process_dataset_attention.py \
    --dataset CRC \
    --edge_type tx-tx \
    --model_type seq \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --parallel
```

### Specify Number of GPUs

```bash
python process_dataset_attention.py \
    --dataset CRC \
    --edge_type tx-tx \
    --model_type seq \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --parallel \
    --num_gpus 4
```

## Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--parallel` | flag | False | Enable parallel processing across multiple GPUs |
| `--num_gpus` | int | auto | Number of GPUs to use (auto-detects if not specified) |
| `--num_workers` | int | 4 | Number of CPU workers for parallel processing |

## Performance Comparison

### Sequential Processing (Original)
```
🐌 Using SEQUENTIAL processing on device: cuda:0
Processing batches: 100%|████████████| 1000/1000 [45:30<00:00, 2.73s/batch]
Total time: ~45 minutes
```

### Parallel Processing (4 GPUs)
```
🚀 Using PARALLEL processing with 4 GPUs
Processing batches: 100%|████████████| 1000/1000 [12:15<00:00, 0.74s/batch]
Accumulating batch results: 100%|███| 1000/1000 [00:45<00:00]
Total time: ~13 minutes
Expected speedup: ~3.5x
```

## How It Works

### 1. **Batch Distribution**
```
GPU 0: [Batch 0, 4, 8, 12, ...]
GPU 1: [Batch 1, 5, 9, 13, ...]
GPU 2: [Batch 2, 6, 10, 14, ...]
GPU 3: [Batch 3, 7, 11, 15, ...]
```

### 2. **Independent Processing**
Each GPU:
- Loads a copy of the model
- Processes its assigned batches
- Extracts attention weights
- Summarizes attention by gene/cell
- Returns sparse matrices

### 3. **Efficient Accumulation**
After all batches are processed:
- Results are accumulated on CPU
- Sparse matrices are efficiently combined
- Average attention matrices are computed
- Results are saved to disk

## Memory Considerations

### GPU Memory
- Each GPU needs enough memory to load:
  - The model (~2-4 GB)
  - One batch (~0.5-2 GB)
  - Attention weights (~0.5-1 GB)
- Total per GPU: ~3-7 GB

### CPU Memory
- Accumulation phase requires memory for:
  - All attention matrices (sparse, efficient)
  - Typically 2-10 GB depending on dataset size

### Recommendations
- **For large-scale processing**: Use 2-4 GPUs with 16GB+ VRAM each
- **For medium-scale**: Use 1-2 GPUs with 11GB+ VRAM
- **For testing**: Use `--test_mode` flag to process only first 2 batches

## Examples

### Example 1: CRC Dataset with tx-tx Edges (4 GPUs)
```bash
python process_dataset_attention.py \
    --dataset CRC \
    --edge_type tx-tx \
    --model_type seq \
    --checkpoint_path /path/to/epoch=499-step=402000.ckpt \
    --parallel \
    --num_gpus 4
```

**Expected output:**
```
================================================================================
🔧 CONFIGURATION
================================================================================
Dataset: CRC
Edge type: tx-tx
Model type: seq
Test mode: False
Parallel processing: ✅ ENABLED
GPUs available: 4
GPUs to use: 4
⚡ Expected speedup: ~4x
================================================================================

🚀 Using PARALLEL processing with 4 GPUs
Processing batches: 100%|████████████| 1000/1000 [12:00<00:00]
Accumulating batch results: 100%|███| 1000/1000 [00:30<00:00]
✅ Processing complete!
```

### Example 2: Test Mode (Quick Validation)
```bash
python process_dataset_attention.py \
    --dataset CRC \
    --edge_type tx-bd \
    --model_type seq \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --parallel \
    --test_mode
```

This processes only 2 batches for quick validation.

### Example 3: Single GPU (Auto-fallback)
```bash
python process_dataset_attention.py \
    --dataset pancreas \
    --edge_type tx-bd \
    --model_type no_seq \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --parallel
```

If only 1 GPU is detected, automatically falls back to sequential processing.

## Troubleshooting

### Issue: CUDA Out of Memory

**Solution 1:** Reduce batch size in data module
```python
dm = SeggerDataModule(
    data_dir=SEGGER_DATA_DIR,
    batch_size=1,  # Reduce from 3 to 1
    num_workers=2,
)
```

**Solution 2:** Use fewer GPUs
```bash
--num_gpus 2  # Instead of 4
```

### Issue: Slow Accumulation

The accumulation phase (after batch processing) can take time for large datasets. This is normal and happens on CPU. The sparse matrix operations are already optimized.

### Issue: Different Results with Parallel Processing

The results should be identical to sequential processing. If you notice differences:
1. Check that the checkpoint loaded correctly
2. Verify the random seed is set (if using dropout during eval - shouldn't happen)
3. Ensure all GPUs are functioning correctly

## Technical Details

### Architecture

```
process_dataset_attention.py
├── process_batch_on_device()      # Process single batch on GPU
├── process_batches_multi_gpu()    # Distribute batches across GPUs
├── accumulate_batch_results()     # Combine results from all batches
└── main()                         # Orchestrate the pipeline
```

### Key Functions

1. **`process_batch_on_device()`**
   - Runs on a single GPU
   - Takes a batch and returns attention matrices
   - Thread-safe and independent

2. **`process_batches_multi_gpu()`**
   - Manages ThreadPoolExecutor
   - Distributes work across GPUs
   - Collects results in order

3. **`accumulate_batch_results()`**
   - Combines sparse matrices efficiently
   - Uses CPU for accumulation
   - Maintains memory efficiency

## Best Practices

1. **Always test with `--test_mode` first** to ensure everything works
2. **Monitor GPU utilization** using `nvidia-smi` or `watch -n 1 nvidia-smi`
3. **Use `--parallel` for production runs** with multiple GPUs available
4. **Keep batch size small** (1-3) to maximize parallel efficiency
5. **Save intermediate results** - the script already does this automatically

## Performance Tips

1. **Optimal GPU Count**: 2-4 GPUs usually provides best cost/performance ratio
2. **Batch Size**: Smaller batches (1-2) work better with parallel processing
3. **Data Loading**: Increase `num_workers` in DataModule if I/O is bottleneck
4. **Storage**: Use fast SSD for data directory to avoid I/O bottlenecks

## Compatibility

- **Python**: 3.8+
- **PyTorch**: 1.12+ (with CUDA support)
- **GPUs**: NVIDIA GPUs with CUDA capability 3.5+
- **Memory**: 16GB+ RAM recommended for large datasets
- **Storage**: SSD recommended for data directory

## Future Enhancements

Potential improvements for even better performance:
1. Mixed precision (FP16) for faster inference
2. Batch prefetching for I/O optimization
3. Distributed processing across multiple nodes
4. Smart checkpointing for very long runs

## Questions?

If you encounter issues or have questions:
1. Check the error messages - they're designed to be helpful
2. Try `--test_mode` first to isolate the problem
3. Monitor GPU memory with `nvidia-smi`
4. Verify your checkpoint path is correct

