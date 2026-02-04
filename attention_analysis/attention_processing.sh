# tx-tx
# Note: Update paths below according to your environment

bsub -R "rusage[mem=180G]" -n 64 -q long /bin/bash -l -c "source ~/.bashrc && python attention_analysis/process_dataset_attention.py --dataset pancreas --edge_type tx-tx --model_type no_seq --checkpoint_path /path/to/checkpoint.ckpt --parallel --num_workers 64"

bsub -R "rusage[mem=180G]" -n 12 -q long /bin/bash -l -c "source ~/.bashrc && python attention_analysis/process_dataset_attention.py --dataset CRC --edge_type tx-tx --model_type seq --checkpoint_path /path/to/checkpoint.ckpt"

bsub -gpu num=4:j_exclusive=yes:gmem=11.9G -q gpu-lowprio /bin/bash -l -c "source ~/.bashrc && python attention_analysis/process_dataset_attention.py --dataset CRC --edge_type tx-tx --model_type seq --checkpoint_path /path/to/checkpoint.ckpt --test_mode --parallel --num_gpus 4"

bsub -R "rusage[mem=180G]" -n 64 -q verylong /bin/bash -l -c "source ~/.bashrc && python attention_analysis/process_dataset_attention.py --dataset CRC --edge_type tx-bd --model_type seq --checkpoint_path /path/to/checkpoint.ckpt --parallel --num_workers 64"