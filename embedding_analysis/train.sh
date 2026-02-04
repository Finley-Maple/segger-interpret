# Note: Update paths below according to your environment
bsub -gpu num=1:j_exclusive=yes:gmem=15G -R "rusage[mem=100GB]" -M 100GB -n 4 -q gpu /bin/bash -l -c "source ~/.bashrc && python embedding_analysis/train.py --dataset CRC --enable_embedding_viz --learning_rate 1e-3 --model_size large --align_loss_weight 0 --wandb"

bsub -gpu num=1:j_exclusive=yes:gmem=15G -R "rusage[mem=100GB]" -M 100GB -n 4 -q gpu /bin/bash -l -c "source ~/.bashrc && python embedding_analysis/train.py --dataset CRC --learning_rate 1e-3 --model_size small --align_loss_weight 0 --wandb"



