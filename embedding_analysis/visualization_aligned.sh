# CRC transcript level interactive
# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type no_seq --align_loss --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_no_seq/lightning_logs/3ta4i008/checkpoints/epoch=499-step=305500.ckpt --output_prefix no_seq_small_aligned_model # no_seq_small_aligned_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type no_seq --align_loss --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_no_seq/lightning_logs/w2j422f2/checkpoints/epoch=499-step=305500.ckpt --output_prefix no_seq_large_aligned_model # no_seq_large_aligned_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq --align_loss --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_seq/lightning_logs/x1dytuuh/checkpoints/epoch=499-step=402000.ckpt --output_prefix seq_small_major_aligned_model # seq_small_major_aligned_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq --align_loss --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_seq/lightning_logs/ihfv3ewu/checkpoints/epoch=499-step=402000.ckpt --output_prefix seq_small_minor_aligned_model # seq_small_minor_aligned_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq --align_loss --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_seq/lightning_logs/msfsvbdi/checkpoints/epoch=499-step=402000.ckpt --output_prefix seq_large_major_aligned_model # seq_large_major_aligned_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq --align_loss --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_seq/lightning_logs/e9cv8xgr/checkpoints/epoch=499-step=402000.ckpt --output_prefix seq_large_minor_aligned_model # seq_large_minor_aligned_model


# CRC gene level static
cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type no_seq --align_loss --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_no_seq/lightning_logs/3ta4i008/checkpoints/epoch=499-step=305500.ckpt --output_prefix no_seq_small_aligned_model # no_seq_small_aligned_model

cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type no_seq --align_loss --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_no_seq/lightning_logs/w2j422f2/checkpoints/epoch=499-step=305500.ckpt --output_prefix no_seq_large_aligned_model # no_seq_large_aligned_model

cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq --align_loss --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_seq/lightning_logs/x1dytuuh/checkpoints/epoch=499-step=402000.ckpt --output_prefix seq_small_major_aligned_model # seq_small_major_aligned_model

cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq --align_loss --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_seq/lightning_logs/ihfv3ewu/checkpoints/epoch=499-step=402000.ckpt --output_prefix seq_small_minor_aligned_model # seq_small_minor_aligned_model

cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq --align_loss --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_seq/lightning_logs/msfsvbdi/checkpoints/epoch=499-step=402000.ckpt --output_prefix seq_large_major_aligned_model # seq_large_major_aligned_model

cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq --align_loss --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model_align/segger_CRC_seq/lightning_logs/e9cv8xgr/checkpoints/epoch=499-step=402000.ckpt --output_prefix seq_large_minor_aligned_model # seq_large_minor_aligned_model