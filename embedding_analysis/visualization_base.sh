# CRC transcript level interactive
# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type no_seq  --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_no_seq/lightning_logs/fubmkf0x/checkpoints --output_prefix no_seq_small_base_model # no_seq_small_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type no_seq  --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_no_seq/lightning_logs/62hq9fsg/checkpoints --output_prefix no_seq_large_base_model # no_seq_large_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq  --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_seq/lightning_logs/v6ae0snp/checkpoints --output_prefix seq_small_major_base_model # seq_small_major_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq  --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_seq/lightning_logs/tml2uw63/checkpoints --output_prefix seq_small_minor_base_model # seq_small_minor_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq  --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_seq/lightning_logs/bj44nmur/checkpoints --output_prefix seq_large_major_base_model # seq_large_major_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq  --spatial_region 3600 3800 2500 2700 --create_interactive_plots --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_seq/lightning_logs/y3zppbpb/checkpoints --output_prefix seq_large_minor_base_model # seq_large_minor_base_model


# CRC gene level static
# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type no_seq  --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_no_seq/lightning_logs/fubmkf0x/checkpoints --output_prefix no_seq_small_base_model # no_seq_small_base_model

cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type no_seq  --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_no_seq/lightning_logs/62hq9fsg/checkpoints --output_prefix no_seq_large_base_model # no_seq_large_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq  --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_seq/lightning_logs/v6ae0snp/checkpoints --output_prefix seq_small_major_base_model # seq_small_major_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq  --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_seq/lightning_logs/tml2uw63/checkpoints --output_prefix seq_small_minor_base_model # seq_small_minor_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq  --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_seq/lightning_logs/bj44nmur/checkpoints --output_prefix seq_large_major_base_model # seq_large_major_base_model

# cd embedding_analysis && python post_embedding_visualization.py --dataset CRC --model_type seq  --all_regions --create_gene_level_plot --segger_model_path /dkfz/cluster/gpu/data/OE0606/fengyun/segger_model/segger_CRC_seq/lightning_logs/y3zppbpb/checkpoints --output_prefix seq_large_minor_base_model # seq_large_minor_base_model