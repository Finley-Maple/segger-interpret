"""
Embedding extraction utilities for Segger visualizations.

This module houses the logic for collecting transcript, cell, and nucleus
embeddings from Segger models while keeping GPU memory usage under control.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import torch
from tqdm import tqdm


class EmbeddingExtractor:
    """Extracts and processes node embeddings from Segger model forward passes."""

    def __init__(self, device: torch.device | None = None):
        """
        Initialize the embedding extractor.

        Args:
            device: PyTorch device to use for computations
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def extract_batch_embeddings(
        self,
        model: torch.nn.Module,
        batch: Dict[str, torch.Tensor],
        return_on_device: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Extract embeddings from a single batch.

        Args:
            model: The trained Segger model (hetero)
            batch: Batch data containing x_dict and edge_index_dict
            return_on_device: If True, return embeddings on GPU for further processing.
                If False, return on CPU (safer, default)

        Returns:
            Dictionary containing extracted embeddings for node types
        """
        model.eval()

        with torch.no_grad():
            batch = batch.to(self.device)

            for edge_type, edge_index in batch.edge_index_dict.items():
                if edge_index.dim() != 2:
                    warnings.warn(
                        f"Skipping batch due to invalid edge_index shape for {edge_type}: "
                        f"expected 2D, got {edge_index.dim()}D with shape {edge_index.shape}"
                    )
                    return {}

            embeddings_dict, _ = model(batch.x_dict, batch.edge_index_dict)

            extracted_embeddings: Dict[str, torch.Tensor] = {}
            for node_type in ["tx", "bd"]:
                if node_type not in embeddings_dict:
                    continue
                tensor = embeddings_dict[node_type]
                if return_on_device:
                    extracted_embeddings[node_type] = tensor.clone()
                else:
                    extracted_embeddings[node_type] = tensor.detach().cpu()

            del embeddings_dict

            if hasattr(batch, "x_dict"):
                for key in list(batch.x_dict.keys()):
                    tensor = batch.x_dict[key]
                    if tensor.is_cuda:
                        del batch.x_dict[key]
            if hasattr(batch, "edge_index_dict"):
                for key in list(batch.edge_index_dict.keys()):
                    tensor = batch.edge_index_dict[key]
                    if tensor.is_cuda:
                        del batch.edge_index_dict[key]

        return extracted_embeddings

    def extract_embeddings_from_batches(
        self,
        model: torch.nn.Module,
        dataloader,
        max_batches: Optional[int] = None,
        gene_names_dict: Optional[Dict] = None,
        cell_types_dict: Optional[Dict] = None,
        transcripts_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Dict]:
        """
        Extract embeddings from multiple batches and aggregate metadata.
        """
        model.eval()

        if transcripts_df is not None:
            segger_lookup = (
                dict(zip(transcripts_df["transcript_id"], transcripts_df["segger_cell_id"]))
                if "segger_cell_id" in transcripts_df.columns
                else {}
            )
            if not segger_lookup and "cell_id" in transcripts_df.columns:
                segger_lookup = dict(zip(transcripts_df["transcript_id"], transcripts_df["cell_id"]))

            if gene_names_dict is None and {"transcript_id", "feature_name"} <= set(transcripts_df.columns):
                gene_names_dict = dict(zip(transcripts_df["transcript_id"], transcripts_df["feature_name"]))
        else:
            segger_lookup = {}

        cell_type_lookup = {str(k): v for k, v in (cell_types_dict or {}).items()}

        all_tx_embeddings: List[torch.Tensor] = []
        all_tx_metadata: List[Dict[str, Any]] = []
        all_bd_embeddings: List[torch.Tensor] = []
        all_bd_metadata: List[Dict[str, Any]] = []

        for batch_idx, batch in enumerate(dataloader):
            if max_batches and batch_idx >= max_batches:
                break

            batch_embeddings = self.extract_batch_embeddings(model, batch)

            if not batch_embeddings:
                del batch
                continue

            if "tx" in batch_embeddings:
                tx_emb = batch_embeddings["tx"]
                tx_ids = batch["tx"].id.detach().cpu().numpy()
                tx_pos = batch["tx"].pos.detach().cpu()

                all_tx_embeddings.append(tx_emb)

                for i, raw_tx_id in enumerate(tx_ids):
                    tx_id = raw_tx_id.item() if hasattr(raw_tx_id, "item") else raw_tx_id
                    segger_cell_id = segger_lookup.get(tx_id) if segger_lookup else None
                    if segger_cell_id is None and segger_lookup:
                        segger_cell_id = segger_lookup.get(str(tx_id))
                    if isinstance(segger_cell_id, str) and segger_cell_id.strip().lower() in {"none", ""}:
                        segger_cell_id = None
                    if pd.isna(segger_cell_id):
                        segger_cell_id = None
                    segger_cell_id_str = str(segger_cell_id) if segger_cell_id is not None else None

                    if cell_type_lookup:
                        cell_type = cell_type_lookup.get(segger_cell_id_str)
                    else:
                        cell_type = None

                    metadata = {
                        "node_id": tx_id,
                        "node_type": "tx",
                        "batch_idx": batch_idx,
                        "within_batch_idx": i,
                        "x": tx_pos[i, 0].item(),
                        "y": tx_pos[i, 1].item(),
                        "cell_id": segger_cell_id_str,
                        "segger_cell_id": segger_cell_id_str,
                        "cell_type": cell_type,
                    }

                    if gene_names_dict and tx_id in gene_names_dict:
                        metadata["gene_name"] = gene_names_dict[tx_id]
                    elif transcripts_df is not None and "transcript_id" in transcripts_df.columns:
                        match = transcripts_df[transcripts_df["transcript_id"] == tx_id]
                        metadata["gene_name"] = (
                            match["feature_name"].iloc[0] if not match.empty and "feature_name" in match.columns else f"tx_{tx_id}"
                        )
                    else:
                        metadata["gene_name"] = f"tx_{tx_id}"

                    all_tx_metadata.append(metadata)

            if "bd" in batch_embeddings:
                bd_emb = batch_embeddings["bd"]
                bd_ids = batch["bd"].id
                bd_pos = batch["bd"].pos.detach().cpu()

                all_bd_embeddings.append(bd_emb)

                for i, raw_bd_id in enumerate(bd_ids):
                    bd_id = raw_bd_id.item() if hasattr(raw_bd_id, "item") else raw_bd_id
                    bd_id_str = str(bd_id)
                    cell_type = cell_type_lookup.get(bd_id_str) if cell_type_lookup else None

                    all_bd_metadata.append(
                        {
                            "node_id": bd_id,
                            "node_type": "bd",
                            "batch_idx": batch_idx,
                            "within_batch_idx": i,
                            "x": bd_pos[i, 0].item(),
                            "y": bd_pos[i, 1].item(),
                            "cell_id": bd_id_str,
                            "cell_type": cell_type,
                        }
                    )

            del batch_embeddings, batch

        result: Dict[str, Dict[str, Union[torch.Tensor, pd.DataFrame]]] = {}

        if all_tx_embeddings:
            tx_embeddings = torch.cat(all_tx_embeddings, dim=0)
            tx_metadata_df = pd.DataFrame(all_tx_metadata)
            result["tx"] = {
                "embeddings": tx_embeddings,
                "metadata": tx_metadata_df,
            }

        if all_bd_embeddings:
            result["bd"] = {
                "embeddings": torch.cat(all_bd_embeddings, dim=0),
                "metadata": pd.DataFrame(all_bd_metadata),
            }

        return result

    def extract_gene_embeddings_from_batches(
        self,
        model: torch.nn.Module,
        dataloader,
        max_batches: Optional[int] = None,
        gene_names_dict: Optional[Dict] = None,
        transcripts_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Union[torch.Tensor, pd.DataFrame]]:
        """Memory-efficient extraction of gene embeddings by processing batches individually."""
        model.eval()

        if transcripts_df is not None and gene_names_dict is None:
            if {"transcript_id", "feature_name"} <= set(transcripts_df.columns):
                gene_names_dict = dict(zip(transcripts_df["transcript_id"], transcripts_df["feature_name"]))
            else:
                warnings.warn("transcripts_df missing required columns for gene name lookup.")

        device = next(model.parameters()).device

        if device.type == "cuda":
            print(
                f"Model device: {device}. Initial GPU memory: "
                f"{torch.cuda.memory_allocated(device) / 1024**3:.2f} GB allocated, "
                f"{torch.cuda.memory_reserved(device) / 1024**3:.2f} GB reserved"
            )
        else:
            print(f"Model device: {device}")

        gene_embedding_sums: Dict[str, torch.Tensor] = {}
        gene_transcript_counts: Dict[str, int] = {}
        gene_metadata_accumulator: Dict[str, Dict[str, float]] = {}

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader), total=len(dataloader), desc="Processing batches"
            ):
                if max_batches and batch_idx >= max_batches:
                    break

                try:
                    batch_embeddings = self.extract_batch_embeddings(model, batch, return_on_device=False)

                    if not batch_embeddings or "tx" not in batch_embeddings:
                        continue

                    if hasattr(batch, "to"):
                        batch = batch.to("cpu")

                    tx_emb_cpu = batch_embeddings["tx"]
                    tx_ids = batch["tx"].id.numpy()
                    tx_pos_cpu = batch["tx"].pos

                    batch_gene_names: List[str] = []
                    for tx_id in tx_ids:
                        if gene_names_dict and tx_id in gene_names_dict:
                            batch_gene_names.append(gene_names_dict[tx_id])
                        else:
                            batch_gene_names.append(f"tx_{tx_id}")

                    batch_gene_groups: Dict[str, List[int]] = defaultdict(list)
                    for i, gene_name in enumerate(batch_gene_names):
                        batch_gene_groups[gene_name].append(i)

                    for gene_name, indices_list in batch_gene_groups.items():
                        indices_cpu = torch.tensor(indices_list, dtype=torch.long)
                        gene_embedding_cpu = tx_emb_cpu[indices_cpu].mean(dim=0)
                        transcript_count = len(indices_list)

                        gene_positions_cpu = tx_pos_cpu[indices_cpu]
                        x_sum = gene_positions_cpu[:, 0].sum().item()
                        y_sum = gene_positions_cpu[:, 1].sum().item()

                        scale = gene_embedding_cpu * transcript_count

                        if gene_name in gene_embedding_sums:
                            gene_embedding_sums[gene_name] += scale
                            gene_transcript_counts[gene_name] += transcript_count
                        else:
                            gene_embedding_sums[gene_name] = scale
                            gene_transcript_counts[gene_name] = transcript_count
                            gene_metadata_accumulator[gene_name] = {
                                "x_sum": 0.0,
                                "y_sum": 0.0,
                                "total_transcripts": 0,
                            }

                        gene_metadata_accumulator[gene_name]["x_sum"] += x_sum
                        gene_metadata_accumulator[gene_name]["y_sum"] += y_sum
                        gene_metadata_accumulator[gene_name]["total_transcripts"] += transcript_count

                        del indices_cpu, gene_embedding_cpu, gene_positions_cpu

                    del tx_emb_cpu, tx_pos_cpu, batch_gene_groups, batch_gene_names, batch_embeddings

                finally:
                    del batch

                    if device.type == "cuda" and batch_idx % 10 == 0:
                        torch.cuda.empty_cache()
                        if batch_idx % 100 == 0:
                            allocated = torch.cuda.memory_allocated(device) / 1024**3
                            reserved = torch.cuda.memory_reserved(device) / 1024**3
                            print(f"  [Batch {batch_idx}] GPU: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

        if not gene_embedding_sums:
            print("Warning: No gene embeddings were successfully extracted from any batch")
            return {"embeddings": torch.empty((0, 0)), "metadata": pd.DataFrame()}

        gene_embeddings_list: List[torch.Tensor] = []
        gene_metadata_list: List[Dict[str, Any]] = []

        for gene_name in gene_embedding_sums.keys():
            final_embedding = gene_embedding_sums[gene_name] / gene_transcript_counts[gene_name]
            gene_embeddings_list.append(final_embedding)

            meta_acc = gene_metadata_accumulator[gene_name]
            gene_metadata_list.append(
                {
                    "gene_name": gene_name,
                    "transcript_count": gene_transcript_counts[gene_name],
                    "x": meta_acc["x_sum"] / meta_acc["total_transcripts"],
                    "y": meta_acc["y_sum"] / meta_acc["total_transcripts"],
                }
            )

        final_gene_embeddings = torch.stack(gene_embeddings_list, dim=0)
        final_gene_metadata = pd.DataFrame(gene_metadata_list)

        del gene_embeddings_list, gene_embedding_sums, gene_transcript_counts

        if device.type == "cuda":
            torch.cuda.empty_cache()
            print(
                f"Final GPU memory: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB allocated, "
                f"{torch.cuda.memory_reserved(device) / 1024**3:.2f} GB reserved"
            )

        return {
            "embeddings": final_gene_embeddings,
            "metadata": final_gene_metadata,
        }