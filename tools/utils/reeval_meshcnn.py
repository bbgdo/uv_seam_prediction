from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

import torch

from models.meshcnn_full.mesh import load_meshcnn_dataset
from models.meshcnn_full.model import MeshCNNSegmenter
from models.meshcnn_full.training_data import load_manifest, slice_meshcnn_dataset_features
from models.meshcnn_full.training_loop import predict_logits_labels
from models.utils.dataset import filter_dataset_by_resolution, load_split_json_metadata, split_dataset
from preprocessing.feature_registry import resolve_feature_selection
from tools.utils.json_io import read_json
from tools.utils.reeval_common import SavedRun
from tools.utils.reeval_discovery import discover_saved_runs
from tools.utils.reeval_payloads import build_reevaluation_payload


def discover_saved_meshcnn_runs(args: Namespace) -> list[SavedRun]:
    return discover_saved_runs(args, ('sparsemeshcnn',))


def meshcnn_feature_selection(config: dict[str, Any]):
    metadata = config.get('feature_metadata') or {}
    flags = metadata.get('feature_flags') or {}
    return resolve_feature_selection(
        metadata.get('feature_group'),
        enable_ao=bool(flags.get('ao', False)),
        enable_dihedral=bool(flags.get('signed_dihedral', False)),
        enable_symmetry=bool(flags.get('symmetry', False)),
        enable_density=bool(flags.get('density', False)),
        enable_thickness_sdf=bool(flags.get('thickness_sdf', False)),
    )


def load_meshcnn_state(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get('model_state'), dict):
        return checkpoint['model_state']
    if isinstance(checkpoint, dict) and all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint
    raise ValueError(f'checkpoint must contain a SparseMeshCNN state dict: {path}')


def meshcnn_model_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    raw = dict(config.get('model_config') or {})
    allowed = {'in_channels', 'hidden_channels', 'dropout', 'pool_ratios', 'min_edges'}
    kwargs = {key: raw[key] for key in allowed if key in raw}
    if 'pool_ratios' in kwargs:
        kwargs['pool_ratios'] = tuple(float(value) for value in kwargs['pool_ratios'])
    return kwargs


def old_meshcnn_validation_best_metrics(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / 'val_threshold_sweep.json'
    if not path.exists():
        return None
    payload = read_json(path)
    if isinstance(payload, dict):
        return payload.get('best')
    return None


def evaluate_saved_meshcnn_run(
    target: SavedRun,
    *,
    device: torch.device,
    report_grid: list[float],
    threshold_decimals: int | None = None,
) -> dict[str, Any]:
    config = target.config
    selection = meshcnn_feature_selection(config)
    dataset = load_meshcnn_dataset(target.dataset_path)
    resolution_tag = config.get('resolution_tag', 'all')
    dataset = filter_dataset_by_resolution(dataset, resolution_tag)
    dataset, feature_metadata = slice_meshcnn_dataset_features(
        dataset,
        selection,
        load_manifest(target.dataset_path),
    )

    split_payload = load_split_json_metadata(target.split_path)
    split_dataset_path = split_payload.get('dataset_path') or None
    _, val, test, split_info = split_dataset(
        dataset,
        seed=target.seed,
        split_json_in=target.split_path,
        dataset_path=split_dataset_path,
        resolution_tag=resolution_tag,
    )

    model = MeshCNNSegmenter(**meshcnn_model_kwargs(config)).to(device)
    model.load_state_dict(load_meshcnn_state(target.checkpoint_path, device))
    model.eval()

    val_logits, val_labels = predict_logits_labels(model, val, device)
    test_logits, test_labels = predict_logits_labels(model, test, device)

    return build_reevaluation_payload(
        target=target,
        model_name='sparsemeshcnn',
        display_name='SparseMeshCNN',
        feature_selection={
            'feature_group': selection.feature_group,
            'feature_flags': selection.feature_flags.as_dict(),
            'feature_names': list(selection.feature_names),
            'feature_metadata': feature_metadata,
        },
        split_info=split_info,
        val_graphs=len(val),
        test_graphs=len(test),
        val_logits=val_logits,
        val_labels=val_labels,
        test_logits=test_logits,
        test_labels=test_labels,
        report_grid=report_grid,
        threshold_decimals=threshold_decimals,
        old_validation_best=old_meshcnn_validation_best_metrics(target.run_dir),
    )
