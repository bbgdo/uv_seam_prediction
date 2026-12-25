from __future__ import annotations

from pathlib import Path

import torch

from models.common.gnn_registry import SUPPORTED_GNN_MODELS, get_gnn_model
from models.common.gnn_train_data import apply_runtime_feature_selection
from models.common.gnn_train_loop import collect_logits_labels
from models.common.gnn_train_runtime import model_kwargs
from models.common.gnn_config import replace_config
from models.utils.dataset import filter_dataset_by_resolution, load_dataset, load_split_json_metadata, split_dataset
from preprocessing.feature_registry import resolve_feature_selection
from tools.utils.json_io import read_json
from tools.utils.reeval_common import SavedRun
from tools.utils.reeval_discovery import discover_saved_runs
from tools.utils.reeval_payloads import build_reevaluation_payload


def discover_saved_gnn_runs(args) -> list[SavedRun]:
    model = getattr(args, 'model', 'auto')
    models = SUPPORTED_GNN_MODELS if model == 'auto' else (model,)
    return discover_saved_runs(args, models)


def feature_selection_from_config(config: dict):
    flags = config.get('feature_flags') or {}
    return resolve_feature_selection(
        config.get('feature_group'),
        enable_ao=bool(flags.get('ao', False)),
        enable_dihedral=bool(flags.get('signed_dihedral', False)),
        enable_symmetry=bool(flags.get('symmetry', False)),
        enable_density=bool(flags.get('density', False)),
        enable_thickness_sdf=bool(flags.get('thickness_sdf', False)),
    )


def runtime_config_from_saved(config: dict):
    definition = get_gnn_model(config['model_name'])
    return replace_config(
        definition.train_config,
        hidden_size=config.get('hidden_dim'),
        num_layers=config.get('num_layers'),
        in_dim=config.get('in_dim'),
        dropout=config.get('dropout'),
        lr=config.get('lr'),
        pos_weight=config.get('pos_weight'),
        focal_gamma=config.get('focal_gamma'),
        patience=config.get('patience'),
        heads=config.get('heads'),
        skip_connections=config.get('skip_connections'),
        aggr=config.get('aggr'),
    )


def load_state_dict(path: Path, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or not all(torch.is_tensor(value) for value in checkpoint.values()):
        raise ValueError(f'checkpoint must contain a state dict: {path}')
    return checkpoint


def old_validation_best_metrics(run_dir: Path) -> dict | None:
    path = run_dir / 'val_threshold_sweep.json'
    if not path.exists():
        return None
    payload = read_json(path)
    if isinstance(payload, dict):
        return payload.get('best')
    return None


def evaluate_saved_gnn_run(
    target: SavedRun,
    *,
    device: torch.device,
    report_grid: list[float],
    threshold_decimals: int | None = None,
) -> dict:
    config = target.config
    selection = feature_selection_from_config(config)
    runtime_config = runtime_config_from_saved(config)
    definition = get_gnn_model(runtime_config.model_name)

    dataset = load_dataset(target.dataset_path)
    resolution_tag = config.get('resolution_tag', 'all')
    dataset = filter_dataset_by_resolution(dataset, resolution_tag)
    dataset = apply_runtime_feature_selection(dataset, selection)

    split_payload = load_split_json_metadata(target.split_path)
    split_dataset_path = split_payload.get('dataset_path') or None
    _, val, test, split_info = split_dataset(
        dataset,
        seed=target.seed,
        split_json_in=target.split_path,
        dataset_path=split_dataset_path,
        resolution_tag=resolution_tag,
    )

    model = definition.model_class(**model_kwargs(runtime_config)).to(device)
    model.load_state_dict(load_state_dict(target.checkpoint_path, device))
    model.eval()

    val_logits, val_labels = collect_logits_labels(model, val, device)
    test_logits, test_labels = collect_logits_labels(model, test, device)

    return build_reevaluation_payload(
        target=target,
        model_name=runtime_config.model_name,
        display_name=definition.display_name,
        feature_selection={
            'feature_group': selection.feature_group,
            'feature_flags': selection.feature_flags.as_dict(),
            'feature_names': list(selection.feature_names),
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
        old_validation_best=old_validation_best_metrics(target.run_dir),
    )


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('--device cuda requested but CUDA is not available')
    return torch.device(name)
