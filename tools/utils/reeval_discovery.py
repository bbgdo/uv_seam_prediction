from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from models.common.gnn_registry import SUPPORTED_GNN_MODELS
from tools.utils.ablation_specs import EXPERIMENT_SPECS
from tools.utils.ablation_splits import split_path_for_seed, validate_saved_split
from tools.utils.json_io import read_json
from tools.utils.reeval_common import SavedRun


SUPPORTED_MODELS = (*SUPPORTED_GNN_MODELS, 'sparsemeshcnn')


def _experiment_name(run_dir: Path, runs_root: Path) -> str | None:
    parts = run_dir.relative_to(runs_root).parts
    if 'experiments' in parts:
        index = parts.index('experiments')
        if index + 1 < len(parts):
            return parts[index + 1]
    name = run_dir.parent.name
    return name if name in EXPERIMENT_SPECS else None


def saved_model_name(config: dict) -> str | None:
    if config.get('model') == 'sparsemeshcnn':
        return 'sparsemeshcnn'
    name = config.get('model_name')
    return name if name in SUPPORTED_GNN_MODELS else None


def _read_run_metadata(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f'{path.parent} has best_model.pth but no {path.name}')
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f'{path} must contain a JSON object')
    return payload


def discover_saved_runs(args: Namespace, models: tuple[str, ...]) -> list[SavedRun]:
    runs_root = Path(args.runs_root)
    if not runs_root.is_dir():
        raise ValueError(f'--runs-root must be a directory: {runs_root}')
    splits_dir = Path(args.splits_dir)
    requested_experiments = set(args.experiments or [])
    requested_seeds = {int(seed) for seed in args.seeds or []}

    targets = []
    for checkpoint_path in sorted(runs_root.rglob('best_model.pth')):
        run_dir = checkpoint_path.parent
        experiment = _experiment_name(run_dir, runs_root)
        if requested_experiments and experiment not in requested_experiments:
            continue

        config_path = run_dir / 'config.json'
        config = _read_run_metadata(config_path)
        model = saved_model_name(config)
        if model is None:
            raise ValueError(f'{config_path} is missing supported model metadata')
        if model not in models:
            if getattr(args, 'materialize_reports', False):
                raise ValueError('report materialization requires a single-model --runs-root')
            continue

        required = ['dataset', 'seed']
        if model == 'sparsemeshcnn':
            required.extend(('feature_metadata', 'model_config'))
            dataset_override = getattr(args, 'meshcnn_dataset', None)
        else:
            required.extend(('in_dim', 'hidden_dim', 'num_layers', 'dropout'))
            if model == 'graphsage':
                required.append('skip_connections')
            dataset_override = getattr(args, 'gnn_dataset', None)
        missing = [key for key in required if config.get(key) is None]
        if missing:
            raise ValueError(f'{config_path} missing required field(s): {", ".join(missing)}')

        seed = int(config['seed'])
        if requested_seeds and seed not in requested_seeds:
            continue
        split_path = split_path_for_seed(splits_dir, seed)
        if not split_path.is_file():
            raise ValueError(f'missing frozen split JSON for seed {seed}: {split_path}')
        summary_path = run_dir / 'summary.json'
        summary = _read_run_metadata(summary_path)
        verified = validate_saved_split(
            run_dir, config, summary, split_path, seed, config.get('resolution_tag', 'all'),
        )
        targets.append(SavedRun(
            run_dir=run_dir,
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            summary_path=summary_path,
            split_path=split_path,
            dataset_path=Path(dataset_override or config['dataset']),
            experiment=experiment,
            seed=seed,
            config=config,
            summary=summary,
            split_verified=verified,
        ))

    if not targets:
        raise ValueError(f'no matching runs with best_model.pth for {", ".join(models)}')
    return targets
