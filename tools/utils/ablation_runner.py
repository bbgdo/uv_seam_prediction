from __future__ import annotations

import argparse
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

from models.common.gnn_registry import get_gnn_model
from preprocessing.feature_registry import PAPER14_FEATURE_NAMES

from .ablation_datasets import get_gnn_dataset_arg
from .ablation_reports import collect_success_record, failure_record
from .ablation_splits import resolve_control14_run_dir, split_json_for_seed, validate_saved_split
from .ablation_specs import (
    ABLATION_MODELS,
    BASELINE_EXPERIMENT,
    ExperimentSpec,
    experiment_feature_label,
    is_meshcnn_model,
)
from .json_io import read_json


TRAINING_SCRIPT = Path(__file__).resolve().parents[1] / 'run_training.py'


def build_train_command(
    *,
    spec: ExperimentSpec,
    dataset: str | None,
    meshcnn_dataset: str | None = None,
    run_dir: Path,
    split_json: Path,
    seed: int,
    resolution_tag: str,
    epochs: int,
    patience: int,
    model: str = 'graphsage',
    graphsage_mean: bool = False,
) -> list[str]:
    if model not in ABLATION_MODELS:
        choices = ', '.join(ABLATION_MODELS)
        raise ValueError(f"unsupported ablation model {model!r}; choose one of: {choices}")
    training_options = ['--epochs', str(epochs), '--patience', str(patience)]
    split_options = ['--seed', str(seed), '--split-json-in', str(split_json)]
    resolution_options = ['--resolution-tag', resolution_tag]
    if is_meshcnn_model(model):
        if not meshcnn_dataset:
            raise ValueError(f'{spec.name} requires a MeshCNN dataset')
        dataset = meshcnn_dataset
        options = training_options + split_options + resolution_options
    else:
        if not dataset:
            raise ValueError(f'{spec.name} requires a dataset')
        options = resolution_options + split_options + training_options

    command = [
        sys.executable,
        str(TRAINING_SCRIPT),
        '--model',
        model,
        '--dataset',
        dataset,
        '--run-dir',
        str(run_dir),
        *options,
        '--feature-group',
        spec.feature_group,
    ]
    if spec.enable_ao:
        command.append('--enable-ao')
    if spec.enable_dihedral:
        command.append('--enable-dihedral')
    if spec.enable_symmetry:
        command.append('--enable-symmetry')
    if spec.enable_density:
        command.append('--enable-density')
    if spec.enable_thickness_sdf:
        command.append('--enable-thickness-sdf')
    if graphsage_mean:
        command.append('--graphsage-mean')
    return command


def _validate_control14(run_dir: Path, model: str, mean: bool, seed: int, split_json: Path, resolution: str) -> None:
    config_path = run_dir / 'config.json'
    config = read_json(config_path) if config_path.is_file() else {}
    summary = read_json(run_dir / 'summary.json')
    if not isinstance(config, dict) or not isinstance(summary, dict) or 'runs' in summary:
        raise ValueError(f'{run_dir}: expected a single control14 run')

    expected_models = {model}
    if not is_meshcnn_model(model):
        expected_models.add(get_gnn_model(model).display_name)
    missing = {'model', 'feature_group'}
    if model == 'graphsage':
        missing.add('aggr')
    for metadata in (config, summary):
        if metadata.get('experiment') not in (None, BASELINE_EXPERIMENT):
            raise ValueError(f'{run_dir}: expected a control14 experiment')
        for key in ('model_name', 'model'):
            if metadata.get(key) is not None:
                if metadata[key] not in expected_models:
                    raise ValueError(f'{run_dir}: {key}={metadata[key]!r} does not match {model}')
                missing.discard('model')
        if model == 'graphsage' and metadata.get('aggr') is not None:
            expected_aggr = 'mean' if mean else 'lstm'
            if metadata['aggr'] != expected_aggr:
                raise ValueError(f'{run_dir}: expected GraphSAGE aggr={expected_aggr}')
            missing.discard('aggr')
        for features in (metadata, metadata.get('feature_metadata') or {}, metadata.get('model_config') or {}):
            if not isinstance(features, dict):
                raise ValueError(f'{run_dir}: expected control14 metadata objects')
            if features.get('feature_group') is not None:
                if features['feature_group'] != 'paper14':
                    raise ValueError(f'{run_dir}: control14 requires feature_group=paper14')
                missing.discard('feature_group')
            names = features.get('feature_names')
            if names is not None and names != list(PAPER14_FEATURE_NAMES):
                raise ValueError(f'{run_dir}: incompatible control14 feature_names')
            flags = features.get('feature_flags') or {}
            if not isinstance(flags, dict) or any(flags.values()):
                raise ValueError(f'{run_dir}: control14 cannot enable extra feature flags')
            for key in ('in_dim', 'feature_dim', 'in_channels'):
                if features.get(key) is not None and features[key] != 14:
                    raise ValueError(f'{run_dir}: control14 requires {key}=14')
    if missing:
        warnings.warn(f"{run_dir}: unverified control14 metadata ({', '.join(sorted(missing))})", stacklevel=2)
    validate_saved_split(run_dir, config, summary, split_json, seed, resolution)


def run_experiment(
    *,
    args: argparse.Namespace,
    spec: ExperimentSpec,
    runner=subprocess.run,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    model = getattr(args, 'model', 'graphsage')
    experiment_dir = Path(args.output_root) / model / 'experiments' / spec.name
    for seed in args.seeds:
        split_json = split_json_for_seed(args, seed)
        external_baseline = (
            resolve_control14_run_dir(
                getattr(args, 'control14_run_dir', None),
                model,
                seed,
                allow_direct_run=len(args.seeds) == 1,
            )
            if spec.name == BASELINE_EXPERIMENT
            else None
        )
        if external_baseline is not None:
            _validate_control14(
                external_baseline, model, getattr(args, 'graphsage_mean', False), seed, split_json, args.resolution_tag,
            )
            print(
                f"{model}: {spec.phase}/{spec.name} seed {seed} "
                f"features={experiment_feature_label(spec)} using baseline run {external_baseline}"
            )
            records.append(collect_success_record(seed, external_baseline, split_json))
            continue

        run_dir = experiment_dir / f'seed_{seed}'
        run_dir.mkdir(parents=True, exist_ok=True)
        command = build_train_command(
            spec=spec,
            dataset=get_gnn_dataset_arg(args),
            meshcnn_dataset=getattr(args, 'meshcnn_dataset', None),
            run_dir=run_dir,
            split_json=split_json,
            seed=seed,
            resolution_tag=args.resolution_tag,
            epochs=args.epochs,
            patience=args.patience,
            model=model,
            graphsage_mean=getattr(args, 'graphsage_mean', False),
        )

        print(
            f"{model}: {spec.phase}/{spec.name} seed {seed} "
            f"features={experiment_feature_label(spec)} run_dir={run_dir}"
        )
        try:
            runner(command, check=True)
            records.append(collect_success_record(seed, run_dir, split_json))
        except subprocess.CalledProcessError as exc:
            records.append(failure_record(seed, run_dir, split_json, f'train runner exited with {exc.returncode}'))
            if not args.keep_going:
                return records
        except Exception as exc:
            records.append(failure_record(seed, run_dir, split_json, str(exc)))
            if not args.keep_going:
                return records
    return records
