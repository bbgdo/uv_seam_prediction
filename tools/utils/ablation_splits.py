from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

from models.utils.dataset import SPLIT_GROUP_KEYS, load_split_json_metadata, split_dataset

from .ablation_specs import BASELINE_EXPERIMENT


def split_path_for_seed(splits_dir: Path, seed: int) -> Path:
    return splits_dir / f'seed_{seed}.json'


def validate_saved_split(
    run_dir: Path, config: dict, summary: dict, split_path: Path, seed: int, resolution_tag: str,
) -> bool:
    """Compare family membership independently of dataset location and group order."""
    requested = load_split_json_metadata(split_path)
    verified = set()
    for subset, key in SPLIT_GROUP_KEYS.items():
        if key in requested and not requested[key]:
            raise ValueError(f'{split_path}: empty split: {subset}')
    for metadata in (config, summary):
        split = metadata.get('split') or {}
        if not isinstance(split, dict):
            raise ValueError(f'{run_dir}: expected a split object')
        for key, expected in (('seed', seed), ('resolution_tag', resolution_tag)):
            for source in (metadata, split, requested):
                value = source.get(key)
                if value is not None and str(value) != str(expected):
                    raise ValueError(f'{run_dir}: {key}={value!r} conflicts with {expected!r} for {split_path}')
            if requested.get(key) is not None and (metadata.get(key) is not None or split.get(key) is not None):
                verified.add(key)
        for subset, key in SPLIT_GROUP_KEYS.items():
            saved = split.get(subset, split.get(key))
            if saved is None:
                continue
            groups = requested.get(key)
            for ids in (saved, groups):
                if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
                    raise ValueError(f'{run_dir}: expected a list of {subset} group IDs for {split_path}')
            if sorted(saved) != sorted(groups):
                raise ValueError(f'{run_dir}: {subset} group membership differs from {split_path}')
            verified.add(subset)

    missing = {'seed', 'resolution_tag', *SPLIT_GROUP_KEYS} - verified
    if missing:
        warnings.warn(f"{run_dir}: unverified split metadata ({', '.join(sorted(missing))})", stacklevel=2)
    return not missing


def split_json_for_seed(args: argparse.Namespace, seed: int) -> Path:
    split_json_in = getattr(args, 'split_json_in', None)
    if split_json_in:
        return Path(split_json_in)
    return split_path_for_seed(Path(args.splits_dir), seed)


def _validate_split_metadata(payload: dict[str, Any], split_json: Path, args: argparse.Namespace, seed: int) -> None:
    missing = [
        key for key in ('train_group_ids', 'val_group_ids', 'test_group_ids', 'seed', 'resolution_tag')
        if key not in payload
    ]
    if missing:
        raise ValueError(f"{split_json} missing required field(s): {', '.join(sorted(missing))}")
    if int(payload['seed']) != int(seed):
        raise ValueError(f"{split_json} seed={payload['seed']!r} does not match requested seed={seed}")
    if payload.get('resolution_tag') != args.resolution_tag:
        raise ValueError(
            f"{split_json} resolution_tag={payload.get('resolution_tag')!r} "
            f"does not match requested resolution_tag={args.resolution_tag!r}"
        )
    if payload.get('dataset_path') not in (None, ''):
        raise ValueError(
            f"{split_json} is tied to dataset_path={payload.get('dataset_path')!r}; "
            "ablation splits must be dataset-agnostic so paper14 and custom runs reuse identical groups"
        )


def generate_split_files(
    *,
    source_dataset: list,
    splits_dir: Path,
    seeds: list[int],
    resolution_tag: str,
    val_ratio: float,
    test_ratio: float,
) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        split_path = split_path_for_seed(splits_dir, seed)
        if split_path.exists():
            continue
        split_dataset(
            source_dataset,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            split_json_out=split_path,
            require_nonempty=True,
            dataset_path=None,
            resolution_tag=resolution_tag,
        )


def validate_split_files(args: argparse.Namespace, datasets: dict[str, list]) -> None:
    for seed in args.seeds:
        split_json = split_json_for_seed(args, seed)
        if not split_json.exists():
            raise ValueError(f"missing split JSON for seed {seed}: {split_json}")
        payload = load_split_json_metadata(split_json)
        _validate_split_metadata(payload, split_json, args, seed)
        for dataset in datasets.values():
            split_dataset(
                dataset,
                split_json_in=split_json,
                require_nonempty=True,
                dataset_path=None,
                resolution_tag=args.resolution_tag,
            )


def resolve_control14_run_dir(path: str | None, model: str, seed: int, *, allow_direct_run: bool) -> Path | None:
    if not path:
        return None
    root = Path(path)
    candidates = (
        root / f'seed_{seed}',
        root / model / 'experiments' / BASELINE_EXPERIMENT / f'seed_{seed}',
        root / 'experiments' / BASELINE_EXPERIMENT / f'seed_{seed}',
        root / BASELINE_EXPERIMENT / f'seed_{seed}',
    )
    for candidate in candidates:
        if (candidate / 'summary.json').exists():
            return candidate
    if allow_direct_run and (root / 'summary.json').exists():
        return root
    raise ValueError(f'control14 run dir for seed {seed} must contain summary.json: {root}')
