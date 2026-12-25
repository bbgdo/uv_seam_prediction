from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from preprocessing.canonical_mesh import (
    build_feature_mesh_from_topology,
    validate_exact_edge_order,
    validated_edge_feature_names,
)
from preprocessing.compute_features import compute_edge_features_for_selection
from preprocessing.feature_registry import ResolvedFeatureSet
from preprocessing.label_sources import EXACT_OBJ_LABEL_SOURCE
from preprocessing.obj_parser import parse_obj
from preprocessing.seam_labels import SeamAudit, extract_seam_truth
from preprocessing.topology import WeldConfig, build_topology


@dataclass(frozen=True)
class LabeledMesh:
    mesh: trimesh.Trimesh
    unique_edges: np.ndarray
    edge_features: np.ndarray
    edge_labels: np.ndarray
    feature_names: list[str]
    seam_audit: SeamAudit
    weld_mode: str


def load_labeled_mesh(
    file_path: Path,
    feature_selection: ResolvedFeatureSet,
    endpoint_order: str,
    endpoint_seed: int,
) -> LabeledMesh:
    topology = build_topology(parse_obj(file_path), WeldConfig.exact())
    seam_truth = extract_seam_truth(topology)
    if seam_truth.audit.missing_uv_occurrences:
        raise ValueError(
            f'{EXACT_OBJ_LABEL_SOURCE} requires vt indices for every face corner; '
            f'missing occurrences={seam_truth.audit.missing_uv_occurrences}'
        )
    mesh = build_feature_mesh_from_topology(topology)
    if np.any(np.abs(mesh.vertices) > np.finfo(np.float32).max):
        raise ValueError(f'{file_path}: vertex coordinates exceed the float32 range')
    edge_features, unique_edges, _ = compute_edge_features_for_selection(
        mesh,
        feature_selection,
        endpoint_order=endpoint_order,
        rng_seed=endpoint_seed,
    )
    validate_exact_edge_order(unique_edges, topology.canonical_edges, file_path)
    feature_names = validated_edge_feature_names(feature_selection, edge_features, file_path)
    edge_labels = np.asarray(
        [seam_truth.seam_map[edge] for edge in topology.canonical_edges], dtype=np.float32
    )
    return LabeledMesh(
        mesh, unique_edges, edge_features, edge_labels, feature_names, seam_truth.audit, topology.weld_audit.mode
    )


def manifest_path_for_dataset(dataset_path: Path) -> Path:
    return dataset_path.with_name(f'{dataset_path.stem}_manifest.json')
