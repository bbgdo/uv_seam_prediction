from pathlib import Path

import numpy as np
import trimesh

from preprocessing.feature_registry import ResolvedFeatureSet
from preprocessing.label_sources import EXACT_OBJ_LABEL_SOURCE


def resolve_endpoint_order(feature_group: str, endpoint_order: str) -> str:
    if endpoint_order != 'auto':
        return endpoint_order
    return 'random' if feature_group == 'paper14' else 'fixed'


def build_feature_mesh_from_topology(
    topology,
    empty_message: str = 'exact_obj requires a non-empty OBJ mesh',
) -> trimesh.Trimesh:
    vertices = np.asarray(topology.canonical_vertices, dtype=np.float64)
    faces = np.asarray([face.vertex_ids for face in topology.canonical_faces], dtype=np.int64)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(empty_message)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def validate_exact_edge_order(unique_edges: np.ndarray, canonical_edges: tuple, file_path: Path) -> None:
    expected_edges = np.asarray(canonical_edges, dtype=np.int64).reshape((-1, 2))
    if np.array_equal(unique_edges, expected_edges):
        return

    detail = ''
    if unique_edges.shape == expected_edges.shape:
        mismatch_rows = np.flatnonzero(np.any(unique_edges != expected_edges, axis=1))
        if len(mismatch_rows) > 0:
            idx = int(mismatch_rows[0])
            detail = f'; first mismatch at {idx}: features={tuple(unique_edges[idx])}, topology={tuple(expected_edges[idx])}'
    else:
        detail = f'; features shape={unique_edges.shape}, topology shape={expected_edges.shape}'

    raise ValueError(
        f'{EXACT_OBJ_LABEL_SOURCE} edge order mismatch for {file_path.name}: '
        f'feature_edges={len(unique_edges)}, topology_edges={len(expected_edges)}{detail}'
    )


def validated_edge_feature_names(
    feature_selection: ResolvedFeatureSet,
    edge_features: np.ndarray,
    file_path: Path,
) -> list[str]:
    if edge_features.ndim != 2:
        raise ValueError(f'{file_path.name}: edge_features must be rank-2, got shape {edge_features.shape}')

    feature_names = list(feature_selection.feature_names)
    feature_dim = int(edge_features.shape[1])
    if len(feature_names) != feature_dim:
        raise ValueError(
            f'{file_path.name}: resolved feature_names length {len(feature_names)} does not match '
            f'computed edge feature dim {feature_dim}; feature_names={feature_names}'
        )
    return feature_names
