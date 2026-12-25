from contextlib import contextmanager, redirect_stdout
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from models.meshcnn_full.mesh import load_meshcnn_dataset
from models.utils.dataset import load_dataset
from preprocessing.augment_meshes import augment_obj_file, main as augment_main
from preprocessing.compute_features import compute_edge_features, main as inspect_features
from preprocessing.obj_parser import parse_obj
from preprocessing.build_gnn_dataset import (
    build_dual_data,
    main as build_dataset_main,
    manifest_path_for_dataset,
    process_mesh,
    validate_saved_gnn_feature_metadata,
)
from preprocessing.canonical_mesh import build_feature_mesh_from_topology
from preprocessing.build_meshcnn_dataset import build_meshcnn_sample, main as build_meshcnn_dataset
from preprocessing.feature_registry import PAPER14_FEATURE_NAMES, resolve_feature_selection
from preprocessing.seam_labels import extract_seam_truth
from preprocessing.topology import WeldConfig, build_topology


NON_SEAM_SHARED_EDGE = """
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3
f 1/1 3/3 4/4
"""


@contextmanager
def _obj_file(text: str):
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'fixture.obj'
        path.write_text(text, encoding='utf-8')
        yield path


@contextmanager
def _mesh_dir(text: str):
    with tempfile.TemporaryDirectory() as temp_dir:
        mesh_dir = Path(temp_dir) / 'meshes'
        mesh_dir.mkdir()
        (mesh_dir / 'fixture.obj').write_text(text, encoding='utf-8')
        yield mesh_dir


@contextmanager
def _mesh_dir_with_files(files: dict[str, str]):
    with tempfile.TemporaryDirectory() as temp_dir:
        mesh_dir = Path(temp_dir) / 'meshes'
        mesh_dir.mkdir()
        for name, text in files.items():
            (mesh_dir / name).write_text(text, encoding='utf-8')
        yield mesh_dir


def _topology_and_truth(path: Path):
    topology = build_topology(parse_obj(path), WeldConfig.exact())
    return topology, extract_seam_truth(topology)


class ExactObjDatasetGraphTests(unittest.TestCase):
    def test_converters_reject_collisions_without_renaming_numbered_models(self):
        with patch.dict('sys.modules', bpy=Mock()):
            from preprocessing import convert_to_obj
            from preprocessing.autodesk_char_gen import fbx_to_obj

        with _mesh_dir_with_files({'body.fbx': '', 'body_1.fbx': ''}) as source:
            out = source.parent / 'out'
            argv = ['blender', '--', str(source), '--out', str(out)]
            with patch('sys.argv', argv), patch.object(fbx_to_obj, 'process_fbx', return_value=True) as export:
                fbx_to_obj.main()
                self.assertEqual(export.call_count, 2)
                existing = out / 'body.obj'
                existing.write_text('preserve')
                for converter in (fbx_to_obj, convert_to_obj):
                    with self.assertRaisesRegex(FileExistsError, 'body.obj'):
                        converter.main()
                self.assertEqual(existing.read_text(), 'preserve')
                self.assertEqual(list(out.iterdir()), [existing])
        with _mesh_dir_with_files({'body.fbx': '', 'body.glb': ''}) as source:
            with patch('sys.argv', ['blender', '--', str(source)]), self.assertRaisesRegex(ValueError, 'multiple inputs'):
                convert_to_obj.main()

    def test_repeated_obj_copy_preserves_existing_file(self):
        with patch.dict('sys.modules', bpy=Mock()):
            from preprocessing import convert_to_obj

        with _mesh_dir('original') as source, patch('sys.argv', ['blender', '--', str(source)]):
            convert_to_obj.main()
            (source / 'fixture.obj').write_text('changed')
            with self.assertRaises(FileExistsError):
                convert_to_obj.main()
            self.assertEqual((source.parent / 'meshes_OBJ/already_obj/fixture.obj').read_text(), 'original')

    def test_nonfinite_obj_coordinates_identify_source_and_line(self):
        for line in ('v 1 nan 3', 'vt inf 0', 'vn 0 0 -1e400'):
            with self.subTest(line=line), _obj_file('# mesh\n' + line) as path:
                with self.assertRaisesRegex(ValueError, 'fixture.obj: line 2: non-finite'):
                    parse_obj(path)
        with _obj_file(NON_SEAM_SHARED_EDGE.replace('v 0 0 0', 'v 1e100 0 0')) as path:
            with self.assertRaisesRegex(ValueError, 'fixture.obj.*float32'):
                build_meshcnn_sample(path, resolve_feature_selection('paper14'))

    def test_nonfinite_augmentation_does_not_create_copies(self):
        with _obj_file('v 0 nan 1') as path:
            with self.assertRaisesRegex(ValueError, 'fixture.obj: non-finite'):
                augment_obj_file(path, 1, True, 0.1, False, 1, 0.1, 1, 1, np.random.default_rng(42))
            with patch('sys.argv', ['augment', str(path.parent), '--enable-noise', '--noise', 'inf']):
                with self.assertRaises(SystemExit):
                    augment_main()
            self.assertFalse(path.with_name('fixture_aug0.obj').exists())
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            rng = Mock()
            rng.normal.return_value = np.full((4, 3), np.inf)
            with self.assertRaisesRegex(ValueError, 'non-finite augmented'):
                augment_obj_file(path, 1, True, 0.1, False, 1, 0.1, 1, 1, rng)
            self.assertFalse(path.with_name('fixture_aug0.obj').exists())

    def test_nonfinite_generated_features_fail_before_serialization(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            sample = build_meshcnn_sample(path, resolve_feature_selection('paper14'))
            features = sample.edge_features.numpy().copy()
            features[1, 0] = np.nan
            with patch('preprocessing.labeled_mesh.compute_edge_features_for_selection',
                       return_value=(features, sample.unique_edges.numpy(), None)):
                with self.assertRaisesRegex(ValueError, 'non-finite pos_x_i at edge 1'):
                    process_mesh(path, feature_group='paper14')

    def test_nonfinite_saved_inputs_are_rejected_by_both_loaders(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            graph = build_dual_data(process_mesh(path, feature_group='paper14'))
            sample = build_meshcnn_sample(path, resolve_feature_selection('paper14'))
            dataset_path = path.with_suffix('.pt')
            for item, loader, fields in (
                (graph, load_dataset, ('x', 'y')),
                (sample, load_meshcnn_dataset, ('edge_features', 'edge_labels', 'vertices')),
            ):
                for field in fields:
                    with self.subTest(field=field):
                        original = getattr(item, field)
                        setattr(item, field, torch.full_like(original.float(), float('inf')))
                        torch.save([item], dataset_path)
                        with self.assertRaisesRegex(ValueError, f'fixture.obj.*non-finite.*{field}'):
                            loader(dataset_path)
                        setattr(item, field, original)

    def test_builder_advises_training_subset_weight(self):
        with _mesh_dir(NON_SEAM_SHARED_EDGE) as source, redirect_stdout(StringIO()) as output:
            build_dataset_main([str(source), '--feature-group', 'paper14'])
        self.assertIn('training subset', output.getvalue())
        self.assertNotIn('--pos-weight', output.getvalue())

    def test_dataset_representations_share_edge_order_features_and_labels(self):
        selection = resolve_feature_selection('custom', enable_dihedral=True, enable_density=True)
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            for endpoint_order in ('fixed', 'random'):
                with self.subTest(endpoint_order=endpoint_order):
                    graph = build_dual_data(process_mesh(
                        path,
                        feature_group='custom',
                        enable_dihedral=True,
                        enable_density=True,
                        endpoint_order=endpoint_order,
                        endpoint_seed=9,
                    ))
                    mesh = build_meshcnn_sample(path, selection, endpoint_order, endpoint_seed=9)
                    torch.testing.assert_close(graph.unique_edges, mesh.unique_edges, rtol=0, atol=0)
                    torch.testing.assert_close(graph.x, mesh.edge_features, rtol=0, atol=0)
                    torch.testing.assert_close(graph.y, mesh.edge_labels, rtol=0, atol=0)
                    self.assertEqual(graph.feature_names, mesh.feature_names)
                    self.assertEqual(graph.boundary_edge_count, mesh.boundary_edge_count)

    def test_both_builders_reject_missing_uv_indices(self):
        with _obj_file(NON_SEAM_SHARED_EDGE.replace('4/4', '4')) as path:
            with self.assertRaisesRegex(ValueError, 'requires vt indices for every face corner'):
                process_mesh(path)
            with self.assertRaisesRegex(ValueError, 'requires vt indices for every face corner'):
                build_meshcnn_sample(path, resolve_feature_selection('paper14'))

    def test_meshcnn_builder_rejects_negative_mesh_limit(self):
        # A negative list slice previously let this build a partial dataset.
        with _mesh_dir_with_files({'one.obj': NON_SEAM_SHARED_EDGE, 'two.obj': NON_SEAM_SHARED_EDGE}) as path:
            output = path.parent / 'dataset.pt'
            with self.assertRaises(SystemExit) as error:
                build_meshcnn_dataset([str(path), '--max-meshes', '-1', '--output', str(output)])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output.exists())

    def test_feature_diagnostic_uses_the_requested_features_without_uvs(self):
        with _obj_file(NON_SEAM_SHARED_EDGE.replace('4/4', '4')) as path, redirect_stdout(StringIO()) as result:
            inspect_features([str(path), '--feature-group', 'custom', '--enable-dihedral', '--endpoint-order', 'fixed'])
        self.assertIn('edges: 5, features: 15', result.getvalue())
        self.assertIn('signed_dihedral', result.getvalue())

    def test_exact_obj_labels_follow_unique_edge_order(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            topology, seam_truth = _topology_and_truth(path)

            data = process_mesh(
                path,
                feature_group='paper14',
                endpoint_order='fixed',
            )

            expected_edges = [list(edge) for edge in topology.canonical_edges]
            expected_labels = [1.0 if seam_truth.seam_map[edge] else 0.0 for edge in topology.canonical_edges]
            edge_count = len(expected_edges)

            self.assertEqual(data.unique_edges.tolist(), expected_edges)
            self.assertEqual(data.y[:edge_count].tolist(), expected_labels)
            self.assertEqual(data.y[edge_count:].tolist(), expected_labels)

    def test_exact_obj_boundary_edges_match_seam_truth(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            topology, seam_truth = _topology_and_truth(path)

            data = process_mesh(
                path,
                feature_group='paper14',
                endpoint_order='fixed',
            )

            labels_by_edge = {
                tuple(edge): bool(label)
                for edge, label in zip(data.unique_edges.tolist(), data.y[:len(data.unique_edges)].tolist())
            }
            boundary_edges = {edge for edge, is_boundary in seam_truth.boundary_map.items() if is_boundary}

            self.assertEqual(data.boundary_edge_count, seam_truth.audit.boundary_edges)
            self.assertEqual(boundary_edges, {(0, 1), (0, 3), (1, 2), (2, 3)})
            self.assertFalse(seam_truth.boundary_map[(0, 2)])
            self.assertFalse(labels_by_edge[(0, 2)])
            self.assertTrue(all(labels_by_edge[edge] for edge in boundary_edges))

    def test_exact_obj_data_contains_audit_metadata(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            data = process_mesh(
                path,
                feature_group='paper14',
                endpoint_order='fixed',
            )
            edge_count = len(data.unique_edges)

            self.assertEqual(data.file_path, str(path))
            self.assertEqual(data.label_source, 'exact_obj')
            self.assertEqual(data.feature_group, 'paper14')
            self.assertEqual(data.endpoint_order, 'fixed')
            self.assertEqual(data.weld_mode, 'exact')
            self.assertEqual(data.unique_edges.shape, (edge_count, 2))
            self.assertEqual(data.seam_edge_count, int(data.y[:edge_count].sum().item()))
            self.assertEqual(data.boundary_edge_count, 4)

    def test_exact_obj_is_default_label_source(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            data = process_mesh(
                path,
                feature_group='paper14',
                endpoint_order='fixed',
            )

            self.assertEqual(data.label_source, 'exact_obj')

    def test_feature_mesh_from_canonical_topology_preserves_edge_order(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            topology, _ = _topology_and_truth(path)
            feature_mesh = build_feature_mesh_from_topology(topology)

            _, unique_edges, _ = compute_edge_features(
                feature_mesh,
                feature_group='paper14',
                endpoint_order='fixed',
            )

            expected_edges = np.asarray(topology.canonical_edges, dtype=np.int64)
            self.assertTrue(np.array_equal(unique_edges, expected_edges))

    def test_saving_exact_obj_dataset_writes_manifest(self):
        with _mesh_dir(NON_SEAM_SHARED_EDGE) as mesh_dir:
            output_path = mesh_dir.parent / 'dataset_v2_exact_labels.pt'

            build_dataset_main([
                str(mesh_dir),
                '--max-meshes', '1',
                '--feature-group', 'paper14',
                '--endpoint-order', 'fixed',
                '--save',
                '--output', str(output_path),
            ])

            manifest_path = manifest_path_for_dataset(output_path)
            self.assertTrue(output_path.exists())
            self.assertTrue(manifest_path.exists())

            dataset = torch.load(output_path, weights_only=False)
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0].label_source, 'exact_obj')
            self.assertEqual(dataset[0].graph_format, 'dual_edge_graph')
            self.assertEqual(dataset[0].x.shape[1], len(dataset[0].feature_names))

    def test_builder_processes_all_meshes_by_default(self):
        with _mesh_dir_with_files({
            'a.obj': NON_SEAM_SHARED_EDGE,
            'b.obj': NON_SEAM_SHARED_EDGE,
        }) as mesh_dir:
            output_path = mesh_dir.parent / 'dataset_v2_exact_labels.pt'

            build_dataset_main([
                str(mesh_dir),
                '--feature-group', 'paper14',
                '--endpoint-order', 'fixed',
                '--save',
                '--output', str(output_path),
            ])

            dataset = torch.load(output_path, weights_only=False)
            manifest = json.loads(manifest_path_for_dataset(output_path).read_text(encoding='utf-8'))

            self.assertEqual(len(dataset), 2)
            self.assertEqual(manifest['mesh_count'], 2)

    def test_exact_obj_manifest_has_required_fields(self):
        required_top_level = {
            'dataset_path',
            'label_source',
            'feature_group',
            'endpoint_order',
            'weld_mode',
            'mesh_count',
            'total_nodes',
            'total_unique_edges',
            'total_directed_edges',
            'total_seam_edges',
            'total_boundary_edges',
            'aggregate_seam_ratio',
            'aggregate_pos_weight',
            'meshes',
        }
        required_mesh_fields = {
            'file_path',
            'nodes',
            'unique_edges',
            'seam_edges',
            'boundary_edges',
            'feature_dim',
        }

        with _mesh_dir(NON_SEAM_SHARED_EDGE) as mesh_dir:
            output_path = mesh_dir.parent / 'dataset_v2_exact_labels.pt'
            build_dataset_main([
                str(mesh_dir),
                '--max-meshes', '1',
                '--feature-group', 'paper14',
                '--endpoint-order', 'fixed',
                '--save',
                '--output', str(output_path),
            ])

            manifest = json.loads(manifest_path_for_dataset(output_path).read_text(encoding='utf-8'))

            self.assertTrue(required_top_level.issubset(manifest.keys()))
            self.assertTrue(required_mesh_fields.issubset(manifest['meshes'][0].keys()))
            self.assertEqual(manifest['label_source'], 'exact_obj')
            self.assertEqual(manifest['feature_group'], 'paper14')
            self.assertEqual(manifest['endpoint_order'], 'fixed')
            self.assertEqual(manifest['weld_mode'], 'exact')
            self.assertEqual(manifest['graph_format'], 'dual_edge_graph')
            self.assertEqual(manifest['mesh_count'], 1)
            self.assertEqual(manifest['total_unique_edges'], 5)
            self.assertEqual(manifest['total_directed_edges'], 16)
            self.assertEqual(manifest['total_seam_edges'], 4)
            self.assertEqual(manifest['total_boundary_edges'], 4)
            self.assertAlmostEqual(manifest['aggregate_seam_ratio'], 4 / 5)
            self.assertAlmostEqual(manifest['aggregate_pos_weight'], 1 / 4)

    def test_custom_without_optional_flags_raises(self):
        with _mesh_dir(NON_SEAM_SHARED_EDGE) as mesh_dir:
            output_path = mesh_dir.parent / 'custom_base.pt'
            with self.assertRaises(SystemExit) as caught:
                build_dataset_main([
                    str(mesh_dir),
                    '--max-meshes', '1',
                    '--feature-group', 'custom',
                    '--endpoint-order', 'fixed',
                    '--save',
                    '--output', str(output_path),
                ])
            self.assertEqual(caught.exception.code, 2)

    def test_saved_gnn_feature_metadata_validation_rejects_x_mismatch(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            data = build_dual_data(process_mesh(
                path,
                feature_group='paper14',
                endpoint_order='fixed',
            ))
        data.feature_names = [*data.feature_names, 'extra_uncomputed_feature']

        with self.assertRaisesRegex(ValueError, 'does not match x feature dim'):
            validate_saved_gnn_feature_metadata([data])

    def test_dual_graph_preserves_exact_obj_metadata(self):
        with _obj_file(NON_SEAM_SHARED_EDGE) as path:
            data = process_mesh(
                path,
                feature_group='paper14',
                endpoint_order='fixed',
            )

            dual = build_dual_data(data)

            self.assertEqual(dual.file_path, str(path))
            self.assertEqual(dual.label_source, 'exact_obj')
            self.assertEqual(dual.feature_group, 'paper14')
            self.assertEqual(dual.endpoint_order, 'fixed')
            self.assertEqual(dual.weld_mode, 'exact')
            self.assertEqual(dual.seam_edge_count, data.seam_edge_count)
            self.assertEqual(dual.boundary_edge_count, data.boundary_edge_count)

if __name__ == '__main__':
    unittest.main()
