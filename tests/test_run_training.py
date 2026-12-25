import unittest
from argparse import Namespace
from unittest.mock import patch

from models.common.gnn_train_runtime import build_runtime_config
from models.meshcnn_full.train import parse_pool_ratios
from tools import run_training


class RunTrainingTests(unittest.TestCase):
    def test_nonfinite_training_parameters_are_rejected(self):
        for option in ('lr', 'dropout', 'pos-weight', 'weight-decay', 'focal-gamma', 'val-ratio', 'test-ratio'):
            with self.subTest(option=option), self.assertRaises(SystemExit):
                run_training.parse_args([f'--{option}=nan'])
        with self.assertRaisesRegex(ValueError, 'finite'):
            parse_pool_ratios('0.8,inf')

    def test_parse_graphsage_defaults(self):
        args = run_training.parse_args(['--model', 'graphsage', '--epochs', '1'])

        self.assertEqual(args.model, 'graphsage')
        self.assertEqual(args.dataset, 'dataset_dual.pt')
        self.assertEqual(args.feature_group, None)
        self.assertFalse(args.graphsage_mean)
        self.assertEqual(build_runtime_config(args).aggr, 'lstm')
        self.assertTrue(args.run_dir.startswith('runs/dual_graphsage_'))

    def test_graphsage_mean_switches_aggregation(self):
        args = run_training.parse_args(['--model', 'graphsage', '--epochs', '1', '--graphsage-mean'])

        self.assertTrue(args.graphsage_mean)
        self.assertEqual(build_runtime_config(args).aggr, 'mean')

    def test_cli_rejects_removed_or_inapplicable_options(self):
        for argv in (
            ['--model', 'gatv2', '--graphsage-mean'],
            ['--model', 'sparsemeshcnn', '--graphsage-mean'],
            ['--mean_debug'],
            ['--in-dim', '14'],
        ):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                run_training.parse_args(argv)

    def test_parse_gatv2_defaults(self):
        args = run_training.parse_args(['--model', 'gatv2', '--epochs', '1'])

        self.assertEqual(args.model, 'gatv2')
        self.assertEqual(args.dataset, 'dataset_dual.pt')
        self.assertEqual(args.heads, 4)
        self.assertTrue(args.run_dir.startswith('runs/gatv2_'))

    def test_parse_sparsemeshcnn_defaults(self):
        args = run_training.parse_args(['--model', 'sparsemeshcnn', '--epochs', '1'])

        self.assertEqual(args.model, 'sparsemeshcnn')
        self.assertEqual(args.dataset, 'dataset_sparsemeshcnn_paper14.pt')
        self.assertEqual(args.feature_group, 'paper14')
        self.assertEqual(args.lr, 3e-4)
        self.assertEqual(args.pool_ratios, '0.85,0.75')
        self.assertEqual(args.min_edges, 32)
        self.assertTrue(args.run_dir.startswith('runs/sparsemeshcnn_'))

    def test_dispatches_graph_model_to_gnn_trainer(self):
        args = run_training.parse_args(['--model', 'graphsage', '--epochs', '1'])

        with patch.object(run_training, 'train_gnn') as train_gnn:
            run_training.train_model(args)

        train_gnn.assert_called_once_with(args)

    def test_dispatches_sparsemeshcnn_to_sparse_trainer(self):
        args = run_training.parse_args(['--model', 'sparsemeshcnn', '--epochs', '1'])

        with patch.object(run_training, 'train_sparsemeshcnn') as train_sparsemeshcnn:
            run_training.train_model(args)

        train_sparsemeshcnn.assert_called_once_with(args)

    def test_architecture_script_accepts_namespace(self):
        from models.dual_graphsage import train as graphsage_train

        with patch.object(run_training, 'train_gnn') as train_gnn:
            graphsage_train.main(Namespace(dataset='dataset.pt', epochs=1, graphsage_mean=True))

        train_gnn.assert_called_once()
        self.assertEqual(train_gnn.call_args.args[0].model, 'graphsage')
        self.assertEqual(build_runtime_config(train_gnn.call_args.args[0]).aggr, 'mean')

    def test_sparsemeshcnn_script_accepts_namespace(self):
        from models.meshcnn_full import train as sparsemeshcnn_train

        args = Namespace(dataset='dataset.pt', epochs=1)
        with patch.object(run_training, 'train_sparsemeshcnn') as train_sparsemeshcnn:
            sparsemeshcnn_train.main(args)

        train_sparsemeshcnn.assert_called_once()
        self.assertEqual(train_sparsemeshcnn.call_args.args[0].model, 'sparsemeshcnn')


if __name__ == '__main__':
    unittest.main()
