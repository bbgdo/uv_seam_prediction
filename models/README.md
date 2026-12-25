# Training and experiments

Run these commands from the repository root. Start with the [prepared dataset](../preprocessing/README.md#build-a-dataset) for your architecture and its companion manifest. Use dataset files and checkpoints from trusted sources.

## Train one model

This example trains GraphSAGE-LSTM on the `control14` feature subset of a full-feature GNN dataset. It saves the family split alongside the new experiment outputs.

```sh
python tools/run_training.py --model graphsage --dataset runs/data/gnn_custom.pt --feature-group paper14 --epochs 200 --patience 20 --seed 33 --split-json-out runs/splits/seed_33.json --run-dir runs/training/graphsage/control14/seed_33
```

- For GATv2, use `--model gatv2` with the GNN dataset.
- For SparseMeshCNN, use `--model sparsemeshcnn --dataset runs/data/meshcnn_custom.pt`.
- For `custom5`, use `--feature-group custom` and the five flags in the [dataset guide](../preprocessing/README.md#build-a-dataset). Use a separate run directory for each feature case.
- For the GraphSAGE mean variant used in the component analysis, add `--graphsage-mean`.

Use separate families for training, validation, and testing. Supply an explicit `--seed` and save the split with `--split-json-out`. To reuse a split, pass its path with `--split-json-in` and keep its seed and resolution selector.

By default, the trainers compute the positive class weight from training labels only. Dataset-wide class counts in the manifest are descriptive. SparseMeshCNN divides each loss by the configured accumulation step count, including in a shorter final group, and takes an optimizer step at the end of that group.

## Compare features

The component suite runs `control14`, the five individual feature additions, and the ten pairs. It slices the requested columns from a full-feature dataset generated with fixed endpoint order. This example creates family splits for a new GraphSAGE mean experiment.

```sh
python tools/run_feature_ablations.py --model graphsage --gnn-dataset runs/data/gnn_custom.pt --epochs 60 --patience 15 --seeds 11 22 33 --graphsage-mean --splits-dir runs/component/splits --generate-splits --output-root runs/component
```

For GATv2, change the model and omit `--graphsage-mean`. For SparseMeshCNN, also replace `--gnn-dataset` with `--meshcnn-dataset runs/data/meshcnn_custom.pt`. When comparing architectures, share the same split directory and use datasets with matching family basenames. Add `--only-generate-splits` to the example above to prepare and validate splits without launching training. Use `--experiments` to select specific cases listed in `--help`. Results go under `runs/component/<model>/experiments/<case>/seed_<seed>/`.

To reuse a baseline with `--control14-run-dir`, provide the seed directory for a single run or the parent containing the seed directories. The runner checks available configuration and summary fields against the requested architecture, GraphSAGE aggregation, baseline features, seed, resolution, and family assignments. Check any warnings about incomplete historical metadata before interpreting paired differences.

## Reevaluate saved checkpoints

Provide the run directories containing `best_model.pth`, `config.json`, and `summary.json`, the matching dataset, and frozen split files named `seed_<seed>.json`. Pass `--model` to select a model family. Automatic selection requires all matching runs to belong to one architecture. Use `--gnn-dataset` to point to a moved or copied GNN dataset, or `--meshcnn-dataset` for SparseMeshCNN.

```sh
python tools/evaluate_saved_models.py --model graphsage --runs-root runs/training/graphsage --splits-dir runs/splits --gnn-dataset runs/data/gnn_custom.pt --seeds 33 --device cpu --threshold-decimals 3 --dry-run
```

`--dry-run` lists matching runs and checks the requested split against saved metadata. Family membership is independent of group order and dataset location. Missing historical fields produce a warning. A match does not establish that the feature tensors are identical.

Omit `--dry-run` to evaluate the checkpoints and write `reeval_exact_threshold.json` beside each run. Its `split.training_metadata_verified` field indicates whether the saved metadata supported all split checks. Use a copy of archived runs to keep the original outputs intact.

The archived procedure pools raw edge predictions across each split before computing metrics. It selects a threshold on validation scores using the 1,000 cutoffs from `0.000` through `0.999` and applies the chosen threshold to the test split. Ties in validation F1 favor lower false-positive rate, then higher precision, then a higher cutoff. The training-time sweep uses a smaller grid. Use `--threshold-decimals -1` for a separate analysis using score breakpoints.

Scores very close to a decimal cutoff can fall on different sides of it in the NumPy float64 grid search and the PyTorch comparison at the tensor's precision. Preserve the threshold procedure and score precision when comparing runs.

## Reports and plots

Training writes the saved weights, model configuration, per-epoch metrics, summary, and validation and test threshold sweeps. The optional reporting dependencies enable GNN training curves and SparseMeshCNN TensorBoard logging.

```sh
python -m pip install -r requirements-reporting.txt
```

Ablation reports include per-seed and aggregate JSON and CSV data, with paired differences against `control14` for comparable splits. Use the output directory for one model suite as `--runs-root` for reporting. Use `--materialize-reports` with reevaluation to refresh suite reports, or `--materialize-only` to build reports from existing reevaluation files. Add `--update-run-summaries` when you intend to update the individual run summaries.

## Research protocol

| Phase | Epoch limit | Early stopping patience | Seeds | GraphSAGE aggregation | Feature cases |
| --- | ---: | ---: | --- | --- | --- |
| Component analysis | 60 | 15 | 11, 22, 33 | Mean | `control14`, five individual additions, and ten pairs |
| Final comparison | 200 | 20 | 33 | LSTM | `control14` and `custom5` |

The experiments used fixed endpoint order and family-based splits. The final SparseMeshCNN `control14` run resumed at epoch 121 without optimizer or scheduler state. Its `custom5` run stopped at epoch 179.

The [GNN](../datasets/600_dual_gnn_manifest.json) and [SparseMeshCNN](../datasets/600_meshcnn_manifest.json) manifests each list 626 meshes from the same 116 families. Each frozen split assigns 89 families to training, 16 to validation, and 11 to testing.

For the component analysis, the frozen splits are [seed 11](../datasets/splits/seed_11.json), [seed 22](../datasets/splits/seed_22.json), and [seed 33](../datasets/splits/seed_33.json). The final comparison used only seed 33. With matching data, pass `--splits-dir datasets/splits` to the ablation runner and omit `--generate-splits`. For a single final run, use `--seed 33 --split-json-in datasets/splits/seed_33.json`.

The commands above illustrate new runs. Matching family assignments alone cannot verify historical results. Reproducing the reported metrics also requires the original feature tensors, run configurations, checkpoints, and environment.
