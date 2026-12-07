# Models and experiments

Use `tools/run_training.py`, `tools/run_feature_ablations.py`, and `tools/evaluate_saved_models.py` with `--model graphsage`, `--model gatv2`, or `--model sparsemeshcnn`. GraphSAGE uses LSTM aggregation by default. The SparseMeshCNN implementation and serialized sample class live in `models/meshcnn_full/`.

## CSIT experiment settings

| Phase | Epoch limit | Early stopping patience | Seeds | GraphSAGE aggregation | Feature cases |
| --- | ---: | ---: | --- | --- | --- |
| Component analysis | 60 | 15 | 11, 22, 33 | Mean | `control14`, five individual additions, and ten pairs |
| Final comparison | 200 | 20 | 33 | LSTM | `control14` and `custom5` |

The archived experiments used fixed endpoint order and family-based splits. `control14` is the `paper14` feature group. `custom5` adds ambient occlusion, signed dihedral, symmetry, relative density, and ray-based thickness, giving 21 scalars per edge. The final SparseMeshCNN `control14` run resumed at epoch 121 without optimizer or scheduler state. Its `custom5` run stopped at epoch 179.

The commands below show how to pass these phase settings. An exact replay requires each run's original configuration, feature tensors, and frozen splits. The repository includes seed 33 split metadata. Supply the matching archived `seed_11.json`, `seed_22.json`, and `seed_33.json` files when replaying the component suite.

## Component analysis

Use a model-specific full-feature dataset. The runner selects the features for each case and appends the architecture to the output root. For GraphSAGE, `--graphsage-mean` selects mean aggregation in both training and ablations. Existing commands can also use `--mean_debug`.

```sh
python tools/run_feature_ablations.py --model graphsage --gnn-dataset datasets/gnn_custom.pt --epochs 60 --patience 15 --seeds 11 22 33 --graphsage-mean --splits-dir frozen_splits --output-root runs/component
```

For GATv2, use `--model gatv2` and omit `--graphsage-mean`. For SparseMeshCNN use `--model sparsemeshcnn` and `--meshcnn-dataset datasets/meshcnn_custom.pt` in place of the GNN dataset argument. Use `--generate-splits` when creating splits for a new experiment.

## Final comparison

For example, run the GraphSAGE-LSTM `control14` case with the included seed 33 family split and a matching dataset.

```sh
python tools/run_training.py --model graphsage --dataset datasets/gnn_custom.pt --feature-group paper14 --epochs 200 --patience 20 --seed 33 --split-json-in dataset_ablations_600_splits.json --run-dir runs/final/graphsage/control14/seed_33
```

For the full `custom5` case, use `--feature-group custom --enable-ao --enable-dihedral --enable-symmetry --enable-density --enable-thickness-sdf` and a distinct run directory. Select `--model gatv2` for GATv2 or `--model sparsemeshcnn --dataset datasets/meshcnn_custom.pt` for SparseMeshCNN. Use the recorded architecture settings when comparing against an archived run.

## Reevaluation and reports

Reevaluation reads saved checkpoints, run configs and summaries, the matching dataset, and frozen split files named `seed_<seed>.json`. Use `--dry-run` to list matching runs before starting inference. Use `--meshcnn-dataset` for SparseMeshCNN or `--gnn-dataset` for either GNN.

```sh
python tools/evaluate_saved_models.py --model graphsage --runs-root runs/final/graphsage --splits-dir frozen_splits --gnn-dataset datasets/gnn_custom.pt --seeds 33 --device cpu --threshold-decimals 3 --dry-run
```

Run on a copy of the saved outputs with `--dry-run` omitted to write reevaluation JSON. The archived reports use raw edge-level micro metrics. The 1,000-point grid covers `0.000` through `0.999`. Threshold selection maximizes validation F1, then minimizes false-positive rate, then maximizes precision, then chooses the higher threshold. The chosen threshold is applied to the test split. The training threshold sweep uses 13 values, while `--threshold-decimals 3` selects the archival reevaluation grid. `--threshold-decimals -1` selects score breakpoints for a separate analysis.

Training writes configuration, history, summary, checkpoint, and validation/test threshold sweeps. With the reporting dependencies installed, GNN training writes PNG curves and SparseMeshCNN can log to TensorBoard. Ablations write per-seed and aggregate JSON/CSV and paired differences against `control14`. Use `--materialize-reports` during reevaluation or `--materialize-only` on saved reevaluation JSON to refresh suite reports. Add `--update-run-summaries` only when updating the individual `summary.json` files is intended.
