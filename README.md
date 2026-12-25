# UV Seam Prediction

This repository implements edge classification for UV seam placement on triangulated meshes. The [quick start](#quick-start) builds synthetic datasets. Training requires labeled meshes, and prediction requires a trained checkpoint and its configuration.

## How it works

For training, the dataset builders extract seam labels from OBJ face-corner UV indices and compute geometric features for each mesh edge. The models learn to score each edge. At inference time, the same geometric features can be computed for a mesh without UVs. Optional topology postprocessing connects nearby seam endpoints and removes short branches from the predicted seam network.

| Architecture | Training representation | Experiment role |
| --- | --- | --- |
| GraphSAGE | PyTorch Geometric dual graph | LSTM aggregation for the final comparison and mean aggregation for the feature component analysis |
| GATv2 | PyTorch Geometric dual graph | Graph attention over adjacent mesh edges |
| SparseMeshCNN | Mesh edge features and connectivity | Mesh convolutions with sparse edge pooling |

In the dual graph, each mesh edge becomes a graph node. All three architectures support the 14-channel `control14` baseline, the 21-channel `custom5` extension, and the component-analysis cases that extend the baseline with one or two features.

## Install

Use Python 3.11 and run commands from the repository root. The CPU workflows were exercised on Windows with Python 3.11.9 and PyTorch 2.10.0+cpu.

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `. .venv/bin/activate` on POSIX. Install the CPU build of PyTorch first, then the pinned runtime dependencies.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r requirements.txt
python -m pip check
```

For a GPU environment, use the PyTorch 2.10.0 build that matches your platform and CUDA support in place of the CPU install. For example, for the CUDA 12.6 build, use `python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.10.0` before installing the same runtime requirements. CUDA execution and hosted CI are unverified for this revision. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v2100)

## Quick start

Build both dataset formats from the [included two-triangle mesh](examples/two_triangles.obj). This example needs only the CPU environment and uses no research data or checkpoint.

```sh
python preprocessing/build_gnn_dataset.py examples --feature-group paper14 --endpoint-order fixed --save --output runs/demo/gnn.pt
python preprocessing/build_meshcnn_dataset.py examples --feature-group paper14 --endpoint-order fixed --output runs/demo/meshcnn.pt
```

Each builder writes a dataset and a sibling `*_manifest.json`. The two outputs describe the same five mesh edges, four of them marked as seams, with 14 feature channels per edge. Use `--overwrite` to rebuild at the same paths. This example checks data preparation only. A single mesh cannot supply independent training, validation, and test families.

## Workflows

| Task | Guide |
| --- | --- |
| Export labeled meshes, build datasets, and inspect seam labels | [Data preparation](preprocessing/README.md) |
| Train models, run feature ablations, reevaluate checkpoints, and generate reports | [Training and experiments](models/README.md) |
| Run checkpoint inference and edit seams in Blender | [Prediction and Blender](docs/prediction.md) |

## Development

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs
```

The tests use synthetic fixtures and run without the research assets. CUDA-specific tests are skipped on CPU. See [training and experiments](models/README.md#reports-and-plots) for optional plotting and TensorBoard dependencies.

| Directory | Contents |
| --- | --- |
| [`preprocessing/`](preprocessing/) | OBJ parsing, labels, geometry features, and dataset builders |
| [`datasets/`](datasets/) | Research manifests and frozen split metadata |
| [`models/`](models/) | Architectures, training code, and seam topology |
| [`tools/`](tools/) | Training, ablation, reevaluation, and prediction commands |
| [`blender_addon/`](blender_addon/) | Blender add-on and interactive seam correction |
| [`examples/`](examples/) and [`tests/`](tests/) | Synthetic input and regression coverage |

## Research artifacts

The repository includes dataset manifests, a frozen family split, and the synthetic example. A replay of the reported experiments requires the matching feature tensors, checkpoint and run configuration where applicable, and original splits. See the [experiment protocol and reproducibility notes](models/README.md#research-protocol). Citation details, code licensing, and redistribution terms for research assets and weights are pending confirmation.
