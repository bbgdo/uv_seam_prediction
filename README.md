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

## Research artifacts and data availability

The repository includes the implementation, dataset manifests,
original family-based splits, and a synthetic example.

The experimental dataset consists of 626 meshes from 116
character families generated using Autodesk Character Generator
under an educational license.

The original OBJ meshes are available from the corresponding
author upon reasonable request for noncommercial academic
research and verification, subject to the applicable Autodesk
educational-use restrictions.

The preprocessing tools provided in this repository can be
used to construct the training datasets from the source meshes.
Precomputed training tensors and trained model checkpoints
are not included in this release.

The software licenses in this repository do not extend to
the Autodesk-generated character assets.

The feature ablations used seeds [11](datasets/splits/seed_11.json), [22](datasets/splits/seed_22.json), and [33](datasets/splits/seed_33.json). The final comparison used only seed 33.

Reproducing the reported metrics requires the original research assets and run settings. See the [experiment protocol](models/README.md#research-protocol). Questions about the protocol and metadata are welcome through [GitHub Issues](https://github.com/bbgdo/uv_seam_prediction/issues).

## Licensing

These licenses cover software independently authored by Bohdan Tarverdiiev.

- [MIT](LICENSE-MIT) covers the standalone Python code in [models](models/), [tools](tools/), [tests](tests/), and [preprocessing](preprocessing/), except for the Blender scripts below.
- [GPL-3.0-or-later](blender_addon/uv_seam_predictor/COPYING) covers the [Blender add-on](blender_addon/uv_seam_predictor/), [blender_obj.py](preprocessing/blender_obj.py), [convert_to_obj.py](preprocessing/convert_to_obj.py), and [fbx_to_obj.py](preprocessing/autodesk_char_gen/fbx_to_obj.py). The [add-on notice](blender_addon/uv_seam_predictor/NOTICE.md) records the version choice.

The licenses exclude research assets, dataset manifests, family splits, meshes, tensors, and checkpoints. Third-party material and external dependencies retain their own licenses.

The sparse model uses ideas from [MeshCNN](https://github.com/ranahanocka/MeshCNN) and relates to [SparseMeshCNN research](https://septentrio.uit.no/index.php/nldl/article/view/6281). The add-on runs the standalone predictor in a separate Python process.
