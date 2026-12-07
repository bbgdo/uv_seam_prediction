# UV Seam Prediction

Predict UV seam edges on triangulated OBJ meshes with GraphSAGE-LSTM, GATv2, or SparseMeshCNN. The repository includes two dataset builders, training and feature ablations, checkpoint reevaluation, inference with topology postprocessing, and a Blender add-on.

## Install on CPU

Create a virtual environment with Python 3.11.

```sh
python -m venv .venv
```

On Windows PowerShell activate it with `.venv\Scripts\Activate.ps1`. On POSIX shells use `. .venv/bin/activate`. Then select CPU PyTorch and install the project dependencies.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r requirements.txt
python -m pip check
```

For regression tests, install `requirements-dev.txt` and run `python -m pytest -q -rs`. The suite reports CUDA-specific skips on a CPU host. For optional training plots and SparseMeshCNN TensorBoard logging, install `requirements-reporting.txt`.

For CUDA, install the PyTorch 2.10.0 build that matches your platform before installing the core requirements. To recover the former CUDA 12.6 snapshot from Git history, run `git archive -o cuda126-requirements.zip 641e85f937ee95106e8bae7aa482e22d29ce4333 requirements.txt`.

## Try both dataset builders

Build from the original synthetic mesh in `examples/`. Each command writes a dataset and a JSON manifest for one mesh with five edges, four labeled seams, and 14 features per edge.

```sh
python preprocessing/build_gnn_dataset.py examples --feature-group paper14 --endpoint-order fixed --save --output runs/demo/gnn.pt
python preprocessing/build_meshcnn_dataset.py examples --feature-group paper14 --endpoint-order fixed --output runs/demo/meshcnn.pt
```

Use the GNN format for GraphSAGE and GATv2, and the SparseMeshCNN format for SparseMeshCNN. Training meshes need UV indices on each face corner. See the builder options for preparing your own data. [Preprocessing](preprocessing/README.md)

## Train, compare features, and reevaluate

Use `tools/run_training.py` for a single run and `tools/run_feature_ablations.py` for feature comparisons. The CSIT component analysis and final comparison used different epoch budgets, seed sets, and GraphSAGE aggregations. The model guide records the settings, commands, report outputs, and reevaluation procedure. [Models and experiments](models/README.md)

## Predict seams

Use a compatible `best_model.pth` and its adjacent `config.json`, or pass the config with `--config-json`. Load datasets and checkpoints from trusted sources. This example uses a raw cutoff of `0.5`.

```sh
python tools/predict_seams.py --mesh-path examples/two_triangles.obj --model-weights runs/checkpoints/best_model.pth --feature-bundle auto --device cpu --threshold 0.5 --no-postprocess --output-json runs/demo/seams.json
```

Automatic inference uses the feature metadata and saved endpoint order. Older configs without endpoint order use `random` for `paper14` and `fixed` for `custom`. Prediction accepts historical SparseMeshCNN aliases, GraphSAGE mean aggregation, alternative GNN hidden-width keys, and wrapped state dictionaries. Reevaluation requires the supported saved-run schema and matching data.

Enable `--postprocess` to skeletonize seams, bridge gaps, and prune short branches. `--threshold` still controls raw diagnostics. The topology pipeline starts with its own `--postprocess-tau-low` candidate cutoff and writes stage diagnostics to the prediction JSON.

## Use the Blender add-on

Zip the add-on directory with `uv_seam_predictor/` at the archive root. Install the ZIP from Blender's Add-ons preferences and enable **ML Seams**. The add-on declares Blender 4.0 as its minimum version.

```sh
python -m zipfile -c uv_seam_predictor.zip blender_addon/uv_seam_predictor
```

In the add-on preferences, set **Python Executable** to your external environment's Python and **Prediction Script** to `tools/predict_seams.py` in this checkout. Select a mesh with viewport modifiers disabled. In **3D View > Sidebar > Auto Seams**, choose the weights file, set the threshold, and run **Predict Seams**. Keep the model's `config.json` beside the weights. The panel also provides manual gap filling, dangling seam cleanup, and mirroring.

Blender provides its own `bpy`, `bmesh`, and `mathutils`. The external Python environment runs the ML inference process.

## Research artifacts and licensing

The checkout provides dataset manifests, family split JSON files, and an original synthetic example. A full replay of the reported metrics requires the matching datasets, checkpoints, run configuration, and frozen splits. Code licensing and redistribution terms for Autodesk source assets, derived data, and model weights remain subject to author confirmation.
