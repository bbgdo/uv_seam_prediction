# Prediction and Blender

Use a compatible checkpoint and the `config.json` from the same run. The checkout includes a small example mesh. Supply your own trusted weights, such as the output from [training a model](../models/README.md#train-one-model).

## Predict from an OBJ

The input must have triangular faces. Vertex positions and topology are enough for prediction, so UV coordinates are optional. The example assumes the weights and their config are in `runs/checkpoints/`. Use `--config-json` if the matching config is stored elsewhere.

```sh
python tools/predict_seams.py --mesh-path examples/two_triangles.obj --model-weights runs/checkpoints/best_model.pth --device cpu --threshold 0.5 --no-postprocess --output-json runs/demo/seams.json
```

The default automatic mode reads the model and feature selection from the run metadata. The loader accepts raw or wrapped tensor state dictionaries using PyTorch's `weights_only` mode. It also reads compatible historical configs, including GraphSAGE mean aggregation and model names stored using earlier spellings. If endpoint-order metadata is absent, it falls back to random order for `paper14` and fixed order for `custom`. Keep the original config with each checkpoint to preserve the architecture, feature ordering, and endpoint convention.

| Mode | How seams are selected |
| --- | --- |
| `--no-postprocess` | Keeps edges whose predicted probability meets `--threshold`. |
| `--postprocess` (default) | Starts with candidates meeting `--postprocess-tau-low`, then thins the seam network, bridges nearby endpoints, and prunes short branches. `--threshold` still controls the raw-score diagnostics. |

Prediction writes JSON containing model settings, topology counts, and the selected `seam_edges`. The `edges` array includes each canonical edge with its probability and vertex IDs in zero-based and OBJ one-based form. Use `--no-write-all-edges` to omit that array. When postprocessing runs, `diagnostics.postprocess` records the stages that produced the final seam set.

## Install the Blender add-on

This guide targets Blender 4.5 LTS. **ML Seams** declares Blender 4.0 as its minimum. The external Python process uses the [runtime environment](../README.md#install). Blender supplies its own Python API. The headless integration was exercised on Blender 4.5.8 LTS. Interactive installation and use remain unverified.

The add-on writes object-local vertex coordinates without applying object transforms. The [batch converters](../preprocessing/README.md#optional-blender-conversion) use Blender's OBJ exporter with −Z forward and Y up. Match the training export convention when comparing coordinate-dependent features or scores.

Package the [add-on source](../blender_addon/uv_seam_predictor/) from the repository root. The ZIP has `uv_seam_predictor/` at its root.

```sh
python -m zipfile -c uv_seam_predictor.zip blender_addon/uv_seam_predictor
```

1. In Blender, open **Edit > Preferences > Add-ons**. Choose **Install from Disk** from the menu, select the ZIP, and enable **ML Seams**. [Blender installation manual](https://docs.blender.org/manual/en/4.5/editors/preferences/addons.html)
2. Open the add-on preferences. Set **Python Executable** to the interpreter in your project environment, such as `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on POSIX. Set **Prediction Script** to `tools/predict_seams.py` in this checkout.
3. Select a mesh and disable its viewport modifiers. Open **3D View > Sidebar > Auto Seams**, choose **Model Weights Path**, and keep the matching `config.json` in the same directory.
4. Run **Predict Seams**. The add-on triangulates a temporary copy, then maps the predicted seams to the editable mesh's original edges. It skips triangulation-only diagonals. Leave the mesh topology unchanged while inference runs.

**Apply Post-processing** is enabled initially. Turn it off to use **Inference Seam Threshold** directly. With it enabled, **Skeleton Candidate Threshold** controls the initial seam candidates and **Fill Blender Mesh Small Gaps** can repair short gaps on the editable mesh after mapping. **Clear Existing Seams** is enabled initially. Turn it off to retain existing seam flags when applying predictions.

## Correct seams in Blender

| Control | Action |
| --- | --- |
| **Fill Gaps on Current Seams** | Connects nearby seam endpoints along existing mesh edges, within the specified hop limit. |
| **Clean Small Dangling Seams** | Removes short dangling branches. **Protect Boundary Ends** can preserve branches at mesh boundaries. |
| **Mirror Seams −→+ / +→−** | Copies seam flags across the selected object-local axis using the matching tolerance. |
| **Clear Seams** | Clears seam flags on the active mesh. |

For diagnosis, enable **Keep Temporary Files** in the add-on preferences to retain the temporary OBJ, prediction JSON, and Python process logs.
