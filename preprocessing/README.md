# Data preparation

The dataset builders read triangulated OBJ files and their face-corner UV indices. Run these commands from the repository root after [installing the runtime dependencies](../README.md#install).

## Prepare OBJ inputs

1. Export one mesh per OBJ. Triangulate the faces, use consistent face winding, and preserve vertex and UV indices at every face corner.
2. Use distinct file names. The training split derives families from the file stem after removing recognized resolution and augmentation suffixes. For example, `body_h.obj` and `body_l_aug1.obj` share the family `body`, so they stay in the same split.
3. Check builder output for skipped meshes before using the dataset. Nonmanifold edges and invalid or incomplete face-corner UV indices can prevent labeling.

The `exact_obj` label source marks boundary edges as seams. It compares the UV index pair on each side of an interior edge after aligning both faces to the same edge direction. A different index pair marks a seam, even if the UV coordinates match.

Keep face order stable when comparing features. The signed dihedral calculation uses adjacent face normals in encounter order. Swapping the two faces can reverse the sign even when the mesh geometry is unchanged.

Inspect label counts and individual edge records on the synthetic mesh.

```sh
python preprocessing/seam_labels.py examples/two_triangles.obj --json-out runs/demo/seam_truth.json
```

## Build a dataset

| Builder | Output | Use with |
| --- | --- | --- |
| [`build_gnn_dataset.py`](build_gnn_dataset.py) | PyTorch Geometric dual graphs | GraphSAGE and GATv2 |
| [`build_meshcnn_dataset.py`](build_meshcnn_dataset.py) | Edge features, labels, and mesh connectivity | SparseMeshCNN |

Pass the input OBJ directory and an output path. The builders find OBJ files in the directory and its subdirectories. The GNN builder writes a dataset only when `--save` is supplied. Keep each `*_manifest.json` next to its dataset. The manifest records the label source, feature order, enabled features, and endpoint order.

| Experiment bundle | Builder options | Channels per edge |
| --- | --- | ---: |
| `control14` | `--feature-group paper14` | 14 |
| `custom5` | `--feature-group custom` with all five feature flags | 21 |

The baseline uses endpoint positions, normals, and Gaussian curvature. The extensions add ambient occlusion, signed dihedral angle, symmetry distance, relative density, and ray-based thickness. Build the full feature dataset once and select the needed columns when running the baseline or component experiments. Use `--endpoint-order fixed` for the archived experiment convention.

```sh
python preprocessing/build_gnn_dataset.py data/objs --feature-group custom --enable-ao --enable-dihedral --enable-symmetry --enable-density --enable-thickness-sdf --endpoint-order fixed --save --output runs/data/gnn_custom.pt
python preprocessing/build_meshcnn_dataset.py data/objs --feature-group custom --enable-ao --enable-dihedral --enable-symmetry --enable-density --enable-thickness-sdf --endpoint-order fixed --output runs/data/meshcnn_custom.pt
```

When endpoint order is left at `auto`, the builders use random endpoint order for `paper14` and fixed order for `custom`. Keep the endpoint convention consistent when comparing datasets or reproducing runs.

Ambient occlusion and thickness use mesh ray casting. The runtime dependencies include Embree and the Rtree-based triangle fallback used by Trimesh. The backends can produce different thickness values. Use and record the same backend when generating features and running checkpoint inference.

Inspect feature counts, ranges, and nonfinite values on one OBJ using the same feature options as the builders.

```sh
python preprocessing/compute_features.py examples/two_triangles.obj --feature-group paper14 --endpoint-order fixed
```

## Optional augmentation

For a new experiment, [`augment_meshes.py`](augment_meshes.py) applies local-scale vertex noise, smooth regional shifts, or both while preserving the OBJ face and UV indices. This example creates one noisy copy per source mesh in the input directory.

```sh
python preprocessing/augment_meshes.py data/objs --copies 1 --seed 42 --enable-noise --noise 0.01
```

Use a working copy of your inputs. The script writes `_aug0`, `_aug1`, and subsequent copies beside the source and replaces existing copies at the same names. The dataset split keeps these copies with their source family.

## Optional Blender conversion

Both converters check output names before processing the batch. Choose a fresh directory if a target already exists. Give sources distinct names if they map to the same target. For example, `body` and `body_1` remain distinct model identifiers.

For files you are authorized to use, the [batch converter](convert_to_obj.py) exports OBJ with UVs using Blender. It handles Blender, FBX, and glTF files, as well as Collada when the installed Blender has a Collada importer. Use `--triangulate` for dataset preparation. Existing OBJ files are copied unchanged into `already_obj/`, so triangulate those files separately if needed.

```sh
blender --background --factory-startup --python-exit-code 1 --python preprocessing/convert_to_obj.py -- data/source --out data/objs --triangulate
```

For Autodesk Character Generator FBX files, use the [body mesh converter](autodesk_char_gen/fbx_to_obj.py). It selects a mesh named like `H_DDS_MidRes`, `H_DDS_HighRes`, or `H_DDS_LowRes`, clears parenting while preserving transforms, and exports a triangulated OBJ with UVs.

```sh
blender --background --factory-startup --python-exit-code 1 --python preprocessing/autodesk_char_gen/fbx_to_obj.py -- data/fbx --out data/objs
```

See [training and experiments](../models/README.md) for family splits and feature selection.
