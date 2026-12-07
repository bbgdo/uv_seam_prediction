# Preprocessing

The builders consume triangulated OBJ meshes with UV indices at each face corner. The `exact_obj` labels follow source UV indices. Boundary edges are seams. Meshes that share a character family stay together when training and evaluation split the dataset.

## GNN and SparseMeshCNN datasets

`build_gnn_dataset.py` saves PyTorch Geometric dual graphs for GraphSAGE and GATv2. `build_meshcnn_dataset.py` saves edge features, labels, and mesh connectivity for SparseMeshCNN. Both write a manifest alongside the dataset. Manifests record the feature names, feature group, flags, and endpoint order.

Use `--feature-group paper14 --endpoint-order fixed` for the 14-feature baseline. With `--endpoint-order auto`, the builders use random endpoint order for `paper14` and fixed order for `custom`. Pass `fixed` explicitly to match the archived experiment data. For a full 21-feature dataset from which training can select smaller combinations, enable all five optional feature groups.

```sh
python preprocessing/build_gnn_dataset.py data/objs --feature-group custom --enable-ao --enable-dihedral --enable-symmetry --enable-density --enable-thickness-sdf --endpoint-order fixed --save --output datasets/gnn_custom.pt
python preprocessing/build_meshcnn_dataset.py data/objs --feature-group custom --enable-ao --enable-dihedral --enable-symmetry --enable-density --enable-thickness-sdf --endpoint-order fixed --output datasets/meshcnn_custom.pt
```

Ambient occlusion and thickness use mesh ray casting. The standard environment pins `embreex` for Trimesh's preferred Embree backend and includes `rtree` for the triangle fallback. The backends can produce different thickness values. Use the same backend for dataset generation and inference, and record it with experiment artifacts.

## Autodesk Character Generator FBX

Run the conversion script with Blender. It selects meshes matching `H_DDS_(MidRes|HighRes|LowRes)`, clears parenting while keeping transforms, and exports OBJ meshes with UVs preserved.

```sh
blender --background --python preprocessing/autodesk_char_gen/fbx_to_obj.py -- data/fbx --out data/objs
```

Without `--out`, OBJ files are written beside the FBX files. The repository documents ingestion for meshes you are authorized to use. Redistribution rights for source or derived research meshes require separate author confirmation.
