"""Export Autodesk Character Generator body meshes as triangulated OBJ files."""

import argparse
import re
import sys
from pathlib import Path

import bpy

if __package__:
    from ..blender_obj import check_obj_targets, export_selected_obj, reset_scene
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from blender_obj import check_obj_targets, export_selected_obj, reset_scene


MESH_NAME_PATTERN = re.compile(r'H_DDS_(MidRes|HighRes|LowRes)')


def process_fbx(fbx_path: Path, output_dir: Path) -> bool:
    reset_scene()
    if 'FINISHED' not in bpy.ops.import_scene.fbx(filepath=str(fbx_path)):
        raise RuntimeError(f'Blender cancelled the import: {fbx_path}')

    body = next(
        (obj for obj in bpy.data.objects if obj.type == 'MESH' and MESH_NAME_PATTERN.search(obj.name)),
        None,
    )
    if body is None:
        print(f'{fbx_path.name}: no mesh matching {MESH_NAME_PATTERN.pattern}')
        return False

    bpy.ops.object.select_all(action='DESELECT')
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    output_path = output_dir / f'{fbx_path.stem}.obj'
    export_selected_obj(output_path, triangulate=True)
    print(f'{fbx_path.name} -> {output_path.name}')
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fbx_dir', type=Path)
    parser.add_argument('--out', type=Path, help='output directory (default: alongside the input files)')
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    args = parser.parse_args(argv)
    fbx_dir = args.fbx_dir.resolve()
    if not fbx_dir.is_dir():
        parser.error(f'directory not found: {fbx_dir}')
    fbx_files = sorted(p for p in fbx_dir.iterdir() if p.is_file() and p.suffix.lower() == '.fbx')
    if not fbx_files:
        parser.error(f'no FBX files found in {fbx_dir}')
    output_dir = (args.out or fbx_dir).resolve()
    check_obj_targets([output_dir / f'{path.stem}.obj' for path in fbx_files])
    output_dir.mkdir(parents=True, exist_ok=True)

    exported = sum(process_fbx(path, output_dir) for path in fbx_files)
    print(f'Exported {exported}, skipped {len(fbx_files) - exported} -> {output_dir}')


if __name__ == '__main__':
    main()
