"""Batch-convert Blender-readable files to OBJ in a separate directory."""

import argparse
import shutil
import sys
from pathlib import Path

import bpy

if __package__:
    from .blender_obj import export_selected_obj, reset_scene
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_obj import export_selected_obj, reset_scene


SUPPORTED_SUFFIXES = {'.blend', '.dae', '.fbx', '.glb', '.gltf', '.obj'}


def import_meshes(path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == '.blend':
        with bpy.data.libraries.load(str(path)) as (source, destination):
            destination.objects = source.objects
        for obj in destination.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
        return

    if suffix == '.dae':
        operator = bpy.ops.wm.collada_import
    elif suffix == '.fbx':
        operator = bpy.ops.import_scene.fbx
    else:
        operator = bpy.ops.import_scene.gltf
    if 'FINISHED' not in operator(filepath=str(path)):
        raise RuntimeError('Blender cancelled the import')


def _unused_obj_path(directory: Path, stem: str) -> Path:
    target = directory / f'{stem}.obj'
    counter = 1
    while target.exists():
        target = directory / f'{stem}_{counter}.obj'
        counter += 1
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('--out', type=Path, help='output directory (default: <input_dir>_OBJ)')
    parser.add_argument('--triangulate', action='store_true', help='triangulate meshes exported by Blender')
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    args = parser.parse_args(argv)
    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        parser.error(f'directory not found: {input_dir}')
    output_dir = (args.out or input_dir.with_name(f'{input_dir.name}_OBJ')).resolve()
    if output_dir == input_dir:
        parser.error('--out must be separate from the input directory')

    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        parser.error(f'no supported files in {input_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)

    converted = copied = failed = 0
    for path in files:
        try:
            if path.suffix.lower() == '.obj':
                existing_objs = output_dir / 'already_obj'
                existing_objs.mkdir(exist_ok=True)
                shutil.copy2(path, existing_objs / path.name)
                copied += 1
                continue

            reset_scene()
            import_meshes(path)
            bpy.ops.object.select_all(action='SELECT')
            for obj in bpy.context.selected_objects:
                if obj.type != 'MESH':
                    obj.select_set(False)
            if not bpy.context.selected_objects:
                raise RuntimeError('no mesh objects found')
            target = _unused_obj_path(output_dir, path.stem)
            export_selected_obj(target, triangulate=args.triangulate)
            print(f'{path.name} -> {target.name}')
            converted += 1
        except (OSError, RuntimeError, AttributeError) as exc:
            print(f'{path.name}: {exc}', file=sys.stderr)
            failed += 1

    print(f'Converted {converted}, copied {copied}, failed {failed} -> {output_dir}')
    if failed:
        raise RuntimeError(f'{failed} file(s) could not be processed')


if __name__ == '__main__':
    main()
