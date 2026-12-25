"""Shared OBJ export settings for the headless Blender ingestion scripts."""

from pathlib import Path

import bpy


def check_obj_targets(targets: list[Path]) -> None:
    """Reject collisions before importing or writing any mesh in the batch."""
    seen = set()
    for path in targets:
        if path in seen:
            raise ValueError(f'multiple inputs would write {path}. Use distinct names or output directories')
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'output already exists: {path}. Choose a new output directory')
        seen.add(path)


def reset_scene() -> None:
    if bpy.context.active_object and bpy.context.active_object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()

    # Keep the next imported file from inheriting data from the previous one.
    pools = (
        bpy.data.meshes, bpy.data.materials, bpy.data.textures, bpy.data.images,
        bpy.data.armatures, bpy.data.libraries, bpy.data.lights, bpy.data.cameras,
    )
    bpy.data.batch_remove(ids=[item for pool in pools for item in pool])


def export_selected_obj(path: Path, *, triangulate: bool) -> None:
    bpy.ops.wm.obj_export(
        filepath=str(path),
        export_selected_objects=True,
        apply_modifiers=True,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=triangulate,
        export_materials=False,
        forward_axis='NEGATIVE_Z',
        up_axis='Y',
    )
