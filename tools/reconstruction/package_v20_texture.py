"""Package an existing photo UV atlas in the preserved V20/FLAME coordinate frame."""
import argparse
from pathlib import Path
import sys
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.reconstruction.compare_flame_v12 import digest, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v20', type=Path, required=True)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--texture', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--surface', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = np.load(args.v20/'surface_world.npz')
    atlas = np.load(args.texture/'atlas.npz')
    if str(atlas['source_sha256']) != digest(args.v20/'surface_world.npz'):
        raise ValueError('Texture atlas belongs to a different source surface')
    mapping, faces, uv = atlas['mapping'], atlas['indices'], atlas['uv']
    assert np.array_equal(mapping[faces], source['faces'])
    aligned = trimesh.load(args.comparison/'V20_aligned_preserved.glb', force='mesh', process=False)
    assert np.array_equal(aligned.faces, source['faces'])
    world = source['vertices']
    transform = np.linalg.lstsq(np.c_[world, np.ones(len(world))], aligned.vertices, rcond=None)[0]
    assert np.max(np.abs(np.c_[world, np.ones(len(world))] @ transform - aligned.vertices)) < 1e-6
    if args.surface:
        surface = np.load(args.surface)
        assert np.array_equal(surface['faces'], source['faces'])
        world = surface['vertices']
    vertices = (np.c_[world, np.ones(len(world))] @ transform)[mapping]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        name='OriginalPhotographs', baseColorTexture=Image.open(args.texture/'texture.png').convert('RGB'),
        metallicFactor=0, roughnessFactor=.88))
    scene = trimesh.load(args.comparison/'EHA_V20_FLAME_DetailComposite.glb', force='scene', process=False)
    del scene.geometry['V20ObservedSurface']
    scene.add_geometry(mesh, geom_name='V20PhotoSurface', node_name='V20PhotoSurface')
    path = args.output/'EHA_V20_FLAME_Textured.glb'
    path.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=True))
    save_json(args.output/'texture_package_report.json', {'source_sha256': digest(args.v20/'surface_world.npz'),
        'uv_triangles_preserved': True, 'geometry_changed': bool(args.surface),
        'texture_source': str(args.texture), 'glb': str(path)})
    print(path)


if __name__ == '__main__':
    main()
