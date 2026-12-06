"""Direct per-view photographic materials with geometric occlusion checks.

Avoids tiny UV charts and resampling a photograph into a fragmented atlas.
Unseen triangles keep the source vertex colors instead of invented details.
"""
import argparse
from pathlib import Path
import pickle
import sys
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.reconstruction.face_analysis import MediaPipeHeadSegmenter
from backend.reconstruction.nose_silhouette import face_frame
from tools.reconstruction.bake_capture_texture import sample
from tools.reconstruction.compare_flame_v12 import save_json, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v20', type=Path, required=True)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--surface', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = np.load(args.v20/'surface_world.npz')
    vertices, faces, colors = source['vertices'], source['faces'], source['colors']
    if args.surface:
        refined = np.load(args.surface)
        assert np.array_equal(refined['faces'], faces)
        vertices = refined['vertices']
    with (args.v20/'vggt_bundle.pkl').open('rb') as stream:
        bundle = pickle.load(stream)
    frame = face_frame(next(v for v in bundle.views if v.slot == 'front'))
    if frame is None:raise ValueError('Reliable face reference required')
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    centers, normals = mesh.triangles_center, mesh.face_normals
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    best = np.zeros(len(faces)); labels = np.full(len(faces), -1, np.int16); projections = []
    segmenter = MediaPipeHeadSegmenter(ROOT/'models/selfie_multiclass_256x256.tflite')
    for i, view in enumerate(bundle.views):
        R, t = view.world_to_camera[:,:3], view.world_to_camera[:,3]
        camera_center = -R.T@t
        direction = camera_center-centers
        distance = np.linalg.norm(direction, axis=1)
        # The source includes double-sided patches. Texture projection follows
        # visibility, not an unreliable winding sign on those patches.
        facing = np.abs(np.einsum('ij,ij->i', normals, direction/np.maximum(distance[:,None], 1e-9)))
        pc = vertices@R.T+t
        q = pc@view.camera_k.T
        pix = np.c_[q[:,:2]/q[:,2:3], np.ones(len(vertices))] @ np.linalg.inv(view.original_to_model_px).T
        xy = pix[:,:2]/pix[:,2:3]
        h, w = view.original_rgb.shape[:2]
        uv = np.c_[xy[:,0]/w, 1-xy[:,1]/h]
        projections.append(uv)
        inside = ((xy[:,0] >= 1)&(xy[:,0] < w-2)&(xy[:,1] >= 1)&(xy[:,1] < h-2)&(pc[:,2] > 0))
        ids = np.flatnonzero((facing > .25)&inside[faces].all(axis=1))
        if not len(ids):continue
        hit = ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(camera_center, (len(ids),3)),
                                                  centers[ids]-camera_center].astype(np.float32)))['t_hit'].numpy()
        ids = ids[np.isfinite(hit)&(np.abs(hit-1)*distance[ids] < frame.interocular*.02)]
        cats = segmenter.segment_categories(view.original_rgb)
        mask = np.isin(cats, [1,2,3]).astype(np.float32)
        center_xy = xy[faces[ids]].mean(axis=1)
        ids = ids[sample(mask, center_xy)[:,0] > .99]
        score = facing[ids]**6
        if view.slot == 'front':score += (facing[ids] > .5)*2
        take = score > best[ids]
        best[ids[take]], labels[ids[take]] = score[take], i
    segmenter.close()
    aligned = trimesh.load(args.comparison/'V20_aligned_preserved.glb', force='mesh', process=False)
    transform = np.linalg.lstsq(np.c_[source['vertices'], np.ones(len(vertices))], aligned.vertices, rcond=None)[0]
    aligned_vertices = np.c_[vertices, np.ones(len(vertices))] @ transform
    scene = trimesh.Scene()
    coverage = {}
    for i in [-1, *range(len(bundle.views))]:
        chosen = faces[labels == i]
        if not len(chosen):continue
        used, remap = np.unique(chosen, return_inverse=True)
        part = trimesh.Trimesh(aligned_vertices[used], remap.reshape(-1,3), process=False)
        if i < 0:
            part.visual = trimesh.visual.ColorVisuals(part, vertex_colors=colors[used])
            name = 'UnobservedSourceColors'
        else:
            view = bundle.views[i]
            part.visual = trimesh.visual.TextureVisuals(uv=projections[i][used], material=trimesh.visual.material.PBRMaterial(
                name='Photo_'+view.slot, baseColorTexture=Image.fromarray(view.original_rgb), metallicFactor=0, roughnessFactor=.9))
            name = 'Photograph_'+view.slot
        scene.add_geometry(part, geom_name=name)
        coverage[name] = len(chosen)
    backing = trimesh.load(args.comparison/'FLAME_neck_posterior.glb', force='mesh', process=False)
    scene.add_geometry(backing, geom_name='EstimatedFLAMEBacking')
    final = args.output/'EHA_V20_FLAME_PhotoMaterials.glb'
    final.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=True))
    assert sum(coverage.values()) == len(faces)
    reloaded = trimesh.load(final, force='scene', process=False)
    assert sum(len(m.faces) for name,m in reloaded.geometry.items() if name != 'EstimatedFLAMEBacking') == len(faces)
    save_json(args.output/'photo_material_report.json', {'source_sha256': digest(args.v20/'surface_world.npz'),
        'triangle_counts': coverage, 'surface_faces_preserved': len(faces), 'geometry_changed': bool(args.surface),
        'limitations': ['input-photo projection consistency is not independent anatomy validation',
                        'unobserved triangles retain source colors; posterior/neck inferred']})
    print(final, flush=True)


if __name__ == '__main__':main()
