"""Bake original local photographs onto captured geometry without changing its shape."""
from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import distance_transform_edt
import trimesh
import xatlas
from backend.reconstruction.face_analysis import MediaPipeFaceAnalyzer, MediaPipeHeadSegmenter
from backend.reconstruction.nose_silhouette import face_frame
from backend.reconstruction.nose_underside import _register
from tools.reconstruction.make_head_viewer import viewer_transform
from tools.reconstruction.compare_flame_v12 import save_json, digest


def sample(image, xy):
    # OpenCV's remap output dimensions are limited to signed 16-bit sizes.
    parts = [cv2.remap(image, block[:, 0:1].astype(np.float32), block[:, 1:2].astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(len(block), -1)
             for block in np.array_split(xy, max(1, (len(xy)+15999)//16000)) if len(block)]
    return np.concatenate(parts) if parts else np.empty((0, 1 if image.ndim == 2 else image.shape[2]))


def linear(rgb):
    rgb = rgb.astype(np.float32)/255.0
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def fill_atlas_gutters(texture, occupied):
    """Fill empty UV texels so minification never blends skin with black gaps.

    Sparse tiny charts can fall entirely between pixel centers. Empty atlas space
    is padding, not measured surface; it must not initialize to black.
    """
    if not occupied.any():
        raise ValueError('No rasterized UV texels')
    nearest = distance_transform_edt(~occupied, return_distances=False, return_indices=True)
    result = texture.copy()
    result[~occupied] = texture[nearest[0][~occupied], nearest[1][~occupied]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=2048, choices=[1024, 2048, 4096])
    parser.add_argument("--atlas", type=Path, help="Reuse a previously saved UV atlas for this exact surface")
    parser.add_argument("--surface", type=Path, help="Validated refinement with identical source topology")
    parser.add_argument("--selection", choices=['best', 'blend'], default='best')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    with (args.capture/"vggt_bundle.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    data = np.load(args.capture/"surface_world.npz")
    vertices, faces, colors = data["vertices"], data["faces"], data["colors"]
    if args.surface:
        refined = np.load(args.surface)
        if not np.array_equal(refined['faces'], faces) or refined['vertices'].shape != vertices.shape:
            raise ValueError('Refinement changed source topology')
        vertices = refined['vertices']
    source = trimesh.Trimesh(vertices, faces, process=False)
    print("Unwrapping captured mesh", flush=True)
    if args.atlas:
        cached = np.load(args.atlas)
        if str(cached["source_sha256"]) != digest(args.capture/"surface_world.npz"):
            raise ValueError("Cached atlas belongs to another surface")
        mapping, indices, uv = cached["mapping"], cached["indices"], cached["uv"]
    else:
        atlas = xatlas.Atlas()
        atlas.add_mesh(vertices.astype(np.float32), faces.astype(np.uint32))
        packing = xatlas.PackOptions()
        packing.resolution, packing.padding = args.resolution, 4
        atlas.generate(pack_options=packing)
        mapping, indices, uv = atlas[0]
    np.savez_compressed(args.output/"atlas.npz", mapping=mapping, indices=indices, uv=uv,
                         source_sha256=np.array(digest(args.capture/"surface_world.npz")))
    uv_scene = o3d.t.geometry.RaycastingScene()
    uv_scene.add_triangles(o3d.core.Tensor(np.c_[uv, np.zeros(len(uv))].astype(np.float32)),
                           o3d.core.Tensor(indices.astype(np.uint32)))
    world_scene = o3d.t.geometry.RaycastingScene()
    world_scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    segmenter = MediaPipeHeadSegmenter(ROOT/"models/selfie_multiclass_256x256.tflite")
    views = []
    for view in bundle.views:
        cats = segmenter.segment_categories(view.original_rgb)
        views.append(SimpleNamespace(slot=view.slot, rgb=view.original_rgb, K=view.camera_k,
                                     camera=view.world_to_camera, inverse=np.linalg.inv(view.original_to_model_px),
                                     mask=np.isin(cats, [1, 2, 3]).astype(np.float32), below=False))
    front = next(v for v in bundle.views if v.slot == "front")
    frame = face_frame(front)
    if frame is None:
        raise ValueError("A reliable front face reference is required for texture visibility checks")
    below_report = {"applied": False}
    below_path = args.photos/"below.png"
    if below_path.exists() and frame is not None:
        analyzer = MediaPipeFaceAnalyzer(ROOT/"models/face_landmarker.task")
        rgb = np.array(Image.open(below_path).convert("RGB"))
        a, b = analyzer.analyze(front.original_rgb), analyzer.analyze(rgb)
        registered = None if a is None or b is None else _register(front, a, b, rgb.shape, frame, texture=True)
        if registered is not None and registered[-1].get('tip_error_io', 1) <= .05:
            K, R, t, _, warp, info = registered
            original_to_projection = np.vstack([warp, [0, 0, 1]])
            camera = np.column_stack([R, t*frame.interocular-R@frame.origin])
            views.append(SimpleNamespace(slot="below", rgb=rgb, K=K, camera=camera,
                                         inverse=np.linalg.inv(original_to_projection),
                                         mask=np.isin(segmenter.segment_categories(rgb), [2, 3]).astype(np.float32), below=True))
            below_report = {"applied": True, **info}
        elif registered is not None:
            below_report = {"applied": False, "reason": "underside photo registration is too uncertain for sharp texture", **registered[-1]}
        analyzer.close()
    segmenter.close()
    size = args.resolution
    texture = np.zeros((size, size, 3), np.uint8)
    observed = np.zeros((size, size), bool)
    occupied = np.zeros((size, size), bool)
    coverage = {v.slot: 0 for v in views}
    vertex_normals = np.asarray(source.vertex_normals)
    tri_vertices = vertices[mapping[indices]]
    tri_normals = vertex_normals[mapping[indices]]
    tri_colors = colors[mapping[indices]]
    print("Projecting original photos with mesh visibility", flush=True)
    for first in range(0, size*size, 100000):
        if first % 500000 == 0:
            print(f"Texture projection {100*first/(size*size):.0f}%", flush=True)
        flat = np.arange(first, min(first+100000, size*size))
        yy, xx = flat//size, flat%size
        rays = np.c_[(xx+.5)/size, 1-(yy+.5)/size, np.ones(len(flat)), np.zeros((len(flat), 2)), -np.ones(len(flat))]
        hit = uv_scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
        keep = np.isfinite(hit["t_hit"].numpy())
        yy, xx = yy[keep], xx[keep]
        occupied[yy, xx] = True
        if not keep.any():
            continue
        ids = hit["primitive_ids"].numpy()[keep]
        bary2 = hit["primitive_uvs"].numpy()[keep]
        bary = np.c_[1-bary2.sum(axis=1), bary2]
        points = np.einsum("ni,nij->nj", bary, tri_vertices[ids])
        normals = np.einsum("ni,nij->nj", bary, tri_normals[ids])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        fallback = np.einsum("ni,nij->nj", bary, tri_colors[ids])
        total = np.zeros((len(points), 3), np.float32)
        weights = np.zeros(len(points), np.float32)
        for view in views:
            R, t = view.camera[:, :3], view.camera[:, 3]
            center = -R.T@t
            direction = center-points
            distance = np.linalg.norm(direction, axis=1)
            facing = np.sum(normals*direction/np.maximum(distance[:, None], 1e-9), axis=1)
            camera_points = points@R.T+t
            q = camera_points@view.K.T
            projection = q[:, :2]/q[:, 2:3]
            original = np.c_[projection, np.ones(len(points))]@view.inverse.T
            xy = original[:, :2]/original[:, 2:3]
            h, w = view.rgb.shape[:2]
            valid = ((facing > .15) & (camera_points[:, 2] > 0) & np.isfinite(xy).all(axis=1)
                     & (xy[:, 0] >= 1) & (xy[:, 0] < w-2) & (xy[:, 1] >= 1) & (xy[:, 1] < h-2))
            if view.below:
                local = frame.to_face(points)/frame.interocular
                tip = frame.tip/frame.interocular
                valid &= ((np.abs(local[:, 0]-tip[0]) < .42) & (local[:, 1] > tip[1]-.20)
                          & (local[:, 1] < tip[1]+.26) & (local[:, 2] > tip[2]-.40))
            selected = np.flatnonzero(valid)
            if not len(selected):
                continue
            test_rays = np.c_[np.broadcast_to(center, (len(selected), 3)), points[selected]-center]
            depth = world_scene.cast_rays(o3d.core.Tensor(test_rays.astype(np.float32)))["t_hit"].numpy()
            visible = np.isfinite(depth) & (np.abs(depth-1)*distance[selected] < frame.interocular*.02)
            selected = selected[visible]
            if not len(selected):
                continue
            mask = sample(view.mask, xy[selected])[:, 0] >= .999
            selected = selected[mask]
            if not len(selected):
                continue
            weight = facing[selected]**8 * (4 if view.below else 1.4 if view.slot == 'front' else 1)
            rgb = sample(view.rgb, xy[selected])
            if args.selection == 'best':
                better = weight > weights[selected]
                ids = selected[better]
                total[ids] = linear(rgb[better])*weight[better, None]
                weights[ids] = weight[better]
            else:
                total[selected] += linear(rgb)*weight[:, None]
                weights[selected] += weight
            coverage[view.slot] += len(selected)
        supported = weights > 1e-9
        color = np.clip(total/np.maximum(weights[:, None], 1e-9), 0, 1)
        srgb = np.where(color <= .0031308, 12.92*color, 1.055*color**(1/2.4)-.055)*255
        fallback[supported] = srgb[supported]
        texture[yy, xx] = np.clip(np.rint(fallback), 0, 255).astype(np.uint8)
        observed[yy[supported], xx[supported]] = True
    texture = fill_atlas_gutters(texture, occupied)
    image = Image.fromarray(texture)
    image.save(args.output/"texture.png")
    Image.fromarray((observed*255).astype(np.uint8)).save(args.output/"observed_texels.png")
    with (args.capture/"vggt_bundle.pkl").open("rb") as stream:
        original_bundle = pickle.load(stream)
    transform = viewer_transform(original_bundle, vertices)
    display_normals = (vertex_normals[mapping]@front.world_to_camera[:, :3].T)*[1, -1, -1]
    mesh = trimesh.Trimesh(transform(vertices[mapping]), indices,
                           vertex_normals=display_normals, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        name="PhotographTexture", baseColorTexture=image, metallicFactor=0, roughnessFactor=.82))
    mesh.metadata.update(scale_source="normalized_display_only", unseen_surface="inferred_or_unobserved",
                         geometry_source="captured surface; unchanged by texture bake")
    path = args.output/"EHA_Person02_Textured.glb"
    path.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(mesh), include_normals=True))
    assert np.array_equal(vertices[mapping[indices]], vertices[faces]), "UV unwrap changed triangles"
    reload = trimesh.load(path, force="mesh", process=False)
    assert len(reload.faces) == len(faces) and np.isfinite(reload.vertices).all()
    save_json(args.output/"texture_report.json", {
        "status": "success", "seconds": time.perf_counter()-start, "resolution": size,
        "geometry_unchanged": not bool(args.surface), "selection": args.selection,
        "surface_triangles": len(faces), "observed_texels": int(observed.sum()),
        "occupied_texels": int(occupied.sum()), "per_view_texels": coverage, "below": below_report,
        "glb_sha256": digest(path), "source_surface_sha256": digest(args.capture/"surface_world.npz"),
        "limitations": ["unobserved texels retain captured/interpolated vertex colors",
                        "appearance improvement does not validate anatomical measurements"]})
    print(path, flush=True)


if __name__ == "__main__":
    main()
