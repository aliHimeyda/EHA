"""FLAME is the primary head/eyes/neck; captured hair is an aligned component.

Dense face meshes are diagnostics and are never substituted for a full head.
Unseen scalp support and bust closure are explicitly estimated components.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import io
import json
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh
import open3d as o3d
from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.fitting import FlameFitter
from backend.head_builder.uv_rasterizer import UVRasterizer
from backend.head_builder.texture import TextureBaker
from backend.reconstruction.face_analysis import MediaPipeHeadSegmenter, MediaPipeFaceAnalyzer
from tools.reconstruction.assemble_head_hair import read_glb, write_glb, accessor_array, assemble
from tools.reconstruction.compare_flame_v12 import save_json, digest, geometry_report
from tools.reconstruction.bake_capture_texture import sample


def head_arrays(path):
    doc, binary = read_glb(path)
    primitive = doc["meshes"][0]["primitives"][0]
    mapping = np.asarray(doc["nodes"][0]["extras"]["nose_editor"]["render_to_template"])
    positions = accessor_array(doc, binary, primitive["attributes"]["POSITION"])
    vertices = np.zeros((5023, 3), np.float32)
    vertices[mapping] = positions
    faces = mapping[accessor_array(doc, binary, primitive["indices"]).reshape(-1, 3)]
    assert np.array_equal(vertices[mapping], positions)
    return doc, binary, vertices, faces


def hair_votes(points, normals, bundle, categories, *, surface=None):
    total, positive, support = np.zeros(len(points)), np.zeros(len(points)), np.zeros(len(points), int)
    for view in bundle.views:
        R, t = view.world_to_camera[:, :3], view.world_to_camera[:, 3]
        center = -R.T@t
        vector = center-points
        distance = np.linalg.norm(vector, axis=1)
        facing = np.einsum("ij,ij->i", normals, vector/np.maximum(distance[:, None], 1e-9))
        camera_points = points@R.T+t
        q = camera_points@view.camera_k.T
        uv = q[:, :2]/q[:, 2:3]
        inverse = np.linalg.inv(view.original_to_model_px)
        xy = np.c_[uv, np.ones(len(uv))]@inverse.T
        xy = xy[:, :2]/xy[:, 2:3]
        h, w = categories[view.slot].shape
        ok = (np.isfinite(xy).all(axis=1) & (camera_points[:, 2] > 0) & (facing > .15)
              & (xy[:, 0] >= 0) & (xy[:, 0] < w-1) & (xy[:, 1] >= 0) & (xy[:, 1] < h-1))
        ids = np.flatnonzero(ok)
        if surface is not None and len(ids):
            rays = np.c_[np.broadcast_to(center, (len(ids), 3)), points[ids]-center]
            hit = surface.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
            ids = ids[np.isfinite(hit) & (np.abs(hit-1)*distance[ids] < .006)]
        if not len(ids):
            continue
        pixel = np.rint(xy[ids]).astype(int)
        labels = categories[view.slot][pixel[:, 1], pixel[:, 0]]
        valid = np.isin(labels, [1, 2, 3])
        ids, labels = ids[valid], labels[valid]
        weight = facing[ids]**4
        positive[ids] += weight*(labels == 1)
        total[ids] += weight
        support[ids] += 1
    return positive/np.maximum(total, 1e-9), support


def neck_base_cap(vertices, faces, color):
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse] == 1]
    # The other opening in FLAME is the mouth; it must not be capped as neck.
    boundary = boundary[np.max(vertices[boundary, 1], axis=1) < -.10]
    ids = np.unique(boundary)
    if len(ids) < 3:
        raise ValueError("No unambiguous FLAME bust-base boundary")
    index = {int(v): i for i, v in enumerate(ids)}
    cap_vertices = np.vstack([vertices[ids], vertices[ids].mean(axis=0)])
    cap_faces = np.array([[index[int(b)], index[int(a)], len(ids)] for a, b in boundary])
    cap = trimesh.Trimesh(cap_vertices, cap_faces, vertex_colors=np.tile(color, (len(cap_vertices), 1)), process=False)
    cap.metadata.update(origin="estimated FLAME bust-base closure; not a scan")
    return cap


def remove_small_components(mesh, *, min_faces=80, fraction=.02):
    # UV charts duplicate boundary vertices. Connectivity must use welded XYZ,
    # otherwise valid texture islands are mistaken for floating debris.
    welded = mesh.copy()
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    components = trimesh.graph.connected_components(welded.face_adjacency, nodes=np.arange(len(welded.faces)))
    largest = max(map(len, components))
    keep = np.concatenate([c for c in components if len(c) >= max(min_faces, fraction*largest)])
    mesh.update_faces(np.isin(np.arange(len(mesh.faces)), keep))
    mesh.remove_unreferenced_vertices()
    return mesh


def transfer_observed_underside(image, rasterizer, vertices, transform, capture, texture):
    """Transfer supported photo appearance to FLAME UVs; never carve guessed holes."""
    source_report = json.loads((texture/"texture_report.json").read_text(encoding="utf-8"))
    if not source_report.get("below", {}).get("applied"):
        return {"applied": False, "reason": "source underside photo did not pass registration"}
    data = np.load(capture/"surface_world.npz")
    atlas = np.load(texture/"atlas.npz")
    if str(atlas["source_sha256"]) != digest(capture/"surface_world.npz"):
        raise ValueError("Underside atlas is not from the same captured subject surface")
    points = rasterizer.evaluate(vertices)
    tip = vertices[3564]
    region = ((np.abs(points[:,0]-tip[0]) < .028) & (points[:,1] < tip[1]+.008)
              & (points[:,1] > tip[1]-.020) & (points[:,2] > tip[2]-.025))
    ids = np.flatnonzero(region)
    if not len(ids):
        return {"applied": False, "reason": "no FLAME underside texels"}
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(data["vertices"].astype(np.float32)),
                        o3d.core.Tensor(data["faces"].astype(np.uint32)))
    world = transform.apply(points[ids]).astype(np.float32)
    closest = scene.compute_closest_points(o3d.core.Tensor(world))
    distance = np.linalg.norm(closest["points"].numpy()-world,axis=1)/transform.scale
    valid = distance < .003
    if valid.sum() < 100:
        return {"applied": False, "reason": "insufficient 3D agreement at FLAME underside"}
    face_ids = closest["primitive_ids"].numpy()[valid]
    bary2 = closest["primitive_uvs"].numpy()[valid]
    bary = np.c_[1-bary2.sum(axis=1),bary2]
    uv = np.einsum("ni,nij->nj",bary,atlas["uv"][atlas["indices"][face_ids]])
    source_image=np.array(Image.open(texture/"texture.png").convert("RGB"))
    pixel=np.c_[uv[:,0]*(source_image.shape[1]-1),(1-uv[:,1])*(source_image.shape[0]-1)]
    color=sample(source_image,pixel)
    selected=ids[valid]
    weight=.85*np.clip(1-distance[valid]/.003,0,1)
    weight*=np.clip((tip[1]+.008-points[selected,1])/.006,0,1)
    y,x=rasterizer.surface.pixel_y[selected],rasterizer.surface.pixel_x[selected]
    image[y,x]=np.rint(image[y,x]*(1-weight[:,None])+color*weight[:,None]).astype(np.uint8)
    return {"applied": True,"supported_texels":int((weight>0).sum()),
            "scope":"appearance only; FLAME nose geometry unchanged",
            "max_source_distance_nominal_mm":3.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--texture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--photo-nose", action="store_true", help="Try a bounded nose fit with held-out photo/profile guards")
    parser.add_argument("--underside-appearance", action="store_true",
                        help="Experimental nearest-surface appearance transfer; not enabled in primary output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    source_head = args.capture/"EHA_Person02_FLAME.glb"
    document, binary, vertices, faces = head_arrays(source_head)
    source_vertices = vertices.copy()
    with (args.capture/"vggt_bundle.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    workspace = ROOT.parent
    config = HeadBuilderConfig(model_path=workspace/"models/flame/FLAME2023Open/flame2023_Open.pkl",
        embedding_path=workspace/"models/flame/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz",
        uv_atlas_path=workspace/"results/flame/28_uv_atlas/flame_uv_atlas.npz")
    model = FlameModel(config)
    fitter = FlameFitter(model)
    fit = fitter.realign_geometry(fitter.fit(bundle), vertices, bundle)
    front = next(v for v in fit.views if v.view.slot == "front")
    transform = front.transform
    segmenter = MediaPipeHeadSegmenter(ROOT/"models/selfie_multiclass_256x256.tflite")
    categories = {v.slot: segmenter.segment_categories(v.original_rgb) for v in bundle.views}
    photo_nose = {"applied": False, "enabled": args.photo_nose}
    if args.photo_nose:
        from backend.head_builder.photo_nose import refine_photo_nose
        analyzer = MediaPipeFaceAnalyzer(ROOT/"models/face_landmarker.task")
        vertices, photo_nose = refine_photo_nose(model, fit, vertices, bundle, analyzer, segmenter.segment_categories)
        analyzer.close()
        save_json(args.output/"photo_nose_report.json", photo_nose)
        if photo_nose["applied"]:
            binary = bytearray(binary)
            primitive = document["meshes"][0]["primitives"][0]
            mapping = np.asarray(document["nodes"][0]["extras"]["nose_editor"]["render_to_template"])
            normals = np.asarray(trimesh.Trimesh(vertices, faces, process=False).vertex_normals)
            for semantic, array in [("POSITION", vertices[mapping]), ("NORMAL", normals[mapping])]:
                accessor = document["accessors"][primitive["attributes"][semantic]]
                view = document["bufferViews"][accessor["bufferView"]]
                offset = view.get("byteOffset", 0)+accessor.get("byteOffset", 0)
                payload = np.asarray(array,dtype="<f4").tobytes()
                assert len(payload) == accessor["count"]*12
                binary[offset:offset+len(payload)] = payload
                if "min" in accessor:
                    accessor["min"],accessor["max"] = array.min(axis=0).tolist(),array.max(axis=0).tolist()
    segmenter.close()
    skin = np.concatenate([v.original_rgb[categories[v.slot] == 2][::20] for v in bundle.views])
    skin_color = np.median(skin, axis=0).astype(np.uint8)
    print("Baking observed neck skin without changing face geometry", flush=True)
    expanded = []
    for item in fit.views:
        view = item.view
        h, w = view.face_mask.shape
        body = cv2.warpPerspective((categories[view.slot] == 2).astype(np.uint8), view.original_to_model_px,
                                   (w, h), flags=cv2.INTER_NEAREST).astype(bool)
        expanded.append(replace(item, view=replace(view, face_mask=view.face_mask | body)))
    rasterizer = UVRasterizer(model)
    baker = TextureBaker(model, rasterizer)
    neck_texture = baker.bake(vertices, expanded)
    image_view = document["bufferViews"][document["images"][0]["bufferView"]]
    old_texture = np.array(Image.open(io.BytesIO(binary[image_view.get("byteOffset", 0):
                                    image_view.get("byteOffset", 0)+image_view["byteLength"]])).convert("RGB"))
    points = rasterizer.evaluate(vertices)
    y, x = rasterizer.surface.pixel_y, rasterizer.surface.pixel_x
    neck = points[:, 1] < -.085
    weight = np.clip((-.085-points[:, 1])/.015, 0, 1)
    new_colors = neck_texture.image[y, x].copy()
    observed = neck_texture.observed_mask[y, x]
    new_colors[~observed] = skin_color
    if photo_nose["applied"]:
        from backend.head_builder.nose_refinement import NoseRefiner
        nose_weight = rasterizer.evaluate(np.repeat(NoseRefiner(model).roi_weights[:,None],3,axis=1))[:,0]
        eligible = (nose_weight > 0) & observed
        old_texture[y[eligible],x[eligible]] = np.rint(
            old_texture[y[eligible],x[eligible]]*(1-nose_weight[eligible,None])
            +neck_texture.image[y[eligible],x[eligible]]*nose_weight[eligible,None]).astype(np.uint8)
    old_texture[y[neck], x[neck]] = np.rint(old_texture[y[neck], x[neck]]*(1-weight[neck, None])
                                          +new_colors[neck]*weight[neck, None]).astype(np.uint8)
    # The posterior head has no photograph. Do not project a duplicate ear or
    # cheek onto it and present that as observed anatomy.
    posterior_weight = np.clip((-.045-points[:, 2])/.020, 0, 1)
    posterior = posterior_weight > 0
    old_texture[y[posterior], x[posterior]] = np.rint(
        old_texture[y[posterior], x[posterior]]*(1-posterior_weight[posterior, None])
        +skin_color*posterior_weight[posterior, None]).astype(np.uint8)
    underside_transfer={"applied":False,"reason":"experimental appearance transfer disabled; UV alignment requires validation"}
    if args.underside_appearance:
        underside_transfer=transfer_observed_underside(old_texture,rasterizer,vertices,transform,args.capture,args.texture)
    # Rebuild island gutters after changing neck texels, otherwise mipmapping
    # pulls obsolete dark beard/edge colors back across the new neck texture.
    dy, dx, sy, sx = baker._padding_cache
    old_texture[dy, dx] = old_texture[sy, sx]
    png = io.BytesIO()
    Image.fromarray(old_texture).save(png, format="PNG")
    binary = bytearray(binary)
    binary.extend(b"\0"*(-len(binary)%4))
    document["images"][0]["bufferView"] = len(document["bufferViews"])
    document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(png.getvalue())})
    binary.extend(png.getvalue())
    neck_head = args.output/"FLAME_head_neck.glb"
    write_glb(neck_head, document, binary)
    data = np.load(args.capture/"surface_world.npz")
    world_vertices, world_faces = data["vertices"], data["faces"]
    source_mesh = trimesh.Trimesh(world_vertices, world_faces, process=False)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(world_vertices.astype(np.float32)), o3d.core.Tensor(world_faces.astype(np.uint32)))
    probability, support = hair_votes(source_mesh.triangles_center, source_mesh.face_normals, bundle, categories, surface=scene)
    canonical_centers = transform.inverse(source_mesh.triangles_center)
    hair_mask = (probability >= .65) & (support >= 1) & (canonical_centers[:, 1] > -.045)
    if hair_mask.sum() < 1000:
        raise ValueError("Insufficient hair-only surface; full head cannot be replaced by dense diagnostic")
    atlas = np.load(args.texture/"atlas.npz")
    mapping, indices, uv = atlas["mapping"], atlas["indices"], atlas["uv"]
    assert np.array_equal(mapping[indices], world_faces)
    head_positions = transform.inverse(world_vertices[mapping])
    hair = trimesh.Trimesh(head_positions, indices[hair_mask], process=False)
    hair.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        name="ObservedHairTexture", baseColorTexture=Image.open(args.texture/"texture.png").convert("RGB"),
        metallicFactor=0, roughnessFactor=.9))
    hair.remove_unreferenced_vertices()
    # Small detached islands are reconstruction debris, not additional hair layers.
    hair = remove_small_components(hair)
    hair_path = args.output/"ObservedHair.glb"
    hair_path.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(hair), include_normals=True))
    head_mesh = trimesh.Trimesh(vertices, faces, process=False)
    scalp_vote, _ = hair_votes(transform.apply(vertices), np.asarray(head_mesh.vertex_normals)@transform.rotation.T,
                                bundle, categories)
    scalp = ((vertices[:, 1] > .025) & ((scalp_vote > .55) | (vertices[:, 2] < -.045) | (vertices[:, 1] > .085)))
    scalp &= ~((vertices[:, 2] > .015) & (vertices[:, 1] < .075) & (np.abs(vertices[:, 0]) < .065))
    scalp_faces = faces[np.all(scalp[faces], axis=1)]
    observed_hair_ids = np.unique(world_faces[hair_mask])
    hair_points = transform.inverse(world_vertices[observed_hair_ids])
    _, nearest = cKDTree(hair_points).query(vertices)
    shell_vertices = vertices + np.asarray(head_mesh.vertex_normals)*.004
    shell = trimesh.Trimesh(shell_vertices, scalp_faces,
                            vertex_colors=data["colors"][observed_hair_ids[nearest]], process=False)
    shell.remove_unreferenced_vertices()
    shell.metadata.update(origin="estimated scalp-conforming support; not strand or skull measurement")
    shell_path = args.output/"EstimatedScalpSupport.glb"
    shell_path.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(shell), include_normals=True))
    cap = neck_base_cap(vertices, faces, skin_color)
    cap_path = args.output/"EstimatedBustBase.glb"
    cap_path.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(cap), include_normals=True))
    previous = neck_head
    for name, path in [("EstimatedScalpSupport", shell_path), ("ObservedHair", hair_path), ("EstimatedBustBase", cap_path)]:
        doc, payload = assemble(previous, path, component_name=name)
        destination = args.output/("EHA_Person02_FullHead.glb" if name == "EstimatedBustBase" else name+"_combined.glb")
        write_glb(destination, doc, payload)
        previous = destination
    final_doc, final_binary, final_vertices, final_faces = head_arrays(previous)
    if not np.array_equal(final_vertices, vertices) or not np.array_equal(final_faces, faces):
        raise ValueError("Full-head assembly altered the protected FLAME face")
    source_doc, _ = read_glb(source_head)
    assert final_doc["nodes"][0] == source_doc["nodes"][0]
    combined = trimesh.util.concatenate([head_mesh, cap])
    combined.merge_vertices(merge_tex=True, merge_norm=True)
    report = {"primary_glb": str(previous), "primary_sha256": digest(previous), "seconds": time.perf_counter()-start,
        "flame_topology_preserved": True,
        "source_flame_vertices_unchanged": bool(np.array_equal(vertices,source_vertices)),
        "photo_nose": photo_nose, "rig_metadata_exact": True,
        "full_head_and_neck": True, "observed_hair_faces": len(hair.faces), "estimated_scalp_faces": len(shell.faces),
        "neck_observed_texels": int((neck & observed).sum()),
        "posterior_texture_is_estimated": True,
        "below_texture_transfer": underside_transfer,
        "head_and_neck_geometry": geometry_report(combined.vertices, combined.faces),
        "components": [n.get("name") for n in final_doc["nodes"]],
        "limitations": ["posterior skull and neck shape use FLAME prior; no posterior photo supplied",
                        "scalp support and bust-base closure are estimated",
                        "hair, beard and eyebrows are surface/texture representations, not measured individual strands",
                        "photo consistency and GLB validity do not establish exact nasal anatomy"]}
    save_json(args.output/"full_head_report.json", report)
    print(previous, flush=True)


if __name__ == "__main__":
    main()
