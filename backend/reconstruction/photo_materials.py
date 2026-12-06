"""Original-photo materials for measured and estimated surfaces, with visibility checks."""
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image
import cv2


def _sample_mask(mask, xy):
    result = np.empty(len(xy), np.float32)
    for first in range(0, len(xy), 16000):
        block = xy[first:first+16000].astype(np.float32)
        result[first:first+len(block)] = cv2.remap(mask, block[:,0:1], block[:,1:2], cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT).ravel()
    return result


def photo_scene(bundle, vertices, faces, colors, to_display, segment_categories, *, observed_faces=None):
    """No atlas resampling. Estimated patches retain their provenance when textured."""
    from .nose_silhouette import face_frame
    frame = face_frame(next(v for v in bundle.views if v.slot == 'front'))
    if frame is None:raise ValueError('No reliable face reference for photographic materials')
    observed_faces = len(faces) if observed_faces is None else observed_faces
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    centers, normals = mesh.triangles_center, mesh.face_normals
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    labels = np.full(len(faces), -1, np.int16)
    best = np.zeros(len(faces))
    projections = []
    for i, view in enumerate(bundle.views):
        R, t = view.world_to_camera[:,:3], view.world_to_camera[:,3]
        location = -R.T@t
        direction = location-centers
        distance = np.linalg.norm(direction, axis=1)
        facing = np.abs(np.einsum('ij,ij->i', normals, direction/np.maximum(distance[:,None], 1e-12)))
        pc = vertices@R.T+t
        q = pc@view.camera_k.T
        pix = np.c_[q[:,:2]/q[:,2:3], np.ones(len(vertices))] @ np.linalg.inv(view.original_to_model_px).T
        xy = pix[:,:2]/pix[:,2:3]
        h, w = view.original_rgb.shape[:2]
        projections.append(np.c_[xy[:,0]/w, 1-xy[:,1]/h])
        inside = ((xy[:,0] >= 1)&(xy[:,0] < w-2)&(xy[:,1] >= 1)&(xy[:,1] < h-2)&(pc[:,2] > 0))
        ids = np.flatnonzero((facing > .25)&inside[faces].all(axis=1))
        if not len(ids):continue
        hit = ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(location, (len(ids),3)),
            centers[ids]-location].astype(np.float32)))['t_hit'].numpy()
        ids = ids[np.isfinite(hit)&(np.abs(hit-1)*distance[ids] < frame.interocular*.02)]
        mask = np.isin(segment_categories(view.original_rgb), [1,2,3]).astype(np.float32)
        ids = ids[_sample_mask(mask, xy[faces[ids]].mean(axis=1)) > .99]
        score = facing[ids]**6
        if view.slot == 'front':score += (facing[ids] > .5)*2
        take = score > best[ids]
        best[ids[take]], labels[ids[take]] = score[take], i
    aligned = to_display(vertices)
    scene = trimesh.Scene()
    counts = {}
    estimated = np.arange(len(faces)) >= observed_faces
    for is_estimate in [False, True]:
        for i in [-1, *range(len(bundle.views))]:
            chosen = faces[(labels == i)&(estimated == is_estimate)]
            if not len(chosen):continue
            used, remap = np.unique(chosen, return_inverse=True)
            part = trimesh.Trimesh(aligned[used], remap.reshape(-1,3), process=False)
            name = ('EstimatedFLAME_' if is_estimate else 'V20Detail_')
            if i < 0:
                part.visual = trimesh.visual.ColorVisuals(part, vertex_colors=colors[used])
                name += 'SourceColors'
            else:
                view = bundle.views[i]
                part.visual = trimesh.visual.TextureVisuals(uv=projections[i][used],
                    material=trimesh.visual.material.PBRMaterial(name='Photo_'+view.slot,
                    baseColorTexture=Image.fromarray(view.original_rgb), metallicFactor=0, roughnessFactor=.9))
                name += view.slot
            part.metadata.update(estimated_geometry=is_estimate, photograph_projected=i >= 0)
            scene.add_geometry(part, geom_name=name, node_name=name)
            counts[name] = len(chosen)
    assert sum(counts.values()) == len(faces)
    return scene, {'triangle_counts': counts, 'observed_faces_preserved': observed_faces,
                   'estimated_faces': len(faces)-observed_faces, 'photographs_embedded': True}
