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


def photo_scene(bundle, vertices, faces, colors, to_display, segment_categories, *, observed_faces=None, camera_overrides=None, repair_skin_gaps=False):
    """No atlas resampling. Estimated patches retain their provenance when textured."""
    from .nose_silhouette import face_frame
    frame = face_frame(next(v for v in bundle.views if v.slot == 'front'))
    if frame is None:raise ValueError('No reliable face reference for photographic materials')
    observed_faces = len(faces) if observed_faces is None else observed_faces
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    centers, normals = mesh.triangles_center, mesh.face_normals
    nasal_faces = np.ones(len(faces),bool)
    repair_region = np.zeros(len(faces),bool)
    central_faces = np.zeros(len(faces),bool)
    if hasattr(frame,'to_face') and hasattr(frame,'tip'):
        local = frame.to_face(centers)/frame.interocular;tip = frame.tip/frame.interocular
        central_faces = np.abs(local[:,0]) < .60
        nasal_faces = ((np.abs(local[:,0]-tip[0])<.45)&(local[:,1]>tip[1]-.65)
                       &(local[:,1]<tip[1]+.25)&(local[:,2]>tip[2]-.65))
        if repair_skin_gaps:
            repair_region = ((np.abs(local[:,0])<1.05)&(local[:,1]>-.55)
                &(local[:,1]<frame.mouth_down/frame.interocular+.8)&(local[:,2]>tip[2]-1)&~nasal_faces)
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    labels = np.full(len(faces), -1, np.int16)
    best = np.zeros(len(faces))
    projections = []
    candidates = []
    for view in bundle.views:
        corrected = (camera_overrides or {}).get(view.slot)
        candidates.append((view,view.world_to_camera,False))
        if corrected is not None:candidates.append((view,np.asarray(corrected),True))
    for i, (view,camera,is_corrected) in enumerate(candidates):
        R, t = camera[:,:3], camera[:,3]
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
        eligible = np.ones(len(faces),bool)
        if view.slot in (camera_overrides or {}):eligible = nasal_faces if is_corrected else ~nasal_faces
        ids = np.flatnonzero((facing > np.where(repair_region,.05,.25))&inside[faces].all(axis=1)&eligible)
        if not len(ids):continue
        hit = ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(location, (len(ids),3)),
            centers[ids]-location].astype(np.float32)))['t_hit'].numpy()
        error = np.abs(hit-1)*distance[ids]
        visible = np.isfinite(hit)&(error < frame.interocular*np.where(repair_region[ids],.04,.02))
        # A triangle can be partially visible while its center is covered by a
        # neighbouring patch. Rejecting the entire face causes pale color holes.
        retry = np.flatnonzero(np.isfinite(hit)&~visible&(error < frame.interocular*.08))
        if len(retry):
            points = .8*vertices[faces[ids[retry]]] + .2*centers[ids[retry],None,:]
            points = points.reshape(-1,3)
            rays = np.c_[np.broadcast_to(location,(len(points),3)),points-location]
            depth = ray.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))['t_hit'].numpy()
            corner_visible = np.isfinite(depth)&(np.abs(depth-1)*np.linalg.norm(points-location,axis=1)<frame.interocular*.02)
            visible[retry] = corner_visible.reshape(-1,3).any(axis=1)
        ids = ids[visible]
        mask = np.isin(segment_categories(view.original_rgb), [1,2,3]).astype(np.float32)
        ids = ids[_sample_mask(mask, xy[faces[ids]].mean(axis=1)) > .99]
        # Compare actual photo sampling density. A hard front-view bonus used
        # to beat a sharper profile even on a cheek seen at a grazing angle.
        triangle_xy = xy[faces[ids]]
        edge_a = triangle_xy[:,1]-triangle_xy[:,0]
        edge_b = triangle_xy[:,2]-triangle_xy[:,0]
        pixel_area = np.abs(edge_a[:,0]*edge_b[:,1]-edge_a[:,1]*edge_b[:,0])*.5
        score = pixel_area * facing[ids]**2
        # Keep directly observed frontal eyes/lips/nasal landmarks in their
        # common camera. Uncalibrated cross-view differences must not splice
        # multiple expressions through these identity-sensitive regions.
        if view.slot == 'front' and not is_corrected:
            score[central_faces[ids] & (facing[ids] > .75)] = np.inf
        take = score > best[ids]
        best[ids[take]], labels[ids[take]] = score[take], i
    aligned = to_display(vertices)
    scene = trimesh.Scene()
    counts = {}
    estimated = np.arange(len(faces)) >= observed_faces
    for is_estimate in [False, True]:
        for i in [-1, *range(len(candidates))]:
            chosen = faces[(labels == i)&(estimated == is_estimate)]
            if not len(chosen):continue
            used, remap = np.unique(chosen, return_inverse=True)
            part = trimesh.Trimesh(aligned[used], remap.reshape(-1,3), process=False)
            name = ('EstimatedFLAME_' if is_estimate else 'V20Detail_')
            if i < 0:
                part.visual = trimesh.visual.ColorVisuals(part, vertex_colors=colors[used])
                name += 'SourceColors'
            else:
                view,_,is_corrected = candidates[i]
                part.visual = trimesh.visual.TextureVisuals(uv=projections[i][used],
                    material=trimesh.visual.material.PBRMaterial(name='Photo_'+view.slot,
                    baseColorTexture=Image.fromarray(view.original_rgb), metallicFactor=0, roughnessFactor=.9))
                name += view.slot+('_nose' if is_corrected else '')
            part.metadata.update(estimated_geometry=is_estimate, photograph_projected=i >= 0)
            scene.add_geometry(part, geom_name=name, node_name=name)
            counts[name] = len(chosen)
    assert sum(counts.values()) == len(faces)
    return scene, {'triangle_counts': counts, 'observed_faces_preserved': observed_faces,
                   'estimated_faces': len(faces)-observed_faces, 'photographs_embedded': True,
                   'refined_texture_camera_slots':list((camera_overrides or {}).keys()),
                   'camera_correction_region':'nose_only',
                   'photo_selection':'central_front_lock_else_visible_pixel_density'}
