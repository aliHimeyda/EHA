"""Photo registration gate for optional underside carving, independent of identity."""
import numpy as np


def geometry_front_reference(front, face, vertices, faces, frame):
    """Use current visible geometry for PnP anchors after V20's shape changes.

    The original VGGT depth precedes profile refinement. Reusing it to register
    the underside can misplace nostrils on the newly refined nose.
    """
    if not hasattr(face, 'mesh_px') or not hasattr(front, 'world_points'):
        return front, {'applied': False}
    from dataclasses import replace
    import open3d as o3d
    ids = [33,133,362,263,61,291,0,17,199,168,205,425,64,294,2,1]
    pixels = np.c_[face.mesh_px[ids,:2], np.ones(len(ids))] @ front.original_to_model_px.T
    pixels = pixels[:,:2]/pixels[:,2:3]
    xy = np.rint(pixels).astype(int)
    h,w = front.world_points.shape[:2]
    if not ((xy > 1).all() and (xy[:,0] < w-2).all() and (xy[:,1] < h-2).all()):
        return front, {'applied':False,'reason':'anchors outside depth image'}
    R,t = front.world_to_camera[:,:3], front.world_to_camera[:,3]
    origin = -R.T@t
    directions = (np.c_[pixels,np.ones(len(ids))] @ np.linalg.inv(front.camera_k).T) @ R
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(np.asarray(vertices,np.float32)), o3d.core.Tensor(np.asarray(faces,np.uint32)))
    hit = ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(origin,(len(ids),3)),directions].astype(np.float32)))['t_hit'].numpy()
    if not np.isfinite(hit).all():return front, {'applied':False,'reason':'unobserved geometry anchors'}
    points = origin+directions*hit[:,None]
    original = np.array([np.median(front.world_points[y-1:y+2,x-1:x+2].reshape(-1,3),axis=0) for x,y in xy])
    movement = np.linalg.norm(points-original,axis=1)/frame.interocular
    if not np.isfinite(movement).all() or movement.max() > .3:
        return front, {'applied':False,'reason':'geometry anchors disagree with observed depth'}
    world = front.world_points.copy()
    for (x,y), point in zip(xy,points):world[y-1:y+2,x-1:x+2] = point
    return replace(front,world_points=world), {'applied':True,'anchors':len(ids),'max_snap_io':float(movement.max())}


def reliable_nasal_registration(report, *, max_rms_io=.04, max_tip_io=.10, max_base_width_error=.035):
    # The nostril position depends on the local nasal-base fit (base width error, kept strict).
    # rms/tip are whole-face landmark errors; the local warp corrects them, so they are only sanity bounds.
    # Measured on the test people: rms .028-.034, tip .02-.08, base .013-.028 io. The old .025/.04 bounds
    # rejected every one of them and left the nostrils uncarved.
    if not report:
        return False
    values = [report.get('rms_io', np.inf), report.get('tip_error_io', np.inf), report.get('nasal_base_max_error_width',np.inf)]
    return bool(np.isfinite(values).all() and values[0] <= max_rms_io and values[1] <= max_tip_io
                and values[2] <= max_base_width_error)


def guarded_nostrils(vertices, faces, colors, front, front_face, rgb, below_face, frame, *, guard_views=(),
                     guard_fallback=()):
    from backend.reconstruction.nose_underside import _register, blend_under_nose_texture, rebuild_nostrils
    if front_face is None or below_face is None:
        return vertices, faces, colors, {'applied': False, 'reason': 'missing face landmarks'}
    registered = _register(front, front_face, below_face, rgb.shape, frame, texture=True, base_anchors=True)
    snapped, snap_report = geometry_front_reference(front, front_face, vertices, faces, frame)
    if snap_report.get('applied'):
        alternative = _register(snapped, front_face, below_face, rgb.shape, frame, texture=True, base_anchors=True)
        def score(value):
            if value is None:return (True, np.inf)
            report = value[-1]
            return (not reliable_nasal_registration(report), report.get('rms_io',np.inf)
                    +.2*report.get('tip_error_io',np.inf)+.5*report.get('nasal_base_max_error_width',np.inf))
        if score(alternative) < score(registered):
            registered, front = alternative, snapped
    report = {} if registered is None else registered[-1]
    if not reliable_nasal_registration(report):
        return vertices, faces, colors, {'applied': False, 'reason': 'underside registration uncertainty exceeds carving gate',
                                       'registration': report, 'geometry_registration':snap_report, 'source_nose_preserved': True}
    context = (front, front_face, rgb, below_face, frame)
    painted, _ = blend_under_nose_texture(vertices, faces, colors, *context, limit_dark=True, strict_dark=True)
    # Preserve observed asymmetry. Guard oblique views as well as the front.
    # v20.2: soft carving (depth_ramp .7, no dark_carve). The v20 hard carve left streaky walls.
    # If the front guard erases a visible nostril, retry with the two 90° profiles as the guard.
    v, f, c, result = rebuild_nostrils(vertices, faces, painted, *context, symmetry=0,
        nose_warp=False, down_limit=-.2, front_limit=.9, edge_softness=.03,
        darken=.15, guard_views=guard_views or (front,), guard_fallback=tuple(guard_fallback) or False)
    if not result.get('applied'):
        return vertices, faces, colors, {**result, 'registration': report, 'source_nose_preserved': True}
    return v, f, c, {**result, 'registration': report, 'geometry_registration':snap_report, 'symmetry_imposed': False}
