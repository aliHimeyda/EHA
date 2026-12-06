"""Conservative subject-relative cleanup with fixed-camera photo regression checks."""
import argparse
from pathlib import Path
import pickle
import sys
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.reconstruction.detail_cleanup import bounded_cleanup
from backend.reconstruction.face_analysis import MediaPipeHeadSegmenter
from backend.reconstruction import nose_silhouette as NS, nose_relief as NR, silhouette_fit as SF
from tools.reconstruction.compare_flame_v12 import save_json, digest


def measurements(profiles, vertices):
    result = {}
    for slot, (projection, _) in profiles.items():
        cam, side, lo, hi, io_px, target, before, valid, nose_rows = projection
        model = SF._model_extreme(cam.project(vertices)[0], side, lo, hi)
        for name, rows in [('face_jaw', np.arange(hi-lo)), ('nose', np.unique(nose_rows))]:
            rows = rows[valid[rows] & np.isfinite(model[rows])]
            if len(rows) < 12:
                continue
            err = np.abs(model[rows] - target[rows]) / io_px
            result[slot+'_'+name] = {'rows': int(len(rows)), 'mean_io': float(err.mean()),
                                    'p95_io': float(np.percentile(err, 95))}
    return result


def no_regression(before, after):
    return (before.keys() == after.keys() and bool(before)
            and all(after[k][metric] <= before[k][metric] + 1e-8
                    for k in before for metric in ['mean_io', 'p95_io']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v20', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = np.load(args.v20/'surface_world.npz')
    with (args.v20/'vggt_bundle.pkl').open('rb') as stream:
        bundle = pickle.load(stream)
    vertices, faces = source['vertices'], source['faces']
    frame = NS.face_frame(next(v for v in bundle.views if v.slot == 'front'))
    if frame is None or not np.isfinite(frame.interocular) or frame.interocular <= 0:
        raise ValueError('No reliable subject-relative face frame')
    q, tip = frame.to_face(vertices)/frame.interocular, frame.tip/frame.interocular
    s = NR._smoothstep
    nose = (s((.40-np.abs(q[:,0]-tip[0]))/.12) * s((q[:,1]-tip[1]+.5)/.12)
            * s((tip[1]+.18-q[:,1])/.10) * s((q[:,2]-tip[2]+.5)/.15))
    jaw = (s((q[:,1]-frame.mouth_down/frame.interocular-.12)/.18)
           * s((1.05-np.abs(q[:,0]))/.2) * s((q[:,2]+1.1)/.2))
    profiles = {}
    section = NS.midline(frame.to_face(vertices), frame, NS.NoseSilhouetteConfig(midline_halfwidth_frac=.09))
    segmenter = MediaPipeHeadSegmenter(ROOT/'models/selfie_multiclass_256x256.tflite')
    if section is not None:
        curve, _ = section
        lo, hi = -.05, (frame.tip[1]+.48*(frame.mouth_down-frame.tip[1]))/frame.interocular
        y = np.linspace(lo, hi, 80)
        ridge = np.c_[np.full(len(y), frame.tip[0]), y*frame.interocular,
                      np.interp(y*frame.interocular, curve[:,1], curve[:,0])]
        for view in bundle.views:
            if view.slot in SF.PROFILE_SLOTS:
                sample = NR._profile_samples(view, segmenter.segment_categories(view.original_rgb),
                                             vertices, frame, ridge, (lo, hi), detail=True)
                if sample is not None:
                    profiles[view.slot] = (sample[2], sample[3])
    segmenter.close()
    if len(profiles) != 2:
        nose[:] = 0
    weights = np.maximum(nose, jaw)
    # Keep already fitted outline vertices fixed. Interior noise may be removed
    # without erasing the person's asymmetric jaw/nose profile.
    for projection, _ in profiles.values():
        cam, side, lo, hi, _, _, extreme, _, _ = projection
        uv = cam.project(vertices)[0]
        rows = np.rint(uv[:,1]).astype(int)-lo
        inside = (rows >= 0)&(rows < hi-lo)
        ids = np.flatnonzero(inside)
        rim = ids[side*uv[ids,0] >= extreme[rows[ids]]-.75]
        weights[rim] = 0
    candidate, cleanup = bounded_cleanup(vertices, faces, weights, frame.interocular)
    before = measurements(profiles, vertices)
    accepted, fraction, after, maximum_px = vertices.copy(), 0., before, 0.
    for fraction_try in [1., .5, .25, .125]:
        trial = (vertices + fraction_try*(candidate-vertices)).astype(vertices.dtype)
        trial_error = measurements(profiles, trial)
        # Original VGGT camera transforms stay fixed; geometry may move at most
        # half a model pixel in every supplied view. Never fit cameras to trial.
        max_px = 0.
        for view in bundle.views:
            def project(p):
                pc = p @ view.world_to_camera[:,:3].T + view.world_to_camera[:,3]
                uvw = pc @ view.camera_k.T
                return uvw[:,:2]/uvw[:,2:3]
            max_px = max(max_px, float(np.max(np.linalg.norm(project(trial)-project(vertices), axis=1))))
        if max_px <= .5 and no_regression(before, trial_error):
            accepted, fraction, after, maximum_px = trial, fraction_try, trial_error, max_px
            break
    np.savez_compressed(args.output/'surface_world.npz', vertices=accepted, faces=faces, colors=source['colors'])
    mesh = trimesh.Trimesh(accepted, faces, vertex_colors=source['colors'], process=False)
    (args.output/'polished_world.glb').write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(mesh)))
    report = {'source_sha256': digest(args.v20/'surface_world.npz'), 'cleanup': cleanup,
              'accepted_fraction': fraction, 'accepted_moved_vertices': int(np.any(accepted != vertices, axis=1).sum()),
              'max_projection_displacement_model_px': maximum_px, 'fixed_camera_before': before,
              'fixed_camera_after': after, 'topology_unchanged': True,
              'nose_cleanup_enabled': len(profiles) == 2,
              'validation_scope': 'input-photo consistency only; not independent anatomical ground truth'}
    save_json(args.output/'geometry_cleanup_report.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
