"""Bounded photo-landmark nose candidate with held-out view and profile checks.

This measures agreement with input detections, not anatomical ground truth.
It cannot turn uncalibrated photographs into clinical measurements.
"""
import numpy as np
from scipy.optimize import least_squares
from backend.reconstruction.preprocess import apply_homogeneous
from .nose_refinement import NoseRefiner
from .landmarks import AnatomicalLandmarks
from .mesh_quality import MeshQualityGate
from .observations import project_world
from .v12_integration import (landmark_metrics, recover_profile_views, canonical_bundle,
                              _subdivide, _profile_contexts, _profile_errors)
from backend.reconstruction.nose_silhouette import face_frame

NOSE_IDS = (168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358)


def refine_photo_nose(model, fit, vertices, bundle, analyzer, segment):
    original = np.asarray(vertices, np.float32).copy()
    report = {"applied": False, "scope": "input photo consistency; no anatomical ground truth",
              "outside_nose_max_displacement": 0.0}
    with np.load(model.config.embedding_path) as embedding:
        rows = [int(np.flatnonzero(embedding["landmark_indices"] == i)[0]) for i in NOSE_IDS]
        triangles = model.faces[embedding["lmk_face_idx"][rows]]
        bary = embedding["lmk_b_coords"][rows]
    observations = []
    for item in fit.views:
        if item.view.slot not in ("front", "right_45", "left_45"):
            continue
        face = analyzer.analyze(item.view.original_rgb)
        if face is None:
            continue
        target = face.mesh_px[list(NOSE_IDS), :2]
        observations.append((item, target))
    if {o[0].view.slot for o in observations} != {"front", "right_45", "left_45"}:
        report["reason"] = "three_reliable_photo_views_required"
        return original, report
    weights = NoseRefiner(model).roi_weights
    ids = np.flatnonzero(weights > .02)
    edges = np.unique(np.sort(np.concatenate([model.faces[:,[0,1]], model.faces[:,[1,2]], model.faces[:,[2,0]]]),axis=1),axis=0)
    edges = edges[np.any(np.isin(edges,ids),axis=1)]
    anatomy = AnatomicalLandmarks(model)
    anchor = anatomy.evaluate(original)

    def landmarks(v):
        return np.einsum("ni,nij->nj", bary, v[triangles])

    def photo_errors(v):
        points = landmarks(v)
        errors = {}
        for item, target in observations:
            uv, depth = project_world(points, item.view.camera_k, item.head_to_camera)
            uv = apply_homogeneous(np.linalg.inv(item.view.original_to_model_px), uv)
            error = np.linalg.norm(uv-target,axis=1)
            errors[item.view.slot] = float(np.sqrt(np.mean(error**2))) if np.all(depth>0) else float("inf")
        return errors

    def residual(flat):
        delta = np.zeros_like(original, dtype=np.float64)
        delta[ids] = flat.reshape(-1,3)
        proposed = original+delta
        points = landmarks(proposed)
        parts = []
        # The left 45-degree image is held out from optimization.
        for item, target in observations:
            if item.view.slot == "left_45":
                continue
            uv, _ = project_world(points,item.view.camera_k,item.head_to_camera)
            uv = apply_homogeneous(np.linalg.inv(item.view.original_to_model_px),uv)
            parts.append(((uv-target)/3.0).ravel())
        parts.extend([(delta[ids]/.0015).ravel(), ((delta[edges[:,0]]-delta[edges[:,1]])/.0008).ravel(),
                      ((anatomy.evaluate(proposed)-anchor)/.0005).ravel()])
        return np.concatenate(parts)

    before = photo_errors(original)
    bounds = np.repeat(.003*np.sqrt(weights[ids]),3)
    # Use a float64 finite difference step: the photo-coordinate conversion
    # returns float32, whose rounding otherwise hides small derivative steps.
    solution = least_squares(residual, np.zeros(len(ids)*3), bounds=(-bounds,bounds),
                              diff_step=1e-3, max_nfev=20, loss="soft_l1", f_scale=1.0,
                              jac="3-point")
    proposed = original.copy()
    proposed[ids] += solution.x.reshape(-1,3).astype(np.float32)
    before_metrics = landmark_metrics(model, fit, original)
    report.update(before_photo_rmse_original_px=before, source_landmarks=list(NOSE_IDS),
                  held_out_view="left_45", solver_success=bool(solution.success))
    gate = MeshQualityGate(model)
    attempts=[]
    for factor in (1.0,.5,.25):
        candidate=np.asarray(original+factor*(proposed-original),np.float32)
        after=photo_errors(candidate)
        quality=gate.inspect(original,candidate,local=True)
        global_quality=gate.inspect(model.template,candidate,local=False)
        metrics=landmark_metrics(model,fit,candidate)
        photo_ok=all(np.isfinite(after[s]) and after[s]<=before[s]+1e-5 for s in before)
        improvement=sum(before.values())-sum(after.values())
        anchors_ok=all(metrics[k] is not None and metrics[k]<=v+.05 for k,v in before_metrics.items() if v is not None)
        attempts.append({"factor":factor,"photo_errors":after,"photo_non_regression":photo_ok,
                         "anchor_non_regression":anchors_ok,"local_quality":quality["passed"],
                         "global_quality":global_quality["passed"]})
        if not (photo_ok and improvement>.03*sum(before.values()) and anchors_ok and quality["passed"] and global_quality["passed"]):
            continue
        recovered,recovery = recover_profile_views(model,fit,original,bundle)
        canonical=canonical_bundle(recovered)
        frame=face_frame(canonical.views[0])
        dense,_=_subdivide(original,model.faces)
        contexts={} if frame is None else _profile_contexts(canonical,dense,frame,segment)
        if len(contexts)!=2:
            report["reason"]="independent_bilateral_profile_validation_unavailable"
            continue
        before_profile=_profile_errors(dense,contexts)
        dense_after,_=_subdivide(candidate,model.faces)
        after_profile=_profile_errors(dense_after,contexts,before_profile)
        profiles_ok=all(np.isfinite(after_profile[s][k]) and after_profile[s][k]<=before_profile[s][k]+1e-6
                        for s in contexts for k in ("mean_pct","p95_pct"))
        attempts[-1]["bilateral_profiles_non_regressing"]=profiles_ok
        if profiles_ok:
            report.update(applied=True,reason="held_out_photo_and_bilateral_profile_improvement",
                          after_photo_rmse_original_px=after,factor=factor,
                          max_displacement_nominal_mm=float(np.linalg.norm(candidate-original,axis=1).max()*1000))
            report["attempts"]=attempts
            return candidate,report
    report.setdefault("reason","no_candidate_passed_all_photo_and_geometry_guards")
    report["attempts"]=attempts
    return original,report
