"""Arayüzün çalıştırdığı tek iş: bir fotoğraf klasörünü bir sürümle işler, görüntüleyiciyi yazar.

Dalda tüm sürümler aynı kodla çalışır; sürüm yalnız hangi adımların açık olduğunu seçer.

Kullanım (repo kökünde): python tools/reconstruction/arayuz/run_job.py <sürüm> <foto_klasoru> <cikti_klasoru>
v5/v6: klasörde below fotoğrafı varsa onu da kullanır (diğer sürümler yok sayar). v6: fotoğraf silüetine zorlama. v7: ayrıntı geçişi yok (çift katman yapıyordu), maviye daha sıkı zorlama, yüzey de itilir.
v8: v3 birleştirmesi aynen; yalnız burun profil fotoğraflarının hattına oturtulur. Alttan fotoğraf ayrı VGGT
çalıştırmasıyla alınır (ana 5 görünüm değişmez) ve yalnız burun deliği boşluklarını doldurur.
v9: v3 füzyonu ve yüzeyi tamamlandıktan sonra profil fotoğraflarıyla burun derinliğini yerel olarak düzeltir.
v10: sağ/sol profil ayrıntısı, alttan fotoğrafla burun tabanı ve yüzeyden nokta örnekleme.
v11: burun ucunu koruyan ortak profil düzeltmesi ve alttan fotoğrafın yerel dokusu.
v12: kulak çevresi temizliği ve baş açıklıklarının tamamlanması.
v13: açık çene altı, arka derinlik dengesi ve burun sırtı eğrisi.
v16: v15 yüzeyi; burun kökten burun altına iki profil hattına oturtulur (kök oyulur, sırt ve uç iki yönde,
burun-dudak arası yukarı/aşağı). Burun altı katlanmaları düzleştirilir, delikler alttan fotoğrafa göre aradaki
köprü korunarak oyulur, burundaki tek tük koyu benekler temizlenir.
v17: v16 ile aynı; yalnız burun altı alttan fotoğrafa göre yeniden kurulur (ağ sıklaştırılır, iki delik fotoğraftaki
biçimle ve birbirine yakın, derin çukur olarak; önden görülen yüzey v16 gibi kalır).
v17.2: v17 ile aynı adım; alttan fotoğrafın burun hizası yerel düzeltmesi kapalı, delikler fotoğraftaki tam boyutta.
v17.3: v17.2 + burun altı katlanmasız düz zar olarak gerilir, burun-dudak birleşimindeki çentik ve dudak çıkıntısı
yumuşatılır (v16 burun altı düzleştirmesi ve eski delik oyması yerine).
v20: v17.3 + burun altı yalnız uç önünde aşağı iner (kanat arkası sarkmaz), uç kavisi iki profile ışınsal oturur,
fotoğrafta koyu kalan delik alanı da oyulur.
Çıktı: <cikti_klasoru>/head_360.html ve result.json ({"ok": bool, "message": str, ...}).
"""

from __future__ import annotations

import json
import sys
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # repo kökü
# Dalda yalnız güncel kodla çalışan sürümler var (v1–v2, v4–v7 yerel yedek klasörlerinden çalışıyordu).
VERSIONS = ("v3", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v17.2", "v17.3", "v20")
SURFACE_VERSIONS = ("v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v17.2", "v17.3", "v20")
V16_FAMILY = ("v16", "v17", "v17.2", "v17.3", "v20")  # v17 = v16 + burun altı yeniden kurulumu
# v17.2: burun hizası düzeltmesi kapalı (5° döndürüyordu), delik fotoğraftaki tam alanda, ten boyaması sıkı sınırda
V17_2_NOSTRILS = {"nose_warp": False, "down_limit": -0.2, "front_limit": 0.9, "edge_softness": 0.03, "darken": 0.15}
V20_NOSTRILS = {"depth_ramp": 0.4, "dark_carve": True}  # koyu delik alanı da oyulur, kenarda erken tam derinlik
EXTRA_SLOTS = ("below",)  # üst ve arka kullanıcı isteğiyle kapalı (2026-12-05)
CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def main() -> int:
    version, photo_dir, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"version": version, "ok": False}
    started = time.time()
    try:
        if version not in VERSIONS:
            raise ValueError("Bu sürüm dalda bulunmuyor")
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "tools" / "reconstruction"))
        sys.path.insert(0, str(ROOT / "third_party" / "vggt-omega"))

        import numpy as np
        from PIL import Image

        from backend.contracts import CaptureSet, MediaFile, PipelineError
        from backend.reconstruction.config import ReconstructionConfig
        from backend.reconstruction.service import VggtOmegaService
        import make_head_viewer as viewer

        config = ReconstructionConfig()  # ağırlık ve model yolları: backend/README.md
        service = VggtOmegaService(config)
        capture = CaptureSet(str(uuid.uuid4()), viewer.find_photos(photo_dir))
        extra = {}
        if version in ("v5", "v6", "v7", "v8", *SURFACE_VERSIONS):
            for path in photo_dir.iterdir():
                if path.stem in EXTRA_SLOTS and path.suffix.lower() in CONTENT_TYPES:
                    extra[path.stem] = MediaFile(path.read_bytes(), CONTENT_TYPES[path.suffix.lower()])
        below = None
        try:
            if len(sys.argv) > 5 and sys.argv[4] == '--reuse':
                import pickle
                from backend.reconstruction.image_io import decode_photo
                cached = Path(sys.argv[5])
                with (cached/'vggt_bundle.pkl').open('rb') as stream:
                    bundle = pickle.load(stream)
                for view in bundle.views:
                    if view.slot not in capture.photos or not np.array_equal(
                            decode_photo(capture.photos[view.slot], view.slot), view.original_rgb):
                        raise ValueError('Cached inference does not match supplied photos')
                images = np.load(cached/'model_images.npy')
                result['inference_reused_from'] = str(cached)
            elif version == "v8":
                bundle = service.reconstruct(capture)
                images = service.last_model_images.copy()
                if "below" in extra:
                    ext = service.reconstruct_extended(capture, {"below": extra["below"]})
                    below = (ext.views[-1], service.last_model_images[-1])
            else:
                bundle = (service.reconstruct_extended(capture, extra)
                          if extra and version in ("v5", "v6", "v7") else service.reconstruct(capture))
                images = service.last_model_images
        except PipelineError as error:
            result.update(message=error.message, code=error.code, field=error.field)
            return 1
        rid = bundle.reconstruction_id
        import pickle
        with (out_dir / "vggt_bundle.pkl").open("wb") as stream:
            pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
        np.save(out_dir / "model_images.npy", images)

        if version == 'v20':
            from backend.reconstruction.v20 import build_v20_surface
            from backend.reconstruction.image_io import decode_photo
            from backend.reconstruction.fusion import sample_surface
            import trimesh
            base_rgb = decode_photo(extra['below'], 'below') if 'below' in extra else None
            fused = build_v20_surface(bundle, images, service._segmenter.segment_categories,
                                      service._faces.analyze, base_rgb=base_rgb)
            result.update(fused.stats)
            vertices, mesh_faces, mesh_colors = fused.mesh_vertices, fused.mesh_faces, fused.mesh_colors
            to_viewer = viewer.viewer_transform(bundle, fused.points)
            positions, colors, view_ids = sample_surface(vertices, mesh_faces, mesh_colors, fused.points,
                                                        fused.view_ids, 320_000)
            np.savez_compressed(out_dir/'surface_world.npz', vertices=vertices, faces=mesh_faces, colors=mesh_colors)
            exported = trimesh.Trimesh(vertices, mesh_faces, vertex_colors=mesh_colors, process=False)
            (out_dir/'vggt_surface.glb').write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(exported), include_normals=True))
            viewer.write_html(out_dir/'head_360.html', rid, to_viewer(positions), colors, view_ids,
                              [v.slot for v in bundle.views], (to_viewer(vertices), mesh_faces, mesh_colors), version)
        elif version in ("v1", "v2"):
            positions, colors, view_ids = viewer.collect_points(bundle, images, 20.0, 500_000)
            slots = [v.slot for v in bundle.views]
            viewer.write_html(out_dir / "head_360.html", rid, positions, colors, view_ids, slots)
        else:
            from backend.reconstruction.fusion import FusionConfig, fuse_head

            kwargs = {}
            if version == "v7":
                kwargs = {"segment_categories": service._segmenter.segment_categories}
            if version == "v8":
                kwargs = {"segment_categories": service._segmenter.segment_categories, "below": below}
            if version in ("v4", "v5", "v6"):
                detail = service.reconstruct_face_detail(capture, bundle)
                kwargs = {"segment_categories": service._segmenter.segment_categories,
                          "detail": detail[:2] if detail is not None else None}
                result["face_detail"] = service.last_diagnostics.face_detail
            cfg = FusionConfig()
            if version == "v6":
                cfg = FusionConfig(silhouette_fit=True, below_nostril_only=True)
            elif version == "v7":
                from backend.reconstruction.silhouette_fit import V7
                cfg = FusionConfig(silhouette_fit=True, below_nostril_only=True, silhouette=V7)
            elif version == "v8":
                from backend.reconstruction.silhouette_fit import V8
                cfg = FusionConfig(nose_snap=True, below_fill_only=True, silhouette=V8)
            fused = fuse_head(bundle, images, cfg, **kwargs)
            if version in ("v12", "v13", "v14", "v15", *V16_FAMILY):
                from backend.reconstruction.head_surface import complete_head

                fused = complete_head(fused, bundle, clean_topology=False, open_base=version in ("v13", "v14", "v15", *V16_FAMILY),
                                      nasal_cleanup=version in ("v14", "v15", *V16_FAMILY),
                                      scalp_segmenter=(service._segmenter.segment_categories
                                                       if version in ("v15", *V16_FAMILY) else None))
                result["head_completion"] = fused.stats["head_completion"]
            if version in ("v6", "v7", "v8"):
                result["silhouette_fit"] = {k: fused.stats.get(k) for k in
                                            ("camera_fit", "carve", "push_out", "push_out_mesh", "below")}
            to_viewer = viewer.viewer_transform(bundle, fused.points)
            positions, vertices = fused.points, fused.mesh_vertices
            mesh_colors, colors, view_ids = fused.mesh_colors, fused.colors, fused.view_ids
            mesh_faces = fused.mesh_faces
            nose_focus = None
            if version in ("v9", *SURFACE_VERSIONS):
                from backend.reconstruction.nose_relief import refine_nose

                positions, vertices, result["nose_relief"] = refine_nose(
                    fused, bundle, service._segmenter.segment_categories,
                    detail=version == "v10", bridge_only=version in ("v11", "v12"),
                    dorsal_shape=version in ("v13", "v14", "v15"), profile_fit=version in V16_FAMILY, flatten=version not in ("v17.3", "v20"),
                    tip_round=version == "v20",
                )
            if version in SURFACE_VERSIONS and vertices is not None and len(fused.mesh_faces):
                from backend.reconstruction.fusion import sample_surface
                from backend.reconstruction.image_io import decode_photo
                from backend.reconstruction.nose_silhouette import face_frame
                from backend.reconstruction.nose_underside import blend_under_nose_texture, center_tip, shape_nostrils

                front = bundle.views[0]
                frame = face_frame(front)
                if frame is not None and np.isfinite(frame.rot).all() and frame.interocular > 0:
                    if version == "v10":
                        vertices, result["nose_center"] = center_tip(vertices, frame, front)
                    if version == "v14":
                        from backend.reconstruction.nose_surface import shape_alae

                        vertices, result["alar_relief"] = shape_alae(vertices, front, frame)
                    nose_focus = to_viewer(frame.to_world(frame.tip[None]))[0].tolist()
                    if version in V16_FAMILY:
                        from backend.reconstruction.nose_underside import clean_nose_specks

                        mesh_colors, result["nose_specks"] = clean_nose_specks(vertices, fused.mesh_faces,
                                                                               mesh_colors, frame)
                    if "below" in extra:
                        try:
                            underside = decode_photo(extra["below"], "below")
                        except PipelineError as error:
                            result["nostrils"] = {"applied": False, "reason": error.message}
                        else:
                            photo_context = (front, service._faces.analyze(front.original_rgb),
                                             underside, service._faces.analyze(underside), frame)
                            if version in ("v16", "v17", "v17.2"):
                                from backend.reconstruction.nose_underside import carve_nostrils

                                vertices, result["nostril_carve"] = carve_nostrils(
                                    vertices, fused.mesh_faces, *photo_context)
                            if version == "v20":
                                from backend.reconstruction.nasal_quality import guarded_nostrils
                                vertices, mesh_faces, mesh_colors, result["nostrils"] = guarded_nostrils(
                                    vertices, mesh_faces, mesh_colors, *photo_context,
                                    guard_views=tuple(v for v in bundle.views if v.slot in ('front', 'right_45', 'left_45')))
                                result["nostril_rebuild"] = result["nostrils"]
                            elif version != "v10":
                                mesh_colors, result["nostrils"] = blend_under_nose_texture(
                                    vertices, fused.mesh_faces, mesh_colors, *photo_context,
                                    limit_dark=version in ("v15", *V16_FAMILY), strict_dark=version in V16_FAMILY,
                                )
                                if version in ("v17", "v17.2", "v17.3", "v20"):
                                    from backend.reconstruction.nose_underside import rebuild_nostrils

                                    vertices, mesh_faces, mesh_colors, result["nostril_rebuild"] = rebuild_nostrils(
                                        vertices, mesh_faces, mesh_colors, *photo_context,
                                        **({"guard_views": (front,)} if version == "v17" else V17_2_NOSTRILS if version == "v17.2" else {**V17_2_NOSTRILS, "guard_views": (front,)}
                                           if version == "v17.3" else {**V17_2_NOSTRILS, "guard_views": (front,), **V20_NOSTRILS}))
                            else:
                                vertices, mesh_colors, result["nostrils"] = shape_nostrils(
                                    vertices, fused.mesh_faces, mesh_colors, *photo_context,
                                )
                positions, colors, view_ids = sample_surface(vertices, mesh_faces, mesh_colors, fused.points,
                                                              fused.view_ids, max(len(fused.points), 320_000))
                result["point_source"] = "mesh"
            mesh = None
            if vertices is not None and len(mesh_faces):
                mesh = (to_viewer(vertices), mesh_faces, mesh_colors)
                # Preserve the exact selected version's surface before any FLAME
                # completion; nostril rebuilding may change topology.
                import trimesh
                np.savez_compressed(out_dir / "surface_world.npz", vertices=vertices,
                                    faces=mesh_faces, colors=mesh_colors)
                exported = trimesh.Trimesh(vertices, mesh_faces, vertex_colors=mesh_colors, process=False)
                (out_dir / "vggt_surface.glb").write_bytes(trimesh.exchange.gltf.export_glb(
                    trimesh.Scene(exported), include_normals=True))
            slots = fused.stats.get("view_slots", [v.slot for v in bundle.views])
            viewer_options = {"nose_focus": nose_focus} if version in SURFACE_VERSIONS else {}
            viewer.write_html(out_dir / "head_360.html", rid, to_viewer(positions), colors,
                              view_ids, slots, mesh, version, **viewer_options)
            result["nose_silhouette"] = fused.stats.get("nose_silhouette")
        Image.fromarray(np.concatenate(list(images), axis=1)).save(out_dir / "model_inputs.jpg")
        message = "Tamamlandı"
        relief = result.get("nose_relief")
        if version == "v9" and relief and not relief["applied"]:
            message = relief.get("reason", "Burun düzeltmesi uygulanmadı") + ". v3 yüzeyi gösteriliyor."
        if version in SURFACE_VERSIONS:
            notes = []
            if relief is not None and not relief["applied"]:
                notes.append(relief.get("reason", "Profil düzeltmesi uygulanmadı"))
            if "below" in extra and not result.get("nostrils", {}).get("applied"):
                notes.append(result.get("nostrils", {}).get("reason", "Alttan fotoğraf düzeltmesi uygulanmadı"))
            completion = result.get("head_completion")
            if completion and not completion["applied"]:
                notes.append(completion["reason"])
            if notes:
                message = " · ".join(notes)
        result.update(ok=True, message=message, views=[v.slot for v in bundle.views])
        return 0
    except Exception as error:  # arayüze okunur hata dönsün
        result.update(message=f"Beklenmeyen hata: {error}", trace=traceback.format_exc()[-3000:])
        return 1
    finally:
        result["seconds"] = round(time.time() - started, 1)
        (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                                             encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
