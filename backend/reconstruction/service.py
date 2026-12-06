"""Emirhan'ın teslimi: ``VggtOmegaService.reconstruct(capture) -> VggtBundle``.

Akış (her görünüm için): dosya doğrula → EXIF düzelt → yüz bul → görünüm/netlik kontrolü →
yüz merkezli kırp → VGGT-Ω (tüm görünümler tek geçişte) → derinlikten ortak uzaya nokta →
geometri kontrolü → ``ViewObservation``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np

from backend.contracts import (
    PHOTO_SLOT_ORDER,
    REQUIRED_PHOTO_SLOTS,
    CaptureSet,
    MediaFile,
    PipelineError,
    VggtBundle,
    ViewObservation,
)
from backend.reconstruction import alignment, geometry, preprocess
from backend.reconstruction.config import ReconstructionConfig
from backend.reconstruction.face_analysis import (
    ACCESSORIES,
    FACE_SKIN,
    FaceAnalysis,
    FaceAnalyzer,
    HeadSegmenter,
    face_sharpness,
    profile_from_segmentation,
)
from backend.reconstruction.image_io import decode_photo
from backend.reconstruction.vggt_omega_runner import RawPrediction
from backend.reconstruction.yolo_pose import YoloPose, match_head

logger = logging.getLogger(__name__)

SLOT_LABELS_TR = {
    "front": "Ön",
    "right_45": "Sağ çapraz",
    "left_45": "Sol çapraz",
    "right_90": "Sağ profil",
    "left_90": "Sol profil",
    # v5 ek görünümler: sözleşmede yok, yalnız reconstruct_extended ile kullanılır
    "below": "Alttan",
}
# üstten ve arkadan görünümler kaldırıldı (2026-12-05): yüz bölgesine yanlış hizalı noktalar taşıyorlardı
EXTRA_SLOTS: tuple[str, ...] = ("below",)
_EXTRA_NOMINAL_YAW = {"below": 0.0}

# Sözleşme nokta sırasındaki tarafı: 0 orta, +1 kişinin sağı, -1 kişinin solu.
_LANDMARK_SIDE = np.array([0, 1, -1, 1, -1, 1, -1])
_IS_ALAR = np.array([False, False, False, False, False, True, True])


class PredictionRunner(Protocol):
    def predict(self, images_uint8: np.ndarray) -> RawPrediction: ...


@dataclass
class _PreparedView:
    slot: str
    original_rgb: np.ndarray
    face: FaceAnalysis
    original_to_model_px: np.ndarray
    model_rgb: np.ndarray
    face_mask: np.ndarray
    landmarks_px: np.ndarray
    landmark_valid: np.ndarray


@dataclass
class ReconstructionDiagnostics:
    """Son çağrının hata ayıklama bilgisi. Sözleşmenin parçası değildir."""

    reconstruction_id: str = ""
    model_hw: tuple[int, int] = (0, 0)
    per_view: dict[str, dict[str, Any]] = field(default_factory=dict)
    yolo: dict[str, dict[str, Any]] = field(default_factory=dict)
    inference_ms: float = 0.0
    peak_vram_gb: float = 0.0
    face_detail: dict[str, Any] | None = None  # v4 ayrıntı geçişi raporu


def expected_landmark_valid(yaw_deg: float, config: ReconstructionConfig) -> np.ndarray:
    """Baş dönünce uzak taraftaki noktalar örtülür. Pozitif yaw → kişinin sağ tarafı uzaklaşır."""
    hidden_side = 1 if yaw_deg > 0 else -1
    magnitude = abs(yaw_deg)
    valid = np.ones(7, dtype=bool)
    far = _LANDMARK_SIDE == hidden_side
    if magnitude > config.alar_occlusion_yaw_deg:
        valid &= ~(far & _IS_ALAR)
    if magnitude > config.side_occlusion_yaw_deg:
        valid &= ~far
    return valid


def check_view(slot: str, face: FaceAnalysis | None, config: ReconstructionConfig) -> FaceAnalysis:
    label = SLOT_LABELS_TR[slot]
    if face is None:
        hint = " Profil çekimde yüzün yandan net göründüğünden emin olun." if slot.endswith("_90") else ""
        raise PipelineError("FACE_NOT_FOUND", f"{label} fotoğrafta yüz bulunamadı.{hint}", slot)

    x0, y0, x1, y1 = face.bbox_xyxy
    if min(x1 - x0, y1 - y0) < config.min_face_size_px:
        raise PipelineError(
            "FACE_NOT_FOUND", f"{label} fotoğrafta yüz çok küçük. Kameraya yaklaşarak tekrar çekin.", slot
        )

    rule = config.view_rules[slot]
    yaw = face.yaw_deg
    if not (rule.min_yaw_deg <= yaw <= rule.max_yaw_deg):
        raise PipelineError("WRONG_VIEW", _wrong_view_message(slot, yaw, config), slot)

    if face.sharpness < config.min_face_sharpness:
        raise PipelineError("IMAGE_BLURRED", f"{label} fotoğraf bulanık. Lütfen sabit tutarak tekrar çekin.", slot)
    return face


def _wrong_view_message(slot: str, yaw: float, config: ReconstructionConfig) -> str:
    label = SLOT_LABELS_TR[slot]
    front = config.view_rules["front"]
    if front.min_yaw_deg <= yaw <= front.max_yaw_deg:
        return f"{label} fotoğraf önden çekilmiş görünüyor."
    turned_to = "sağına" if yaw > 0 else "soluna"
    if slot == "front":
        return f"Ön fotoğrafta baş {turned_to} dönük görünüyor. Kameraya düz bakarak tekrar çekin."
    expected = "sağına" if slot.startswith("right") else "soluna"
    if turned_to != expected:
        return (
            f"{label} fotoğrafta baş {turned_to} dönük görünüyor. "
            "Sağ/sol fotoğrafların yerini veya kamera aynalamasını kontrol edin."
        )
    if slot.endswith("_45"):
        return f"{label} fotoğrafta baş çok fazla dönmüş. Yaklaşık 45° dönerek tekrar çekin."
    return f"{label} fotoğrafta baş yeterince dönmemiş. Tam yandan çekin."


class VggtOmegaService:
    """Sözleşmedeki ``VggtService`` arayüzünün VGGT-Ω-1B-512 uygulaması.

    Modeller kurucuda bir kez yüklenir (sunucu açılışı). Ham NumPy dizileri HTTP'ye çıkmaz.
    """

    def __init__(
        self,
        config: ReconstructionConfig | None = None,
        *,
        face_analyzer: FaceAnalyzer | None = None,
        head_segmenter: HeadSegmenter | None = None,
        runner: PredictionRunner | None = None,
        flame_compatible_landmarks: bool = False,
        yolo: YoloPose | None = None,
    ) -> None:
        self.config = config or ReconstructionConfig()
        self._flame_compatible_landmarks = flame_compatible_landmarks
        if self.config.background_mode not in ("white", "keep"):
            raise ValueError(f"background_mode 'white' veya 'keep' olmalı: {self.config.background_mode!r}")
        if self.config.view_alignment not in ("sim3", "none"):
            raise ValueError(f"view_alignment 'sim3' veya 'none' olmalı: {self.config.view_alignment!r}")
        if face_analyzer is None:
            from backend.reconstruction.face_analysis import MediaPipeFaceAnalyzer

            face_analyzer = MediaPipeFaceAnalyzer(self.config.face_landmarker_path)
        if head_segmenter is None:
            from backend.reconstruction.face_analysis import MediaPipeHeadSegmenter

            head_segmenter = MediaPipeHeadSegmenter(
                self.config.head_segmenter_path, dilate_px=self.config.head_mask_dilate_px
            )
        # Segmentasyon iki işte kullanılır: arka planı beyazlatma ("white" kipinde) ve profil yedeği (her kipte).
        self._segmenter = head_segmenter
        self._yolo = yolo
        if runner is None:
            from backend.reconstruction.vggt_omega_runner import VggtOmegaRunner

            runner = VggtOmegaRunner(
                self.config.checkpoint_path,
                device=self.config.device,
                aggregator_weight_dtype=self.config.aggregator_weight_dtype,
            )
        self._faces = face_analyzer
        self._runner = runner
        self.model_hw = preprocess.model_input_shape(
            self.config.image_resolution, self.config.patch_size, self.config.crop_aspect_hw
        )
        self.last_diagnostics = ReconstructionDiagnostics()
        self.last_model_images: np.ndarray | None = None

    # ------------------------------------------------------------------ public
    def reconstruct(self, capture: CaptureSet) -> VggtBundle:
        return self._reconstruct(capture, {})

    def reconstruct_extended(self, capture: CaptureSet, extra_photos: dict[str, MediaFile]) -> VggtBundle:
        """v5: sözleşmedeki 5 fotoğrafa ek olarak alttan fotoğraf (``EXTRA_SLOTS``).

        Ek görünümler aynı VGGT çalıştırmasına girer (sözleşme görünümlerinden sonra, ön görünüm ilk sırada kalır).
        Yüz zorunlu değildir: yüz bulunamazsa yalnız baş segmentasyonu kullanılır. Dönen bundle sözleşme dışı
        alan adları içerir; ekibe giden ``reconstruct`` çıktısı bundan etkilenmez.
        """
        unknown = set(extra_photos) - set(EXTRA_SLOTS)
        if unknown:
            raise ValueError(f"Bilinmeyen ek fotoğraf alanı: {sorted(unknown)}")
        return self._reconstruct(capture, extra_photos)

    def _reconstruct(self, capture: CaptureSet, extra_photos: dict[str, MediaFile]) -> VggtBundle:
        diagnostics = ReconstructionDiagnostics(reconstruction_id=capture.reconstruction_id, model_hw=self.model_hw)
        self.last_diagnostics = diagnostics

        slots = self._validate_capture(capture)
        stage_started = time.perf_counter()
        logger.info('reconstruction %s: analyzing %d input photographs',capture.reconstruction_id,len(slots))
        analyses = [self._analyze_view(slot, capture) for slot in slots]
        analyses += [self._analyze_extra(slot, extra_photos[slot]) for slot in EXTRA_SLOTS if slot in extra_photos]
        boxes, model_hw, crop_mode = self._crop_boxes(analyses)
        diagnostics.model_hw = model_hw
        prepared = [self._prepare_view(a, box, model_hw, crop_mode, diagnostics) for a, box in zip(analyses, boxes)]
        logger.info('reconstruction %s: preprocessing %.2fs',capture.reconstruction_id,time.perf_counter()-stage_started)

        images = np.stack([view.model_rgb for view in prepared])
        self.last_model_images = images  # hata ayıklama ve görselleştirme için; sözleşmenin parçası değil
        stage_started = time.perf_counter()
        logger.info('reconstruction %s: VGGT inference starting',capture.reconstruction_id)
        raw = self._runner.predict(images)
        logger.info('reconstruction %s: VGGT inference wall %.2fs',capture.reconstruction_id,time.perf_counter()-stage_started)
        diagnostics.inference_ms = raw.inference_ms
        diagnostics.peak_vram_gb = raw.peak_vram_gb

        world_points = geometry.unproject_depth(raw.depth, raw.camera_k, raw.world_to_camera)
        self._check_geometry(prepared, raw, world_points, diagnostics)

        views = tuple(
            ViewObservation(
                slot=view.slot,  # type: ignore[arg-type]
                frame_time_ms=None,
                original_rgb=np.ascontiguousarray(view.original_rgb, dtype=np.uint8),
                original_to_model_px=np.ascontiguousarray(view.original_to_model_px, dtype=np.float32),
                face_mask=np.ascontiguousarray(view.face_mask, dtype=np.bool_),
                landmarks_px=np.ascontiguousarray(view.landmarks_px, dtype=np.float32),
                landmark_valid=np.ascontiguousarray(view.landmark_valid, dtype=np.bool_),
                camera_k=np.ascontiguousarray(raw.camera_k[i], dtype=np.float32),
                world_to_camera=np.ascontiguousarray(raw.world_to_camera[i], dtype=np.float32),
                world_points=np.ascontiguousarray(world_points[i], dtype=np.float32),
                point_confidence=np.ascontiguousarray(raw.depth_conf[i], dtype=np.float32),
            )
            for i, view in enumerate(prepared)
        )
        bundle = VggtBundle(reconstruction_id=capture.reconstruction_id, views=views)
        if self.config.view_alignment == "sim3":
            stage_started = time.perf_counter()
            report: dict[str, dict[str, Any]] = {}
            bundle = alignment.register_to_front(
                bundle,
                max_scale_change=self.config.alignment_max_scale_change,
                max_rotation_deg=self.config.alignment_max_rotation_deg,
                report=report,
            )
            for slot, info in report.items():
                diagnostics.per_view[slot]["alignment"] = info
            logger.info('reconstruction %s: view alignment %.2fs',capture.reconstruction_id,time.perf_counter()-stage_started)
        logger.info(
            "reconstruction %s: %d görünüm, %s, %.0f ms, tepe VRAM %.2f GB",
            capture.reconstruction_id, len(views), self.model_hw, raw.inference_ms, raw.peak_vram_gb,
        )
        if self._flame_compatible_landmarks:
            bundle = self._adapt_flame_landmarks(
                bundle, prepared, diagnostics
            )
        return bundle

    def reconstruct_face_detail(self, capture: CaptureSet, reference: VggtBundle):
        """v4: ön + 45° görünümleri yüz kutusundan dar kırpıp ikinci kez çalıştırır, ana ön kameraya oturtur.

        Dönüş (ayrıntı bundle'ı, model girdileri, rapor) ya da None (görünüm yok / oturma reddedildi).
        Sözleşmedeki ``reconstruct`` çıktısını değiştirmez; yalnız füzyon/görselleştirme içindir.
        """
        slots = [slot for slot in self.config.detail_face_crop_slots if slot in capture.photos]
        if "front" not in slots or len(slots) < 2:
            return None
        saved = (self.config, self.last_diagnostics, self.last_model_images)
        self.config = replace(self.config, detail_face_crop=True)
        try:
            detail = self.reconstruct(CaptureSet(capture.reconstruction_id, {s: capture.photos[s] for s in slots}))
            images, diag = self.last_model_images, self.last_diagnostics
        finally:
            self.config, self.last_diagnostics, self.last_model_images = saved
        fit = alignment.register_detail(reference.views[0], detail.views[0])
        if fit is None:
            return None
        s, R, t, report = fit
        report["inference_ms"] = round(diag.inference_ms)
        if report["rotation_deg"] > self.config.detail_max_rotation_deg:
            report["status"] = "rejected_rotation"
            self.last_diagnostics.face_detail = report
            return None
        report["status"] = "applied"
        self.last_diagnostics.face_detail = report
        views = tuple(alignment.apply_similarity(view, s, R, t) for view in detail.views)
        return VggtBundle(reconstruction_id=detail.reconstruction_id, views=views), images, report

    # ----------------------------------------------------------------- helpers

    def _adapt_flame_landmarks(
        self, bundle, prepared, diagnostics
    ) -> VggtBundle:

        prepared_by_slot = {
            item.slot: item for item in prepared
        }

        adapted = []

        for view in bundle.views:
            item = prepared_by_slot[view.slot]
            face = item.face

            if face.source == "segmentation":
                points = np.zeros((7, 2), dtype=np.float32)
                valid = np.zeros(7, dtype=bool)

            else:
                original = face.flame_landmarks_px

                if original is None:
                    raise PipelineError(
                        "BUILD_FAILED",
                        "FLAME landmark coordinates missing.",
                        view.slot,
                    )

                original = np.asarray(
                    original, dtype=np.float32
                )

                if original.shape != (7, 2):
                    raise PipelineError(
                        "BUILD_FAILED",
                        "Invalid FLAME landmark shape.",
                        view.slot,
                    )

                points = preprocess.apply_homogeneous(
                    view.original_to_model_px,
                    original,
                ).astype(np.float32)

                height, width = view.face_mask.shape

                inside = (
                    np.isfinite(points).all(axis=1)
                    & (points[:, 0] >= 0)
                    & (points[:, 0] <= width - 1)
                    & (points[:, 1] >= 0)
                    & (points[:, 1] <= height - 1)
                )

                valid = (
                    expected_landmark_valid(
                        face.yaw_deg, self.config
                    )
                    & inside
                )

                points[~valid] = 0.0

            adapted.append(
                replace(
                    view,
                    landmarks_px=np.ascontiguousarray(
                        points, dtype=np.float32
                    ),
                    landmark_valid=np.ascontiguousarray(
                        valid, dtype=np.bool_
                    ),
                )
            )

            diagnostics.per_view[view.slot][
                "flame_landmark_ids"
            ] = [4, 33, 263, 61, 291, 98, 327]

            diagnostics.per_view[view.slot][
                "flame_landmark_valid"
            ] = valid.tolist()

        return replace(bundle, views=tuple(adapted))

    def _validate_capture(self, capture: CaptureSet) -> list[str]:
        if capture.video is not None:
            raise PipelineError("UNSUPPORTED_INPUT", "Video yükleme bu sürümde desteklenmiyor.", "video")
        unknown = set(capture.photos) - set(PHOTO_SLOT_ORDER)
        if unknown:
            raise ValueError(f"Sözleşmede olmayan fotoğraf alanı: {sorted(unknown)}")
        for slot in REQUIRED_PHOTO_SLOTS:
            if slot not in capture.photos:
                raise PipelineError("MISSING_INPUT", f"{SLOT_LABELS_TR[slot]} fotoğraf eksik.", slot)
        return [slot for slot in PHOTO_SLOT_ORDER if slot in capture.photos]

    def _analyze_view(self, slot: str, capture: CaptureSet):
        rgb = decode_photo(capture.photos[slot], slot)  # type: ignore[index, arg-type]
        poses = self._yolo.predict(rgb) if self._yolo is not None else None
        categories = self._segmenter.segment_categories(rgb)
        analysis = self._faces.analyze(rgb)
        if analysis is None and slot.endswith("_90"):
            # Tam profilde yüz ağı güvenilir değil: baş segmentasyonundan kırp, noktaları geçersiz bırak.
            analysis = profile_from_segmentation(rgb, categories)
        face = check_view(slot, analysis, self.config)
        head_bbox = preprocess.head_bbox_from_categories(categories, rgb.shape[:2])
        if poses is not None:
            # YOLO26n Pose yalnız doğru baş bileşenini seçmeye yardım eder; geometri üretmez.
            points = match_head(poses, face.bbox_xyxy)
            guided = preprocess.head_bbox_from_categories(categories, rgb.shape[:2], head_points=points)
            self.last_diagnostics.yolo[slot] = {
                "points": points.tolist(), "used": guided is not None,
                "crop_changed": guided is not None and not np.array_equal(guided, head_bbox),
            }
            if guided is not None:
                head_bbox = guided
        return slot, rgb, face, head_bbox

    def _analyze_extra(self, slot: str, media: MediaFile):
        """Ek görünüm: yüz bulunursa yüz ağı, bulunamazsa yalnız baş segmentasyonu."""
        rgb = decode_photo(media, slot)  # type: ignore[arg-type]
        categories = self._segmenter.segment_categories(rgb)
        head_bbox = preprocess.head_bbox_from_categories(categories, rgb.shape[:2])
        face = self._faces.analyze(rgb)
        if face is None:
            if head_bbox is None:
                raise PipelineError("FACE_NOT_FOUND", f"{SLOT_LABELS_TR[slot]} fotoğrafta baş bulunamadı.",
                                    slot)  # type: ignore[arg-type]
            face = FaceAnalysis(
                mesh_px=np.zeros((478, 3), np.float32), landmarks_px=np.zeros((7, 2), np.float32),
                face_oval_px=np.zeros((0, 2), np.float32), bbox_xyxy=head_bbox.astype(np.float32),
                yaw_deg=_EXTRA_NOMINAL_YAW[slot], sharpness=face_sharpness(rgb, head_bbox), num_faces=0,
                source="segmentation",
            )
        return slot, rgb, face, head_bbox

    def _crop_boxes(self, analyses) -> tuple[list[preprocess.CropBox], tuple[int, int], str]:
        """Kırpma kipine göre görünüm başına kutu ve model girdi boyutu."""
        config = self.config
        sizes = {rgb.shape[:2] for _, rgb, _, _ in analyses}
        mode = config.crop_mode
        if mode in ("shared_center", "full") and len(sizes) != 1:
            logger.warning("crop_mode=%s farklı boyutlu fotoğraflarda kullanılamaz; 'head' kullanılıyor", mode)
            mode = "head"
        if mode == "full":
            height, width = sizes.pop()
            model_hw = preprocess.model_input_shape(config.image_resolution, config.patch_size, height / width)
            return [preprocess.CropBox(0, 0, width, height)] * len(analyses), model_hw, mode
        if mode == "shared_center":
            # Ana nokta görüntü merkezinde varsayılır (VGGT-Ω eğitimi gibi). Tüm başları kapsayan tek kutu.
            height, width = sizes.pop()
            cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
            half_w = half_h = 1.0
            for _, _, face, head_bbox in analyses:
                x0, y0, x1, y1 = head_bbox if head_bbox is not None else face.bbox_xyxy
                half_w = max(half_w, abs(x0 - cx), abs(x1 - cx))
                half_h = max(half_h, abs(y0 - cy), abs(y1 - cy))
            margin = config.shared_crop_margin
            crop_h = 2.0 * max(half_h, half_w * config.crop_aspect_hw) * margin
            crop_w = crop_h / config.crop_aspect_hw
            box = preprocess.CropBox(int(round(cx + 0.5 - crop_w / 2)), int(round(cy + 0.5 - crop_h / 2)),
                                     int(round(crop_w)), int(round(crop_h)))
            return [box] * len(analyses), self.model_hw, mode
        boxes = []
        for slot, _, face, head_bbox in analyses:
            if config.detail_face_crop and slot in config.detail_face_crop_slots and face.source == "mesh":
                # v4: burun ayrıntısı için yüz kutusundan dar kırpma (burun ~1.5 kat daha çok piksel)
                boxes.append(preprocess.face_crop_box(face.bbox_xyxy, config.crop_aspect_hw,
                                                      config.detail_face_crop_scale, config.crop_center_shift_up))
            elif head_bbox is not None:
                boxes.append(preprocess.head_crop_box(head_bbox, config.crop_aspect_hw, config.crop_head_scale))
            else:
                boxes.append(preprocess.face_crop_box(face.bbox_xyxy, config.crop_aspect_hw, config.crop_face_scale,
                                                      config.crop_center_shift_up))
        return boxes, self.model_hw, "head"

    def _prepare_view(self, analysis, box: preprocess.CropBox, model_hw: tuple[int, int], crop_mode: str,
                      diagnostics: ReconstructionDiagnostics) -> _PreparedView:
        config = self.config
        slot, rgb, face, head_bbox = analysis
        to_model = preprocess.crop_to_model_matrix(box, model_hw)
        model_rgb = preprocess.crop_and_resize(rgb, box, model_hw)

        content = preprocess.valid_content_mask(rgb.shape[:2], box, to_model, model_hw)
        categories = self._segmenter.segment_categories(model_rgb)
        face_skin = categories == FACE_SKIN
        if face.source == "segmentation":
            face_mask = face_skin.copy()
        else:
            oval_model = preprocess.apply_homogeneous(to_model, face.face_oval_px)
            face_mask = preprocess.polygon_mask(oval_model, model_hw)
            if self._flame_compatible_landmarks:
                # adaptive_face_mask_v1
                import cv2

                count, labels, stats, _ = (
                    cv2.connectedComponentsWithStats(
                        face_skin.astype(np.uint8),
                        connectivity=8,
                    )
                )

                for component_id in range(1, count):
                    component = labels == component_id

                    area = int(
                        stats[component_id, cv2.CC_STAT_AREA]
                    )

                    overlap = int(
                        np.count_nonzero(component & face_mask)
                    )

                    if area >= 25 and overlap >= max(
                        10, int(area * 0.05)
                    ):
                        face_mask |= component

            elif (
                config.profile_mask_from_segmentation
                and abs(face.yaw_deg)
                >= config.side_occlusion_yaw_deg
            ):
                face_mask |= face_skin
        accessory_in_face = face_mask & (categories == ACCESSORIES)
        accessory_fraction = float(accessory_in_face.sum()) / max(int(face_mask.sum()), 1)
        if config.exclude_accessories_from_face:
            face_mask &= ~accessory_in_face  # gözlük camı/çerçevesi yüz yüzeyi değildir
        face_mask &= content

        head_fraction = None
        if self.config.background_mode == "white":
            head_mask = self._segmenter.segment_head(model_rgb) | face_mask
            guide = diagnostics.yolo.get(slot)
            if guide and guide["used"]:
                points = preprocess.apply_homogeneous(to_model, np.asarray(guide["points"]))
                selected = preprocess.guided_head_mask(head_mask, points)
                if selected is not None:
                    selected |= face_mask
                    guide["mask_changed"] = not np.array_equal(selected, head_mask)
                    head_mask = selected
            head_fraction = round(float(head_mask.mean()), 4)
            model_rgb = model_rgb.copy()
            model_rgb[~head_mask] = preprocess.PAD_RGB

        landmarks_model = preprocess.apply_homogeneous(to_model, face.landmarks_px)
        model_h, model_w = model_hw
        inside = (
            (landmarks_model[:, 0] >= 0) & (landmarks_model[:, 0] <= model_w - 1)
            & (landmarks_model[:, 1] >= 0) & (landmarks_model[:, 1] <= model_h - 1)
        )
        landmark_valid = expected_landmark_valid(face.yaw_deg, config) & inside
        if face.source == "segmentation":
            landmark_valid[:] = False
        landmarks_model[~landmark_valid] = 0.0

        diagnostics.per_view[slot] = {
            "face_source": face.source,
            "original_hw": rgb.shape[:2],
            "yaw_deg": round(face.yaw_deg, 1),
            "sharpness": round(face.sharpness, 1),
            "num_faces": face.num_faces,
            "crop_box": (box.c0, box.r0, box.width, box.height),
            "crop_source": crop_mode if crop_mode != "head" else (
                "face_detail" if config.detail_face_crop and slot in config.detail_face_crop_slots and face.source == "mesh"
                else "head_segmentation" if head_bbox is not None else "face_bbox"),
            "face_mask_fraction": round(float(face_mask.mean()), 4),
            "accessory_fraction_in_face": round(accessory_fraction, 4),
            "head_mask_fraction": head_fraction,
            "landmark_valid": landmark_valid.tolist(),
        }
        return _PreparedView(slot, rgb, face, to_model, model_rgb, face_mask, landmarks_model, landmark_valid)

    def _check_geometry(self, prepared: list[_PreparedView], raw: RawPrediction, world_points: np.ndarray,
                        diagnostics: ReconstructionDiagnostics) -> None:
        config = self.config
        front_index = 0  # sıra sözleşmeyle sabit: ilk görünüm daima "front"
        for i, view in enumerate(prepared):
            stats = diagnostics.per_view[view.slot]
            label = SLOT_LABELS_TR[view.slot]
            mask = view.face_mask
            if view.slot in EXTRA_SLOTS:
                # ek görünümde yüz zorunlu değil (arkadan hiç yok): yalnız tanı bilgisi
                stats["camera_center"] = np.round(geometry.camera_center(raw.world_to_camera[i]), 4).tolist()
                stats["rotation_from_front_deg"] = round(geometry.relative_rotation_deg(
                    raw.world_to_camera[front_index], raw.world_to_camera[i]), 2)
                continue
            if mask.mean() < config.min_face_mask_fraction:
                raise PipelineError("INSUFFICIENT_GEOMETRY", f"{label} fotoğrafta yüz alanı çok küçük.", view.slot)
            finite = np.isfinite(world_points[i]).all(axis=-1) & (raw.depth[i] > 0) & np.isfinite(raw.depth_conf[i])
            finite_fraction = float(finite[mask].mean())
            conf_face = raw.depth_conf[i][mask & finite]
            stats["finite_face_fraction"] = round(finite_fraction, 4)
            stats["face_conf_median"] = round(float(np.median(conf_face)), 3) if conf_face.size else None
            stats["background_conf_median"] = round(float(np.median(raw.depth_conf[i][~mask])), 3)
            stats["camera_center"] = np.round(geometry.camera_center(raw.world_to_camera[i]), 4).tolist()
            if finite_fraction < config.min_finite_face_fraction:
                raise PipelineError(
                    "INSUFFICIENT_GEOMETRY", f"{label} fotoğrafta yüzün 3B şekli güvenilir çıkarılamadı.", view.slot
                )
            if i != front_index:
                angle = geometry.relative_rotation_deg(raw.world_to_camera[front_index], raw.world_to_camera[i])
                stats["rotation_from_front_deg"] = round(angle, 2)
                if angle < config.min_relative_rotation_deg:
                    raise PipelineError(
                        "INSUFFICIENT_GEOMETRY",
                        f"{label} fotoğraf ile ön fotoğraf arasında yeterli açı farkı bulunamadı.",
                        view.slot,  # type: ignore[arg-type]
                    )
