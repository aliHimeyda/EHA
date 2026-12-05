"""Orijinal fotoğrafta yüz bulma, 7 sözleşme noktası, yüz konturu, yaw ve netlik."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

# MediaPipe Face Mesh (478 nokta) indeksleri. Sağ/sol kişinin kendi anatomik tarafıdır.
# Sözleşme sırası: nose_tip, eye_outer_right, eye_outer_left, mouth_corner_right,
# mouth_corner_left, alar_base_right, alar_base_left.
# Not: alar_base için 64/294 seçildi; sözleşme 8. bölüm testi #2 ile görsel doğrulanmalı.
CONTRACT_LANDMARK_MESH_IDS: tuple[int, ...] = (1, 33, 263, 61, 291, 64, 294)
FLAME_LANDMARK_MESH_IDS: tuple[int, ...] = (4, 33, 263, 61, 291, 98, 327)

# Face Mesh yüz ovali (FACEMESH_FACE_OVAL) sıralı kapalı kontur.
FACE_OVAL_MESH_IDS: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

_EYE_OUTER_RIGHT, _EYE_OUTER_LEFT = 33, 263
# Sözleşme sırasında sağ↔sol karşılığı (aynalanmış tespitte kullanılır).
MIRROR_LANDMARK_ORDER: tuple[int, ...] = (0, 2, 1, 4, 3, 6, 5)


@dataclass(frozen=True)
class FaceAnalysis:
    """Orijinal (yönü düzeltilmiş) piksel uzayındaki yüz bilgisi."""

    mesh_px: np.ndarray  # float32[478,3]; x,y piksel, z yaklaşık piksel ölçeğinde (küçük = kameraya yakın)
    landmarks_px: np.ndarray  # float32[7,2]; sözleşme sırası, orijinal piksel
    face_oval_px: np.ndarray  # float32[36,2]
    bbox_xyxy: np.ndarray  # float32[4]
    yaw_deg: float  # pozitif: kişi başını kendi sağına döndürmüş
    sharpness: float  # yüz bölgesinde Laplacian varyansı (256 px genişliğe normalize)
    num_faces: int
    # "mesh": MediaPipe yüz ağı. "segmentation": profil yedeği; 7 nokta ve oval yok, yaw ±90 nominal.
    source: str = "mesh"
    flame_landmarks_px: np.ndarray | None = None


class FaceAnalyzer(Protocol):
    def analyze(self, rgb: np.ndarray) -> FaceAnalysis | None: ...


def estimate_yaw_deg(mesh_px: np.ndarray) -> float:
    """Göz dış köşeleri arasındaki 3B vektörden yaw tahmini.

    Kişi başını kendi sağına çevirdiğinde sol gözü kameraya yaklaşır (z küçülür).
    Aynalanmamış fotoğrafta kişinin sağ gözü görüntünün solundadır, yani dx > 0.
    """
    right_eye = mesh_px[_EYE_OUTER_RIGHT]
    left_eye = mesh_px[_EYE_OUTER_LEFT]
    dx = float(left_eye[0] - right_eye[0])
    dz = float(left_eye[2] - right_eye[2])
    return float(np.degrees(np.arctan2(-dz, dx)))


def face_sharpness(rgb: np.ndarray, bbox_xyxy: np.ndarray) -> float:
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = bbox_xyxy
    x0, y0 = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
    x1, y1 = min(int(np.ceil(x1)), width), min(int(np.ceil(y1)), height)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    gray = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    if gray.shape[1] > 256:  # yalnız küçült: büyütme bulanıklık katıp varyansı yapay düşürür
        scale = 256.0 / gray.shape[1]
        gray = cv2.resize(gray, (256, max(8, int(round(gray.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_profile_fit_consistent(face: FaceAnalysis, min_yaw_deg: float = 50.0, min_offset: float = 0.15) -> bool:
    """Büyük yaw'da burun ucu yüz kutusunun baktığı kenarına yakın olmalı.

    Pozitif yaw (kişinin sağına dönüş) → burun görüntünün soluna kayar → offset negatif.
    Profil yanlış oturmuş ağlarda burun kutu ortasında kalır; böyle sonuç atılır.
    """
    if abs(face.yaw_deg) < min_yaw_deg:
        return True
    x0, _, x1, _ = face.bbox_xyxy
    offset = (float(face.landmarks_px[0, 0]) - 0.5 * (x0 + x1)) / max(float(x1 - x0), 1.0)
    return offset <= -min_offset if face.yaw_deg > 0 else offset >= min_offset


FACE_SKIN, HAIR, ACCESSORIES = 3, 1, 5


def profile_from_segmentation(rgb: np.ndarray, categories: np.ndarray) -> FaceAnalysis | None:
    """Profil yedeği: yüz cildi + saç bölgesinden kırpma kutusu ve bakış yönü.

    Yüz cildi saçın görüntüde solundaysa kişi başını kendi sağına çevirmiştir (aynalanmamış foto).
    """
    height, width = rgb.shape[:2]
    if categories.shape != (height, width):
        categories = cv2.resize(categories, (width, height), interpolation=cv2.INTER_NEAREST)
    face = (categories == FACE_SKIN).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(face)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    face = labels == largest
    if face.mean() < 0.005:
        return None
    hair = categories == HAIR
    head = face | hair
    fy, fx = np.nonzero(face)
    hy, hx = np.nonzero(head)
    head_width = float(hx.max() - hx.min() + 1)
    offset = (fx.mean() - hx.mean()) / head_width if hair.any() else 0.0
    if abs(offset) < 0.05:
        return None
    bbox = np.array([hx.min(), fy.min(), hx.max(), fy.max()], dtype=np.float32)
    return FaceAnalysis(
        mesh_px=np.zeros((478, 3), np.float32),
        landmarks_px=np.zeros((7, 2), np.float32),
        face_oval_px=np.zeros((0, 2), np.float32),
        bbox_xyxy=bbox,
        yaw_deg=90.0 if offset < 0 else -90.0,
        sharpness=face_sharpness(rgb, np.array([fx.min(), fy.min(), fx.max(), fy.max()], np.float32)),
        num_faces=1,
        source="segmentation",
    )


class HeadSegmenter(Protocol):
    def segment_head(self, rgb: np.ndarray) -> np.ndarray: ...

    def segment_categories(self, rgb: np.ndarray) -> np.ndarray: ...


# Selfie multiclass kategorileri: 0 arka plan, 1 saç, 2 vücut cildi, 3 yüz cildi, 4 kıyafet, 5 aksesuar.
# Baş dönerken omuz ve kıyafet sabit kalır; bu yüzden yalnız başa ait sınıflar tutulur.
HEAD_CATEGORIES = (1, 3, 5)


class MediaPipeHeadSegmenter:
    """Kırpılmış model girdisinde baş maskesi (saç + yüz cildi + aksesuar)."""

    def __init__(self, model_path: Path, dilate_px: int = 6) -> None:
        import mediapipe as mp

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"selfie_multiclass_256x256.tflite bulunamadı: {model_path}. "
                "scripts/download_mediapipe_models.py ile indirin."
            )
        self._mp = mp
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_category_mask=True,
            output_confidence_masks=False,
        )
        self._segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)
        self._kernel = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
            if dilate_px > 0 else None
        )
        self._lock = threading.Lock()

    def close(self) -> None:
        self._segmenter.close()

    def segment_categories(self, rgb: np.ndarray) -> np.ndarray:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self._lock:
            result = self._segmenter.segment(image)
            categories = np.array(result.category_mask.numpy_view(), copy=True)
        if categories.ndim == 3:
            categories = categories[..., 0]
        return categories.astype(np.uint8)

    def segment_head(self, rgb: np.ndarray) -> np.ndarray:
        mask = np.isin(self.segment_categories(rgb), HEAD_CATEGORIES).astype(np.uint8)
        if self._kernel is not None:
            mask = cv2.dilate(mask, self._kernel)
        return mask.astype(bool)


class MediaPipeFaceAnalyzer:
    """MediaPipe Face Landmarker (Tasks API) ile yüz analizi. Model sunucu açılışında yüklenir."""

    def __init__(self, model_path: Path, max_faces: int = 2) -> None:
        import mediapipe as mp

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"face_landmarker.task bulunamadı: {model_path}. "
                "scripts/download_mediapipe_models.py ile indirin."
            )
        self._mp = mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._lock = threading.Lock()

    def close(self) -> None:
        self._landmarker.close()

    def _detect(self, rgb: np.ndarray) -> tuple[np.ndarray, int] | None:
        height, width = rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self._lock:
            result = self._landmarker.detect(image)
        faces = result.face_landmarks or []
        if not faces:
            return None
        meshes = [
            np.array([[lm.x * width, lm.y * height, lm.z * width] for lm in face], dtype=np.float32)
            for face in faces
        ]
        # Birden çok yüz varsa en büyüğünü al.
        areas = [np.ptp(m[:, 0]) * np.ptp(m[:, 1]) for m in meshes]
        return meshes[int(np.argmax(areas))], len(meshes)

    def analyze(self, rgb: np.ndarray) -> FaceAnalysis | None:
        # Dedektör tam profilde bir yönü kaçırabiliyor ya da ağı yanlış oturtabiliyor;
        # önce doğrudan, sonra aynalanmış görüntü denenir ve tutarsız sonuç atılır.
        for mirrored in (False, True):
            image = np.ascontiguousarray(rgb[:, ::-1]) if mirrored else rgb
            detected = self._detect(image)
            if detected is None:
                continue
            analysis = self._build(rgb, detected, mirrored)
            if is_profile_fit_consistent(analysis):
                return analysis
        return None

    def _build(self, rgb: np.ndarray, detected: tuple[np.ndarray, int], mirrored: bool) -> FaceAnalysis:
        mesh, num_faces = detected

        landmark_ids = list(CONTRACT_LANDMARK_MESH_IDS)
        flame_ids = list(FLAME_LANDMARK_MESH_IDS)
        yaw = estimate_yaw_deg(mesh)
        if mirrored:
            # Koordinatları geri çevir. Aynada kişinin sağı solu olur: sağ/sol çiftlerini değiştir, yaw'ı ters çevir.
            mesh = mesh.copy()
            mesh[:, 0] = (rgb.shape[1] - 1) - mesh[:, 0]
            landmark_ids = [landmark_ids[i] for i in MIRROR_LANDMARK_ORDER]
            flame_ids = [flame_ids[i] for i in MIRROR_LANDMARK_ORDER]
            yaw = -yaw

        bbox = np.array(
            [mesh[:, 0].min(), mesh[:, 1].min(), mesh[:, 0].max(), mesh[:, 1].max()], dtype=np.float32
        )
        return FaceAnalysis(
            mesh_px=mesh,
            landmarks_px=mesh[landmark_ids, :2].astype(np.float32),
            flame_landmarks_px=mesh[flame_ids, :2].astype(np.float32),
            face_oval_px=mesh[list(FACE_OVAL_MESH_IDS), :2].astype(np.float32),
            bbox_xyxy=bbox,
            yaw_deg=yaw,
            sharpness=face_sharpness(rgb, bbox),
            num_faces=num_faces,
        )
