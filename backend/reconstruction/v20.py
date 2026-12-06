"""Shared V20 surface pipeline used by both the API and the experiment runner."""
from dataclasses import dataclass, replace
from typing import Any
import time
import logging
import numpy as np
from backend.contracts import VggtBundle
from .fusion import FusedHead, FusionConfig, fuse_head

SURFACE_VERSION = 'v20'
SURFACE_REVISION = 'v20.2-yolo-1'
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class V20Bundle(VggtBundle):
    flame_bundle: VggtBundle
    surface: FusedHead
    segment_categories: Any
    proxy_result: Any = None


def build_v20_surface(bundle, images, segment_categories, analyze_face, *, base_rgb=None):
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        logger.warning('threadpoolctl missing: CPU acceleration unavailable; install backend requirements')
        return _build_v20_surface(bundle,images,segment_categories,analyze_face,base_rgb=base_rgb)
    # These repeated N×3 camera projections are slower with large BLAS thread
    # pools. Limit only this serialized CPU stage, not CUDA inference.
    with threadpool_limits(limits=1,user_api='blas'):
        return _build_v20_surface(bundle,images,segment_categories,analyze_face,base_rgb=base_rgb)


def _build_v20_surface(bundle, images, segment_categories, analyze_face, *, base_rgb=None):
    from .head_surface import complete_head
    from .nose_relief import refine_nose
    from .nose_silhouette import face_frame
    from .nose_underside import clean_nose_specks
    from .nasal_quality import guarded_nostrils

    # Single-threaded Poisson avoids large run-to-run changes from scheduling.
    stage_seconds = {}
    started = time.perf_counter()
    fused = fuse_head(bundle, images, FusionConfig(poisson_threads=1))
    stage_seconds['fusion'] = time.perf_counter()-started
    started = time.perf_counter()
    # Match V20's completion policy. Rejecting the entire completed head for an
    # orientation defect discards useful observed coverage and changes its shape.
    fused = complete_head(fused, bundle, clean_topology=False, open_base=True,
                          nasal_cleanup=True, scalp_segmenter=segment_categories, poisson_threads=1)
    stage_seconds['completion'] = time.perf_counter()-started
    started = time.perf_counter()
    _, vertices, relief = refine_nose(fused, bundle, segment_categories,
        profile_fit=True, flatten=False, tip_round=True,
        # v20.1: the base membrane and lip band stop above the upper lip. v20.2: the underside edge follows the photo colour.
        lip_safe=True, precise_underside=True)
    stage_seconds['nose_profiles'] = time.perf_counter()-started
    started = time.perf_counter()
    faces, colors = fused.mesh_faces, fused.mesh_colors
    if vertices is None or faces is None or not len(faces):
        from backend.contracts import PipelineError
        raise PipelineError('INSUFFICIENT_GEOMETRY', 'V20 yüzeyi oluşturulamadı.')
    stats = {**fused.stats, 'surface_version': SURFACE_VERSION, 'surface_revision': SURFACE_REVISION,
             'nose_relief': relief, 'nostrils': {'applied': False, 'reason': 'no underside photograph'}}
    front = next(v for v in bundle.views if v.slot == 'front')
    frame = face_frame(front)
    if frame is not None:
        colors, stats['nose_specks'] = clean_nose_specks(vertices, faces, colors, frame)
        if base_rgb is not None:
            context = (front, analyze_face(front.original_rgb), base_rgb, analyze_face(base_rgb), frame)
            vertices, faces, colors, stats['nostrils'] = guarded_nostrils(vertices, faces, colors, *context,
                guard_views=tuple(v for v in bundle.views if v.slot in ('front', 'right_45', 'left_45')),
                guard_fallback=tuple(v for v in bundle.views if v.slot in ('right_90', 'left_90')))
    stats['nostril_rebuild'] = stats['nostrils']
    stage_seconds['nose_underside'] = time.perf_counter()-started
    stats['stage_seconds'] = stage_seconds
    logger.info('reconstruction %s V20 stages: %s',bundle.reconstruction_id,stage_seconds)
    stats['version'] = SURFACE_VERSION
    stats['ok'] = True
    if not np.isfinite(vertices).all():
        raise ValueError('V20 produced non-finite coordinates')
    return replace(fused, mesh_vertices=vertices, mesh_faces=faces, mesh_colors=colors, stats=stats)
