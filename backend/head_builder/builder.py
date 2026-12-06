from dataclasses import dataclass, replace
import time

from backend.contracts import (
    VggtBundle,
    PipelineError
)

from .config import HeadBuilderConfig
from .validation import validate_bundle
from .flame_model import FlameModel
from .fitting import FlameFitter
from .nose_refinement import NoseRefiner
from .mesh_quality import MeshQualityGate
from .uv_rasterizer import UVRasterizer
from .texture import TextureBaker
from .glb_export import GLBExporter


@dataclass(frozen=True)
class HeadBuildResult:

    glb_bytes: bytes
    report: dict
    fit: object = None


class HeadBuilder:

    def __init__(
        self,
        config: HeadBuilderConfig,
        *,
        segment_categories=None,
    ):

        start = time.perf_counter()

        self.config = config
        self.segment_categories = segment_categories
        if config.v12_nose_enabled and segment_categories is None:
            raise ValueError("V12 nose refinement requires a category segmenter")

        self.model = FlameModel(config)

        self.fitter = FlameFitter(
            self.model
        )

        self.quality = MeshQualityGate(
            self.model
        )

        self.refiner = NoseRefiner(
            self.model
        )

        self.rasterizer = UVRasterizer(
            self.model
        )

        self.baker = TextureBaker(
            self.model,
            self.rasterizer
        )

        self.exporter = GLBExporter(
            self.model,
            self.rasterizer
        )

        self.initialization_seconds = (
            time.perf_counter() - start
        )

    def build_glb(
        self,
        bundle: VggtBundle
    ) -> bytes:

        return self.build_with_report(
            bundle
        ).glb_bytes

    def build_edit_proxy_with_report(self, bundle, surface=None):
        """Canonical editing reference, not a replacement for the V20 surface.

        Requires a real, checked front landmark alignment. The original FLAME
        template is used only as the hidden deformation reference. No dense shape
        optimizer, nose reshaping or photographic atlas is needed for that role.
        """
        import numpy as np
        from .observations import extract_landmark_observation
        from .robust_alignment import robust_similarity
        from .fitting import FittedView, FitResult
        started = time.perf_counter()
        validate_bundle(bundle)
        front = next(v for v in bundle.views if v.slot == 'front')
        observed = extract_landmark_observation(front)
        source = self.fitter.landmarks.evaluate(self.model.template)
        try:
            aligned = robust_similarity(source, observed.points_world, valid=observed.valid,
                threshold_m=.008, min_inliers=4)
        except ValueError as exc:
            raise PipelineError('INSUFFICIENT_GEOMETRY',
                'Ön fotoğrafın 3B yüz noktaları düzenleme referansına hizalanamadı.', 'front') from exc
        transform = aligned.transform
        vertices = np.asarray(self.model.template, np.float64)
        beta = np.zeros(self.config.shape_components)
        surface_report = {'applied': False, 'reason': 'no V20 surface given'}
        if surface is not None:
            # Fit FLAME shape to the person's V20 surface so the edit proxy hugs it.
            # Short, region-correct bindings let nose edits move only the nose detail.
            from .surface_fit import fit_shape_to_surface
            vertices, beta, transform, surface_report = fit_shape_to_surface(
                self.model.template, self.model.shapedirs, self.model.faces, transform,
                surface.mesh_vertices, surface.mesh_faces,
                shape_bound=self.config.shape_bound, nose_weight=self.config.nose_weight)
        vertices = np.ascontiguousarray(vertices, np.float32)
        view = FittedView(front, transform, transform.head_to_camera(front.world_to_camera),
            np.empty((0,3),np.float32), aligned.inliers)
        fit = FitResult(vertices, beta, (view,),
            {'method':'checked_front_landmark_reference','rmse_m':aligned.rmse_m,'surface_fit':surface_report})
        image = np.full((self.config.texture_resolution,self.config.texture_resolution,3),127,np.uint8)
        glb = self.exporter.export(vertices, image, bundle.reconstruction_id)
        shape = 'v20_surface_fitted' if surface_report.get('applied') else 'canonical_reference_only'
        return HeadBuildResult(glb, {'editing_proxy':True,'proxy_shape':shape,
            'display_shape_source':'V20','alignment_rmse_m':aligned.rmse_m,'surface_fit':surface_report,
            'build_seconds':time.perf_counter()-started}, fit)

    def build_with_report(
        self,
        bundle: VggtBundle
    ) -> HeadBuildResult:

        start = time.perf_counter()

        timings = {}

        stage = "validation"

        try:

            t = time.perf_counter()

            validation = validate_bundle(
                bundle
            )

            timings[stage] = (
                time.perf_counter() - t
            )

            stage = "flame_fitting"
            t = time.perf_counter()

            fit = self.fitter.fit(
                bundle
            )

            timings[stage] = (
                time.perf_counter() - t
            )

            stage = "global_quality"
            t = time.perf_counter()

            global_quality = (
                self.quality.inspect(
                    self.model.template,
                    fit.vertices,
                    local=False
                )
            )

            raw_global_quality = global_quality

            global_safe = self.quality.adaptive_safeguard(
                self.model.template, fit.vertices
            )

            if not global_safe.accepted:

                raise PipelineError(
                    "INSUFFICIENT_GEOMETRY",
                    "No safe personalized geometry found",
                    None
                )

            global_factor = (
                global_safe.refinement_factor
            )

            fit = self.fitter.realign_geometry(fit, global_safe.vertices, bundle)

            global_quality = (
                self.quality.inspect(
                    self.model.template,
                    fit.vertices,
                    local=False
                )
            )

            if not global_quality["passed"]:

                raise PipelineError(
                    "INSUFFICIENT_GEOMETRY",
                    "Safeguarded geometry failed final checks",
                    None
                )

            print(
                "GLOBAL QUALITY:",
                global_safe.report["status"]
            )

            print(
                "GLOBAL SAFEGUARD FACTOR:",
                global_factor
            )

            print(
                "GLOBAL QUALITY PASSED:",
                global_quality["passed"]
            )

            timings[stage] = (
                time.perf_counter() - t
            )

            stage = "nose_refinement"
            t = time.perf_counter()

            refinement = (
                self.refiner.refine(fit)
            )

            timings[stage] = (
                time.perf_counter() - t
            )

            stage = "local_quality"
            t = time.perf_counter()

            safe = self.quality.safeguard(
                fit.vertices,
                refinement.vertices,
                local=True
            )

            vertices = safe.vertices

            final_quality = (
                self.quality.inspect(
                    self.model.template,
                    vertices,
                    local=False
                )
            )

            if not final_quality["passed"]:

                vertices = fit.vertices

                final_quality = (
                    self.quality.inspect(
                        self.model.template,
                        vertices,
                        local=False
                    )
                )

                refinement_status = (
                    "global_quality_fallback"
                )

                refinement_factor = 0.0

            else:

                refinement_status = (
                    safe.report["status"]
                )

                refinement_factor = (
                    safe.refinement_factor
                )

            timings[stage] = (
                time.perf_counter() - t
            )

            v12_report = {"enabled": False, "applied": False}
            if self.config.v12_nose_enabled:
                stage = "v12_nose_refinement"
                t = time.perf_counter()
                from .v12_integration import refine_flame_nose
                vertices, v12_report = refine_flame_nose(
                    self.model, fit, vertices, self.segment_categories, source_bundle=bundle
                )
                timings[stage] = time.perf_counter() - t

            from .v12_integration import landmark_metrics
            final_geometry_metrics = landmark_metrics(self.model, fit, vertices)
            final_quality = self.quality.inspect(self.model.template, vertices, local=False)
            if not final_quality["passed"]:
                raise PipelineError("INSUFFICIENT_GEOMETRY", "Final geometry failed quality checks", None)

            stage = "texture_baking"
            t = time.perf_counter()

            texture = self.baker.bake(
                vertices,
                fit.views
            )

            timings[stage] = (
                time.perf_counter() - t
            )

            stage = "glb_export"
            t = time.perf_counter()

            glb_bytes = self.exporter.export(
                vertices,
                texture.image,
                bundle.reconstruction_id
            )

            if (
                not isinstance(glb_bytes, bytes)
                or glb_bytes[:4] != b"glTF"
            ):

                raise ValueError(
                    "Invalid GLB output"
                )

            timings[stage] = (
                time.perf_counter() - t
            )

            report = {

                "reconstruction_id":
                    bundle.reconstruction_id,

                "contract_version":
                    self.config.contract_version,

                "topology_id":
                    self.config.topology_id,

                "scale_source":
                    self.config.scale_source,

                "validation":
                    validation,

                "fitting":
                    fit.report,

                "raw_global_quality":
                    raw_global_quality,

                "global_safeguard":
                    global_safe.report,

                "global_safeguard_factor":
                    global_factor,

                "global_quality":
                    global_quality,

                "nose_refinement":
                    refinement.report,

                "v12_nose_refinement": v12_report,

                "final_geometry_metrics": final_geometry_metrics,

                "local_quality":
                    safe.report,

                "refinement_status":
                    refinement_status,

                "refinement_factor":
                    refinement_factor,

                "final_quality":
                    final_quality,

                "texture":
                    texture.report,

                "glb_bytes":
                    len(glb_bytes),

                "initialization_seconds":
                    self.initialization_seconds,

                "stage_seconds":
                    timings,

                "build_seconds":
                    time.perf_counter() - start
            }

            return HeadBuildResult(
                glb_bytes=glb_bytes,
                report=report,
                fit=fit,
            )

        except PipelineError:

            raise

        except Exception as exc:

            raise PipelineError(
                "BUILD_FAILED",
                f"HeadBuilder failed at {stage}: {exc}",
                None
            ) from exc
