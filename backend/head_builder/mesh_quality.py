from dataclasses import dataclass

import numpy as np
import trimesh

from .flame_model import FlameModel


@dataclass(frozen=True)
class MeshQualityResult:

    vertices: np.ndarray
    accepted: bool
    refinement_factor: float
    report: dict


class MeshQualityGate:

    def __init__(self, model: FlameModel):

        self.model = model

        self.faces = model.faces.astype(np.int64)

        edges = np.concatenate([
            self.faces[:, [0, 1]],
            self.faces[:, [1, 2]],
            self.faces[:, [2, 0]]
        ])

        self.edges = np.unique(
            np.sort(edges, axis=1),
            axis=0
        )

    def edge_lengths(self, vertices):

        return np.linalg.norm(
            vertices[self.edges[:, 0]]
            - vertices[self.edges[:, 1]],
            axis=1
        )

    def face_vectors(self, vertices):

        triangles = vertices[self.faces]

        return np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0]
        )

    def inspect(
        self,
        reference,
        candidate,
        local=False
    ):

        reference = np.asarray(
            reference, dtype=np.float64
        )

        candidate = np.asarray(
            candidate, dtype=np.float64
        )

        expected = self.model.template.shape

        if (
            reference.shape != expected
            or candidate.shape != expected
        ):

            return {
                "passed": False,
                "reason": "Invalid vertex shape"
            }

        if not (
            np.isfinite(reference).all()
            and np.isfinite(candidate).all()
        ):

            return {
                "passed": False,
                "reason": "Non-finite vertices"
            }

        reference_edges = self.edge_lengths(
            reference
        )

        candidate_edges = self.edge_lengths(
            candidate
        )

        edge_ratio = (
            candidate_edges
            / np.maximum(reference_edges, 1e-12)
        )

        ref_cross = self.face_vectors(reference)

        new_cross = self.face_vectors(candidate)

        ref_norm = np.linalg.norm(
            ref_cross, axis=1
        )

        new_norm = np.linalg.norm(
            new_cross, axis=1
        )

        area_ratio = (
            new_norm
            / np.maximum(ref_norm, 1e-12)
        )

        cosine = np.sum(
            ref_cross * new_cross,
            axis=1
        ) / np.maximum(
            ref_norm * new_norm,
            1e-24
        )

        cosine = np.clip(
            cosine, -1.0, 1.0
        )

        displacement = np.linalg.norm(
            candidate - reference,
            axis=1
        )

        degenerate = int(
            np.sum(new_norm <= 2e-12)
        )

        reversed_faces = int(
            np.sum(cosine < 0)
        )

        if local:

            min_edge = 0.50
            max_edge = 2.00

            min_area = 0.20
            max_area = 4.00

            max_move = 0.004001

        else:

            min_edge = 0.25
            max_edge = 4.00

            min_area = 0.05
            max_area = 10.00

            max_move = 0.040

        abnormal_edges = int(np.sum(
            (edge_ratio < min_edge)
            | (edge_ratio > max_edge)
        ))

        abnormal_faces = int(np.sum(
            (area_ratio < min_area)
            | (area_ratio > max_area)
        ))

        mesh = trimesh.Trimesh(
            vertices=candidate,
            faces=self.faces,
            process=False
        )

        checks = {
            "finite_vertices": True,

            "vertex_count_preserved":
                len(candidate) == 5023,

            "face_count_preserved":
                len(self.faces) == 9976,

            "no_degenerate_faces":
                degenerate == 0,

            "no_reversed_face_normals":
                reversed_faces == 0,

            "edge_ratios_valid":
                abnormal_edges == 0,

            "area_ratios_valid":
                abnormal_faces == 0,

            "displacement_limit":
                displacement.max() <= max_move,

            "winding_consistent":
                bool(mesh.is_winding_consistent)
        }

        return {
            "passed": all(checks.values()),

            "checks": {
                k: bool(v)
                for k, v in checks.items()
            },

            "degenerate_faces": degenerate,

            "reversed_face_normals":
                reversed_faces,

            "abnormal_edges": abnormal_edges,

            "abnormal_faces": abnormal_faces,

            "edge_ratio_min":
                float(edge_ratio.min()),

            "edge_ratio_max":
                float(edge_ratio.max()),

            "area_ratio_min":
                float(area_ratio.min()),

            "area_ratio_max":
                float(area_ratio.max()),

            "minimum_normal_cosine":
                float(cosine.min()),

            "mean_displacement_nominal_mm":
                float(displacement.mean() * 1000),

            "max_displacement_nominal_mm":
                float(displacement.max() * 1000),

            "watertight":
                bool(mesh.is_watertight)
        }

    def adaptive_safeguard(self, reference, candidate):
        reference = np.asarray(reference, dtype=np.float64)
        candidate = np.asarray(candidate, dtype=np.float64)
        if candidate.shape != reference.shape or not np.isfinite(candidate).all():
            return self.safeguard(reference, candidate, local=False)
        delta = candidate - reference
        scale = np.ones(len(reference))
        attempts = []
        ref_edges = self.edge_lengths(reference)
        ref_cross = self.face_vectors(reference)
        ref_norm = np.linalg.norm(ref_cross, axis=1)
        for iteration in range(13):
            vertices = np.ascontiguousarray(reference + scale[:, None]*delta, dtype=np.float32)
            report = self.inspect(reference, vertices, local=False)
            attempts.append(report)
            if report['passed']:
                energy = np.linalg.norm(delta)
                retained = np.linalg.norm(vertices-reference)/max(energy, 1e-12)
                return MeshQualityResult(vertices, True, float(scale.min()), {
                    'status': 'adaptive' if iteration else 'accepted',
                    'attempts': attempts, 'final': report,
                    'retained_displacement_l2_ratio': float(retained),
                    'modified_vertices': int(np.sum(scale < 1)),
                    'minimum_vertex_factor': float(scale.min())})
            cross = self.face_vectors(vertices.astype(np.float64))
            norm = np.linalg.norm(cross, axis=1)
            area = norm / np.maximum(ref_norm, 1e-12)
            cosine = np.sum(cross*ref_cross, axis=1)/np.maximum(norm*ref_norm, 1e-24)
            ratio = self.edge_lengths(vertices)/np.maximum(ref_edges, 1e-12)
            bad_faces = (norm <= 2e-12) | (cosine < 0) | (area < .05) | (area > 10)
            bad_edges = (ratio < .25) | (ratio > 4)
            bad = np.unique(np.concatenate([self.faces[bad_faces].ravel(), self.edges[bad_edges].ravel(), np.flatnonzero(np.linalg.norm(vertices-reference,axis=1) > .04)]))
            if not len(bad): break
            adjacent = self.edges[np.isin(self.edges, bad).any(axis=1)].ravel()
            neighbors = np.setdiff1d(adjacent, bad)
            scale[bad] *= .5
            scale[neighbors] *= .8
        return self.safeguard(reference, candidate, local=False)

    def safeguard(
        self,
        reference,
        candidate,
        local=True
    ):

        reference = np.asarray(
            reference, dtype=np.float64
        )

        candidate = np.asarray(
            candidate, dtype=np.float64
        )

        if (
            reference.shape
            != self.model.template.shape
            or not np.isfinite(reference).all()
        ):

            raise ValueError(
                "Invalid reference geometry"
            )

        baseline = self.inspect(
            reference,
            reference,
            local=local
        )

        if not baseline["passed"]:

            raise ValueError(
                "Reference geometry failed quality checks"
            )

        attempts = []

        if (
            candidate.shape == reference.shape
            and np.isfinite(candidate).all()
        ):

            delta = candidate - reference

            for factor in [
                1.0, 0.75, 0.50, 0.25
            ]:

                vertices = np.ascontiguousarray(
                    reference + factor * delta,
                    dtype=np.float32
                )

                report = self.inspect(
                    reference,
                    vertices,
                    local=local
                )

                attempts.append({
                    "factor": factor,
                    **report
                })

                if report["passed"]:

                    return MeshQualityResult(
                        vertices=vertices,
                        accepted=True,
                        refinement_factor=factor,
                        report={
                            "status": (
                                "accepted"
                                if factor == 1.0
                                else "attenuated"
                            ),
                            "attempts": attempts,
                            "final": report
                        }
                    )

        return MeshQualityResult(
            vertices=np.ascontiguousarray(
                reference,
                dtype=np.float32
            ),
            accepted=False,
            refinement_factor=0.0,
            report={
                "status": "fallback",
                "attempts": attempts,
                "final": baseline
            }
        )
