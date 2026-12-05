from dataclasses import dataclass
import time

import numpy as np
import trimesh

from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags

from .flame_model import FlameModel
from .fitting import FitResult


@dataclass(frozen=True)
class NoseRefinementResult:

    vertices: np.ndarray
    displacement: np.ndarray
    report: dict


class NoseRefiner:

    def __init__(self, model: FlameModel):

        self.model = model

        template = model.template.astype(
            np.float64
        )

        tip = template[3564]

        distance = np.sqrt(
            ((template[:, 0] - tip[0]) / 0.032) ** 2
            + ((template[:, 1] - tip[1]) / 0.050) ** 2
            + ((template[:, 2] - tip[2]) / 0.045) ** 2
        )

        self.roi_weights = np.clip(
            1.0 - distance ** 2,
            0.0,
            1.0
        ) ** 2

        self.roi_ids = np.flatnonzero(
            self.roi_weights > 0
        )

        faces = model.faces.astype(np.int64)

        edges = np.concatenate([
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]]
        ])

        edges = np.unique(
            np.sort(edges, axis=1),
            axis=0
        )

        row = np.concatenate([
            edges[:, 0],
            edges[:, 1]
        ])

        col = np.concatenate([
            edges[:, 1],
            edges[:, 0]
        ])

        adjacency = coo_matrix(
            (
                np.ones(len(row)),
                (row, col)
            ),
            shape=(
                len(template),
                len(template)
            )
        ).tocsr()

        degree = np.asarray(
            adjacency.sum(axis=1)
        ).ravel()

        self.smoother = (
            diags(
                1.0 / np.maximum(degree, 1)
            ) @ adjacency
        )

    def refine(
        self,
        fit: FitResult,
        iterations=2,
        max_distance_m=0.008,
        max_displacement_m=0.004
    ):

        start = time.perf_counter()

        original = fit.vertices.astype(
            np.float64
        )

        vertices = original.copy()

        trees = []

        for item in fit.views:

            points = np.asarray(
                item.points_head,
                dtype=np.float64
            )

            points = points[
                np.isfinite(points).all(axis=1)
            ]

            if len(points) >= 30:

                trees.append((
                    cKDTree(points),
                    points
                ))

        history = []

        for iteration in range(iterations):

            mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=self.model.faces,
                process=False
            )

            normals = np.asarray(
                mesh.vertex_normals
            )

            ids = self.roi_ids

            roi = vertices[ids]

            roi_normals = normals[ids]

            observations = np.full(
                (len(trees), len(ids)),
                np.nan
            )

            for i, (tree, points) in enumerate(trees):

                distances, indices = tree.query(
                    roi,
                    k=5
                )

                nearest = points[indices]

                offsets = (
                    nearest - roi[:, None, :]
                )

                signed = np.einsum(
                    "nki,ni->nk",
                    offsets,
                    roi_normals
                )

                valid = (
                    np.isfinite(distances)
                    & (distances <= max_distance_m)
                )

                weights = np.exp(
                    -0.5
                    * (distances / 0.003) ** 2
                )

                weights[~valid] = 0.0

                denominator = weights.sum(
                    axis=1
                )

                supported = (
                    (valid.sum(axis=1) >= 3)
                    & (denominator > 1e-12)
                )

                estimates = np.sum(
                    signed * weights,
                    axis=1
                )

                observations[i, supported] = (
                    estimates[supported]
                    / denominator[supported]
                )

            support = np.sum(
                np.isfinite(observations),
                axis=0
            )

            accepted = support >= 2

            scalar = np.zeros(len(ids))

            for j in np.flatnonzero(accepted):

                values = observations[:, j]

                values = values[
                    np.isfinite(values)
                ]

                median = np.median(values)

                agreement = (
                    np.abs(values - median)
                    <= 0.003
                )

                if agreement.sum() < 2:

                    accepted[j] = False
                    continue

                scalar[j] = np.median(
                    values[agreement]
                )

            scalar = np.clip(
                scalar,
                -max_displacement_m,
                max_displacement_m
            )

            update = np.zeros_like(vertices)

            update[ids] = (
                roi_normals
                * scalar[:, None]
                * self.roi_weights[ids, None]
                * 0.65
            )

            for _ in range(4):

                update = (
                    0.65 * update
                    + 0.35
                    * (self.smoother @ update)
                )

                update[
                    self.roi_weights == 0
                ] = 0

            proposed = vertices + update

            displacement = proposed - original

            magnitude = np.linalg.norm(
                displacement,
                axis=1
            )

            cap = (
                max_displacement_m
                * self.roi_weights
            )

            factor = np.minimum(
                1.0,
                cap / np.maximum(
                    magnitude, 1e-12
                )
            )

            vertices = (
                original
                + displacement
                * factor[:, None]
            )

            history.append({
                "iteration": iteration + 1,
                "supported_vertices": int(
                    accepted.sum()
                ),
                "roi_vertices": len(ids),
                "max_update_nominal_mm": float(
                    np.linalg.norm(
                        update, axis=1
                    ).max() * 1000
                )
            })

        displacement = vertices - original

        magnitude = np.linalg.norm(
            displacement,
            axis=1
        )

        if not np.isfinite(vertices).all():

            raise ValueError(
                "Invalid refined geometry"
            )

        report = {
            "roi_vertices": len(self.roi_ids),
            "available_views": len(trees),
            "iterations": history,
            "modified_vertices": int(
                np.sum(magnitude > 1e-7)
            ),
            "mean_roi_displacement_nominal_mm": float(
                magnitude[self.roi_ids].mean()
                * 1000
            ),
            "max_displacement_nominal_mm": float(
                magnitude.max() * 1000
            ),
            "outside_roi_max_displacement": float(
                magnitude[
                    self.roi_weights == 0
                ].max()
            ),
            "elapsed_seconds": (
                time.perf_counter() - start
            )
        }

        return NoseRefinementResult(
            vertices=np.ascontiguousarray(
                vertices, dtype=np.float32
            ),
            displacement=np.ascontiguousarray(
                displacement, dtype=np.float32
            ),
            report=report
        )
