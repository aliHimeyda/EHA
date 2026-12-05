import io
import json
import struct

import numpy as np
import trimesh

from PIL import Image

from .flame_model import FlameModel
from .uv_rasterizer import UVRasterizer


class GLBExporter:

    def __init__(
        self,
        model: FlameModel,
        rasterizer: UVRasterizer
    ):

        self.model = model
        self.rasterizer = rasterizer
        self.config = model.config

    def export(
        self,
        vertices,
        texture,
        reconstruction_id
    ):

        vertices = np.asarray(
            vertices,
            dtype=np.float32
        )

        texture = np.asarray(texture)

        if vertices.shape != (5023, 3):

            raise ValueError(
                "Invalid vertex shape"
            )

        if not np.isfinite(vertices).all():

            raise ValueError(
                "Non-finite geometry"
            )

        size = self.config.texture_resolution

        if (
            texture.shape != (size, size, 3)
            or texture.dtype != np.uint8
        ):

            raise ValueError(
                "Invalid RGB texture"
            )

        mapping = self.rasterizer.mapping

        faces = self.rasterizer.faces

        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=self.model.faces,
            process=False
        )

        normals = np.asarray(
            mesh.vertex_normals,
            dtype=np.float32
        )

        if not np.isfinite(normals).all():

            raise ValueError(
                "Invalid vertex normals"
            )

        normal_lengths = np.linalg.norm(
            normals, axis=1
        )

        if np.any(normal_lengths < 1e-8):

            raise ValueError(
                "Zero-length vertex normals"
            )

        normals /= normal_lengths[:, None]

        positions = np.ascontiguousarray(
            vertices[mapping],
            dtype="<f4"
        )

        render_normals = np.ascontiguousarray(
            normals[mapping],
            dtype="<f4"
        )

        uv = np.ascontiguousarray(
            self.rasterizer.gltf_uv,
            dtype="<f4"
        )

        indices = np.ascontiguousarray(
            faces.reshape(-1),
            dtype="<u4"
        )

        png = io.BytesIO()

        Image.fromarray(texture).save(
            png,
            format="PNG",
            compress_level=3
        )

        binary = bytearray()

        buffer_views = []

        accessors = []

        def append_buffer(
            payload,
            target=None
        ):

            while len(binary) % 4:

                binary.append(0)

            offset = len(binary)

            binary.extend(payload)

            view = {
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(payload)
            }

            if target is not None:

                view["target"] = target

            buffer_views.append(view)

            return len(buffer_views) - 1

        def append_accessor(
            array,
            component_type,
            accessor_type,
            target,
            bounds=False
        ):

            view_id = append_buffer(
                array.tobytes(order="C"),
                target=target
            )

            accessor = {
                "bufferView": view_id,
                "byteOffset": 0,
                "componentType":
                    component_type,
                "count": len(array),
                "type": accessor_type
            }

            if bounds:

                accessor["min"] = (
                    np.atleast_1d(
                        array.min(axis=0)
                    ).tolist()
                )

                accessor["max"] = (
                    np.atleast_1d(
                        array.max(axis=0)
                    ).tolist()
                )

            accessors.append(accessor)

            return len(accessors) - 1

        position_id = append_accessor(
            positions,
            5126,
            "VEC3",
            34962,
            bounds=True
        )

        normal_id = append_accessor(
            render_normals,
            5126,
            "VEC3",
            34962
        )

        uv_id = append_accessor(
            uv,
            5126,
            "VEC2",
            34962
        )

        index_id = append_accessor(
            indices,
            5125,
            "SCALAR",
            34963,
            bounds=True
        )

        image_view = append_buffer(
            png.getvalue()
        )

        metadata = {
            "contract_version":
                self.config.contract_version,

            "reconstruction_id":
                str(reconstruction_id),

            "topology_id":
                self.config.topology_id,

            "rig_id":
                self.config.rig_id,

            "template_vertex_count":
                len(vertices),

            "render_to_template":
                mapping.tolist(),

            "scale_source":
                self.config.scale_source
        }

        document = {

            "asset": {
                "version": "2.0",
                "generator":
                    "EHA FLAME HeadBuilder"
            },

            "scene": 0,

            "scenes": [
                {"nodes": [0]}
            ],

            "nodes": [
                {
                    "name": "Head",
                    "mesh": 0,
                    "extras": {
                        "nose_editor": metadata
                    }
                }
            ],

            "meshes": [
                {
                    "name": "Head",

                    "primitives": [
                        {
                            "attributes": {
                                "POSITION":
                                    position_id,

                                "NORMAL":
                                    normal_id,

                                "TEXCOORD_0":
                                    uv_id
                            },

                            "indices": index_id,

                            "material": 0,

                            "mode": 4
                        }
                    ]
                }
            ],

            "materials": [
                {
                    "name": "FaceTexture",

                    "pbrMetallicRoughness": {
                        "baseColorTexture": {
                            "index": 0
                        },

                        "metallicFactor": 0.0,

                        "roughnessFactor": 0.9
                    },

                    "doubleSided": False
                }
            ],

            "textures": [
                {
                    "source": 0,
                    "sampler": 0
                }
            ],

            "samplers": [
                {
                    "magFilter": 9729,
                    "minFilter": 9729,
                    "wrapS": 33071,
                    "wrapT": 33071
                }
            ],

            "images": [
                {
                    "bufferView": image_view,
                    "mimeType": "image/png"
                }
            ],

            "accessors": accessors,

            "bufferViews": buffer_views,

            "buffers": [
                {
                    "byteLength": len(binary)
                }
            ]
        }

        json_bytes = json.dumps(
            document,
            separators=(",", ":"),
            allow_nan=False
        ).encode("utf-8")

        json_bytes += b" " * (
            (-len(json_bytes)) % 4
        )

        binary.extend(
            b"\x00" * (
                (-len(binary)) % 4
            )
        )

        total_length = (
            12
            + 8 + len(json_bytes)
            + 8 + len(binary)
        )

        header = struct.pack(
            "<4sII",
            b"glTF",
            2,
            total_length
        )

        json_header = struct.pack(
            "<I4s",
            len(json_bytes),
            b"JSON"
        )

        binary_header = struct.pack(
            "<I4s",
            len(binary),
            b"BIN\x00"
        )

        return (
            header
            + json_header
            + json_bytes
            + binary_header
            + bytes(binary)
        )
