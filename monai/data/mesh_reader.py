# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from monai.config import PathLike
from monai.data.meta_tensor import MetaTensor
from monai.data.utils import is_supported_format
from monai.utils import MeshKeys, MeshMetaKeys, MetaKeys, SpaceKeys, ensure_tuple, optional_import

nib, has_nib = optional_import("nibabel")
trimesh, has_trimesh = optional_import("trimesh")

if has_nib:
    from nibabel.gifti import GiftiImage

__all__ = ["MeshReader", "TrimeshReader", "GiftiReader", "resolve_reference_affine", "align_mesh_to_nifti_space"]


def resolve_reference_affine(reference: Any) -> np.ndarray | None:
    """
    Resolve a NIfTI-compatible 4x4 affine matrix from several reference types.

    Supported inputs:
        - ``None``: returns ``None``.
        - ``numpy.ndarray`` / ``torch.Tensor`` of shape ``(4, 4)``.
        - File path to a NIfTI image (``.nii``, ``.nii.gz``, etc.).
        - :py:class:`monai.data.MetaTensor` with an ``affine`` attribute.
        - Mapping containing an ``"affine"`` entry.
    """
    if reference is None:
        return None
    if isinstance(reference, np.ndarray):
        return np.array(reference, dtype=np.float64, copy=True)
    if isinstance(reference, MetaTensor):
        return np.array(reference.affine, dtype=np.float64, copy=True)
    if isinstance(reference, Mapping):
        if MetaKeys.AFFINE in reference:
            return np.array(reference[MetaKeys.AFFINE], dtype=np.float64, copy=True)
        if "affine" in reference:
            return np.array(reference["affine"], dtype=np.float64, copy=True)
        raise KeyError(f"reference mapping has no '{MetaKeys.AFFINE}' or 'affine' key.")
    if isinstance(reference, (str, Path)):
        if not has_nib:
            raise RuntimeError("nibabel is required to load a reference affine from a file path.")
        return np.array(nib.load(f"{Path(reference).expanduser()}").affine, dtype=np.float64, copy=True)
    import torch

    if isinstance(reference, torch.Tensor):
        return np.array(reference.detach().cpu().numpy(), dtype=np.float64, copy=True)
    raise TypeError(f"Unsupported reference_affine type: {type(reference)}.")


def apply_affine_to_vertices(vertices: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Map vertex coordinates with a 4x4 homogeneous affine (voxel indices -> RAS world)."""
    aff = np.asarray(affine, dtype=np.float64)
    verts = np.asarray(vertices, dtype=np.float64)
    n = verts.shape[0]
    hom = np.hstack((verts, np.ones((n, 1), dtype=np.float64)))
    return (aff @ hom.T).T[:, :3].astype(vertices.dtype, copy=False)


def apply_inverse_affine_to_vertices(vertices: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """
    Map RAS world vertex coordinates to NIfTI voxel indices.

    Uses the same homogeneous transform as nibabel overlay workflows:
    ``vertices_ijk = (inv(affine) @ homo_vertices_xyz.T).T[:, :3]``.
    """
    aff = np.asarray(affine, dtype=np.float64)
    inv_affine = np.linalg.inv(aff)
    verts = np.asarray(vertices, dtype=np.float64)
    n = verts.shape[0]
    hom = np.hstack((verts, np.ones((n, 1), dtype=np.float64)))
    return (inv_affine @ hom.T).T[:, :3].astype(vertices.dtype, copy=False)


def apply_world_to_voxel_normals(normals: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """
    Transform normals from RAS world space to NIfTI voxel space when vertices are mapped by ``inv(affine)``.

    Uses the inverse-transpose of the linear part of ``inv(affine)``, i.e. the transpose of the
    reference affine linear part.
    """
    linear = np.asarray(affine, dtype=np.float64)[:3, :3]
    transformed = np.asarray(normals, dtype=np.float64) @ linear
    norms = np.linalg.norm(transformed, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (transformed / norms).astype(normals.dtype, copy=False)


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute per-vertex normals for a triangular mesh."""
    if has_trimesh:
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        return np.asarray(mesh.vertex_normals, dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    vertex_normals = np.zeros_like(vertices, dtype=np.float32)
    for i in range(3):
        np.add.at(vertex_normals, faces[:, i], face_normals)
    norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vertex_normals / norms).astype(np.float32)


def align_mesh_to_nifti_space(
    mesh_arrays: dict[str, np.ndarray],
    reference_affine: np.ndarray | None,
    *,
    to_nifti_voxel_space: bool = True,
) -> tuple[dict[str, np.ndarray], dict]:
    """
    Attach NIfTI metadata and map mesh coordinates from RAS world space into NIfTI voxel space.

    Meshes are assumed to be defined in RAS world coordinates. When ``reference_affine`` is provided
    and ``to_nifti_voxel_space`` is True (default), vertices are transformed with ``inv(reference_affine)``
    so they align with the reference NIfTI volume index space. Normals are transformed consistently.

    Args:
        mesh_arrays: dictionary with ``vertices``, ``faces``, and ``normals`` numpy arrays.
        reference_affine: 4x4 affine from a reference NIfTI volume (voxel indices -> RAS world).
        to_nifti_voxel_space: apply ``inv(reference_affine)`` to vertices and normals.

    Returns:
        Updated mesh arrays and metadata dictionary.
    """
    meta: dict = {}
    arrays = {k: np.asarray(v) for k, v in mesh_arrays.items()}
    if reference_affine is not None:
        ref = np.array(reference_affine, dtype=np.float64, copy=True)
        meta[MetaKeys.AFFINE] = ref
        meta[MetaKeys.ORIGINAL_AFFINE] = ref.copy()
        meta[MeshMetaKeys.SPACE] = SpaceKeys.RAS
        if to_nifti_voxel_space:
            arrays[MeshKeys.VERTICES] = apply_inverse_affine_to_vertices(arrays[MeshKeys.VERTICES], ref)
            if MeshKeys.NORMALS in arrays and arrays[MeshKeys.NORMALS] is not None:
                arrays[MeshKeys.NORMALS] = apply_world_to_voxel_normals(arrays[MeshKeys.NORMALS], ref)
            meta["vertex_space"] = "voxel"
        else:
            meta["vertex_space"] = "world"
    return arrays, meta


class MeshReader(ABC):
    """
    Abstract base class for loading surface mesh files.

    Typical usage::

        mesh_reader = TrimeshReader()
        mesh_obj = mesh_reader.read(path_to_mesh)
        mesh_arrays, meta_data = mesh_reader.get_data(mesh_obj)
    """

    @abstractmethod
    def verify_suffix(self, filename: Sequence[PathLike] | PathLike) -> bool:
        raise NotImplementedError

    @abstractmethod
    def read(self, data: Sequence[PathLike] | PathLike, **kwargs) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_data(self, mesh_obj) -> tuple[dict[str, np.ndarray], dict]:
        """
        Returns:
            mesh_arrays: dict with ``vertices``, ``faces``, and ``normals`` numpy arrays.
            meta_data: metadata dictionary for the mesh.
        """
        raise NotImplementedError


class TrimeshReader(MeshReader):
    """
    Load triangular surface meshes from STL, PLY, and OBJ files using trimesh.
    """

    def __init__(self, process: bool = False, **kwargs) -> None:
        self.process = process
        self.kwargs = kwargs

    def verify_suffix(self, filename: Sequence[PathLike] | PathLike) -> bool:
        suffixes = ["stl", "ply", "obj"]
        return has_trimesh and is_supported_format(filename, suffixes)

    def read(self, data: Sequence[PathLike] | PathLike, **kwargs):
        if not has_trimesh:
            raise RuntimeError("trimesh is required to load STL/PLY/OBJ meshes.")
        filenames = ensure_tuple(data)
        if len(filenames) != 1:
            raise ValueError("TrimeshReader only supports loading a single mesh file.")
        self.filename = f"{Path(filenames[0]).expanduser()}"
        kwargs_ = self.kwargs.copy()
        kwargs_.update(kwargs)
        return trimesh.load(self.filename, process=self.process, **kwargs_)

    def get_data(self, mesh_obj) -> tuple[dict[str, np.ndarray], dict]:
        if not has_trimesh:
            raise RuntimeError("trimesh is required to load STL/PLY/OBJ meshes.")
        mesh = mesh_obj
        if isinstance(mesh, trimesh.Scene):
            geometries = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geometries:
                raise ValueError("No triangular mesh geometry found in scene.")
            mesh = trimesh.util.concatenate(geometries) if len(geometries) > 1 else geometries[0]
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Expected trimesh.Trimesh, got {type(mesh)}.")

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if faces.shape[1] != 3:
            mesh = mesh.triangulate()
            faces = np.asarray(mesh.faces, dtype=np.int64)

        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        if normals.shape[0] != vertices.shape[0] or not np.any(normals):
            normals = compute_vertex_normals(vertices, faces)

        meta = {
            MeshMetaKeys.FILENAME_OR_OBJ: self.filename,
            MeshMetaKeys.FORMAT: Path(self.filename).suffix.lstrip(".").lower(),
            MeshMetaKeys.NUM_VERTICES: vertices.shape[0],
            MeshMetaKeys.NUM_FACES: faces.shape[0],
            MeshMetaKeys.SPACE: SpaceKeys.RAS,
        }
        return {MeshKeys.VERTICES: vertices, MeshKeys.FACES: faces, MeshKeys.NORMALS: normals}, meta


class GiftiReader(MeshReader):
    """
    Load GIFTI surface meshes (``.gii``, ``.surf.gii``) using nibabel.

    Extracts point sets, triangle indices, and normals when present in the GIFTI file.
    """

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def verify_suffix(self, filename: Sequence[PathLike] | PathLike) -> bool:
        suffixes = ["surf.gii", "gii"]
        return has_nib and is_supported_format(filename, suffixes)

    def read(self, data: Sequence[PathLike] | PathLike, **kwargs):
        if not has_nib:
            raise RuntimeError("nibabel is required to load GIFTI surface meshes.")
        filenames = ensure_tuple(data)
        if len(filenames) != 1:
            raise ValueError("GiftiReader only supports loading a single mesh file.")
        self.filename = f"{Path(filenames[0]).expanduser()}"
        kwargs_ = self.kwargs.copy()
        kwargs_.update(kwargs)
        return nib.load(self.filename, **kwargs_)

    def get_data(self, mesh_obj) -> tuple[dict[str, np.ndarray], dict]:
        if not has_nib:
            raise RuntimeError("nibabel is required to load GIFTI surface meshes.")
        if not isinstance(mesh_obj, GiftiImage):
            raise TypeError(f"Expected GiftiImage, got {type(mesh_obj)}.")

        point_arrays = mesh_obj.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
        if not point_arrays:
            raise ValueError(f"No NIFTI_INTENT_POINTSET array found in {self.filename}.")
        vertices = np.asarray(point_arrays[0].data, dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"Vertices must have shape (N, 3), got {vertices.shape}.")

        triangle_arrays = mesh_obj.get_arrays_from_intent("NIFTI_INTENT_TRIANGLE")
        if not triangle_arrays:
            raise ValueError(f"No NIFTI_INTENT_TRIANGLE array found in {self.filename}.")
        faces = np.asarray(triangle_arrays[0].data, dtype=np.int64)

        normal_arrays = mesh_obj.get_arrays_from_intent("NIFTI_INTENT_NORMAL")
        if normal_arrays:
            normals = np.asarray(normal_arrays[0].data, dtype=np.float32)
            if normals.shape[0] != vertices.shape[0]:
                normals = compute_vertex_normals(vertices, faces)
        else:
            normals = compute_vertex_normals(vertices, faces)

        meta = {
            MeshMetaKeys.FILENAME_OR_OBJ: self.filename,
            MeshMetaKeys.FORMAT: "".join(Path(self.filename).suffixes).lstrip(".").lower() or "gii",
            MeshMetaKeys.NUM_VERTICES: vertices.shape[0],
            MeshMetaKeys.NUM_FACES: faces.shape[0],
            MeshMetaKeys.SPACE: SpaceKeys.RAS,
        }
        if mesh_obj.meta is not None:
            coord = getattr(mesh_obj.meta, "get", lambda k, d=None: None)("CoordinateSystem")
            if coord is not None:
                meta["gifti_coordinate_system"] = str(coord)

        return {MeshKeys.VERTICES: vertices, MeshKeys.FACES: faces, MeshKeys.NORMALS: normals}, meta
