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
"""
Array transforms for spatial operations on surface meshes.
"""

from __future__ import annotations

from copy import deepcopy

import torch

from monai.config import DtypeLike
from monai.data.meta_obj import get_track_meta
from monai.data.meta_tensor import MetaTensor
from monai.data.utils import to_affine_nd
from monai.transforms.transform import Transform
from monai.utils import MeshKeys, MetaKeys, OptionalImportError, convert_to_tensor, optional_import

scipy_linalg, has_scipy_linalg = optional_import("scipy.linalg")

__all__ = ["ProcrustesMeshToMatch", "RigidMeshToMatch"]


def _validate_vertices(mesh: torch.Tensor, name: str) -> torch.Tensor:
    vertices = convert_to_tensor(mesh, track_meta=False, dtype=torch.float64)
    if vertices.ndim != 2 or vertices.shape[1] not in (2, 3):
        raise ValueError(f"{name} must contain vertices with shape (N, 2) or (N, 3), got {tuple(vertices.shape)}.")
    return vertices


def _estimate_procrustes_affine(
    moving_vertices: torch.Tensor, fixed_vertices: torch.Tensor, allow_reflection: bool
) -> torch.Tensor:
    if not has_scipy_linalg:
        raise OptionalImportError("scipy.linalg is required for ProcrustesMeshToMatch.")
    if moving_vertices.shape != fixed_vertices.shape:
        raise ValueError(
            "moving_mesh and fixed_mesh must have corresponding vertices with the same shape, "
            f"got {tuple(moving_vertices.shape)} and {tuple(fixed_vertices.shape)}."
        )

    spatial_dims = moving_vertices.shape[1]
    moving_center = moving_vertices.mean(dim=0)
    fixed_center = fixed_vertices.mean(dim=0)
    moving_centered = moving_vertices - moving_center
    fixed_centered = fixed_vertices - fixed_center
    u, _, vt = scipy_linalg.svd(moving_centered.T.cpu().numpy() @ fixed_centered.cpu().numpy())
    rotation = torch.as_tensor(u @ vt, dtype=moving_vertices.dtype, device=moving_vertices.device)
    if not allow_reflection and torch.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = torch.as_tensor(u @ vt, dtype=moving_vertices.dtype, device=moving_vertices.device)

    affine = torch.eye(spatial_dims + 1, dtype=moving_vertices.dtype, device=moving_vertices.device)
    affine[:spatial_dims, :spatial_dims] = rotation.T
    affine[:spatial_dims, spatial_dims] = fixed_center - moving_center @ rotation
    return affine


def _get_affine(mesh: torch.Tensor, spatial_dims: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    affine = getattr(mesh, "affine", None)
    if affine is None:
        return torch.eye(spatial_dims + 1, dtype=dtype, device=device)
    affine = convert_to_tensor(affine, dtype=dtype, device=device, track_meta=False)
    return to_affine_nd(spatial_dims, affine).to(dtype=dtype, device=device)


def _apply_affine(vertices: torch.Tensor, affine: torch.Tensor) -> torch.Tensor:
    spatial_dims = vertices.shape[1]
    ones = torch.ones((vertices.shape[0], 1), dtype=vertices.dtype, device=vertices.device)
    vertices_h = torch.cat((vertices, ones), dim=1)
    return (vertices_h @ affine.T)[:, :spatial_dims]


def _transform_normals(normals: torch.Tensor, affine: torch.Tensor, dtype: DtypeLike | torch.dtype | None) -> torch.Tensor:
    normals_t = convert_to_tensor(normals, track_meta=False, dtype=torch.float64)
    spatial_dims = normals_t.shape[1]
    linear = affine[:spatial_dims, :spatial_dims].to(dtype=normals_t.dtype, device=normals_t.device)
    normal_matrix = torch.linalg.inv(linear).T
    transformed = normals_t @ normal_matrix.T
    norm = torch.linalg.norm(transformed, dim=1, keepdim=True)
    transformed = transformed / torch.where(norm == 0, torch.ones_like(norm), norm)
    return convert_to_tensor(transformed, dtype=dtype or normals.dtype, track_meta=False)


class ProcrustesMeshToMatch(Transform):
    """
    Estimate an orthogonal Procrustes transform from a moving mesh to a fixed mesh and apply it.

    The input meshes are expected to be :class:`monai.data.MetaTensor` instances or tensor-like vertex arrays with
    shape ``(N, 2)`` or ``(N, 3)``. Vertices are assumed to correspond by index. If faces are stored in
    ``moving_mesh.meta["faces"]`` they are preserved unchanged. If normals are stored in
    ``moving_mesh.meta["normals"]`` they are transformed consistently.
    The estimated affine contains translation and an orthogonal matrix, optionally including reflection.
    Scaling and shearing are not estimated. If the meshes are :class:`monai.data.MetaTensor` instances, their
    affine matrices are used to estimate the transform in world coordinates and return the moved mesh in the fixed
    mesh coordinate space.

    Args:
        dtype: output dtype for moved vertices and normals. If ``None``, preserve the moving mesh dtype.
        store_affine: if True, store the estimated world-space affine in ``moved_mesh.meta["procrustes_affine"]``.
        allow_reflection: if True, allow a reflection component in the orthogonal transform.
    """

    def __init__(
        self,
        dtype: DtypeLike | torch.dtype | None = None,
        store_affine: bool = True,
        allow_reflection: bool = True,
    ) -> None:
        self.dtype = dtype
        self.store_affine = store_affine
        self.allow_reflection = allow_reflection

    def __call__(self, moving_mesh: torch.Tensor, fixed_mesh: torch.Tensor) -> MetaTensor | torch.Tensor:
        moving_vertices = _validate_vertices(moving_mesh, "moving_mesh")
        fixed_vertices = _validate_vertices(fixed_mesh, "fixed_mesh").to(
            dtype=moving_vertices.dtype, device=moving_vertices.device
        )
        spatial_dims = moving_vertices.shape[1]
        moving_affine = _get_affine(moving_mesh, spatial_dims, moving_vertices.device, moving_vertices.dtype)
        fixed_affine = _get_affine(fixed_mesh, spatial_dims, moving_vertices.device, moving_vertices.dtype)
        moving_world = _apply_affine(moving_vertices, moving_affine)
        fixed_world = _apply_affine(fixed_vertices, fixed_affine)
        procrustes_affine = _estimate_procrustes_affine(moving_world, fixed_world, self.allow_reflection)
        moved_world = _apply_affine(moving_world, procrustes_affine)
        moved_vertices = _apply_affine(moved_world, torch.linalg.inv(fixed_affine))
        moved_vertices = convert_to_tensor(moved_vertices, dtype=self.dtype or moving_mesh.dtype, track_meta=get_track_meta())

        if isinstance(moving_mesh, MetaTensor):
            meta = deepcopy(moving_mesh.meta)
            if MeshKeys.NORMALS in meta and meta[MeshKeys.NORMALS] is not None:
                normals = _transform_normals(meta[MeshKeys.NORMALS], moving_affine, self.dtype)
                normals = _transform_normals(normals, procrustes_affine, self.dtype)
                normals = _transform_normals(normals, torch.linalg.inv(fixed_affine), self.dtype)
                meta[MeshKeys.NORMALS] = normals
            if isinstance(fixed_mesh, MetaTensor):
                meta[MetaKeys.AFFINE] = fixed_affine.detach().cpu()
                if MetaKeys.SPACE in fixed_mesh.meta:
                    meta[MetaKeys.SPACE] = fixed_mesh.meta[MetaKeys.SPACE]
                if "vertex_space" in fixed_mesh.meta:
                    meta["vertex_space"] = fixed_mesh.meta["vertex_space"]
            if self.store_affine:
                meta["procrustes_affine"] = procrustes_affine.detach().cpu()
                meta["procrustes_affine_space"] = "world"
            return MetaTensor(moved_vertices, meta=meta)

        return moved_vertices


class RigidMeshToMatch(ProcrustesMeshToMatch):
    """
    Estimate a rigid transform from a moving mesh to a fixed mesh and apply it.

    This is the constrained Procrustes/Kabsch case: vertices are assumed to correspond by index,
    and the estimated transform contains translation and rotation only. Reflection, scaling, and
    shearing are not estimated.

    Args:
        dtype: output dtype for moved vertices and normals. If ``None``, preserve the moving mesh dtype.
        store_affine: if True, store the estimated world-space affine in ``moved_mesh.meta["procrustes_affine"]``.
    """

    def __init__(
        self,
        dtype: DtypeLike | torch.dtype | None = None,
        store_affine: bool = True,
    ) -> None:
        super().__init__(dtype=dtype, store_affine=store_affine, allow_reflection=False)
