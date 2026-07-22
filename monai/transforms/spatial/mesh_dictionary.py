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
Dictionary-based wrappers for spatial mesh transforms.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping

import torch

from monai.config import DtypeLike, KeysCollection
from monai.transforms.spatial.mesh_array import ProcrustesMeshToMatch, RigidMeshToMatch
from monai.transforms.transform import MapTransform

__all__ = [
    "ProcrustesMeshToMatchd",
    "ProcrustesMeshToMatchD",
    "ProcrustesMeshToMatchDict",
    "RigidMeshToMatchd",
    "RigidMeshToMatchD",
    "RigidMeshToMatchDict",
]


class ProcrustesMeshToMatchd(MapTransform):
    """
    Dictionary-based wrapper of :py:class:`monai.transforms.ProcrustesMeshToMatch`.

    Args:
        keys: keys of moving meshes to transform.
        key_dst: key of the fixed mesh used to estimate the affine transform.
        dtype: output dtype for moved vertices and normals.
        store_affine: if True, store the estimated affine in each moved mesh metadata.
        allow_reflection: if True, allow a reflection component in the orthogonal transform.
        allow_missing_keys: do not raise if a moving mesh key is missing.
    """

    def __init__(
        self,
        keys: KeysCollection,
        key_dst: str,
        dtype: DtypeLike | torch.dtype | None = None,
        store_affine: bool = True,
        allow_reflection: bool = True,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.key_dst = key_dst
        self.transform = ProcrustesMeshToMatch(
            dtype=dtype, store_affine=store_affine, allow_reflection=allow_reflection
        )

    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> dict[Hashable, torch.Tensor]:
        d = dict(data)
        if self.key_dst not in d:
            raise KeyError(f"key_dst '{self.key_dst}' is missing from data.")
        fixed_mesh = d[self.key_dst]
        for key in self.key_iterator(d):
            d[key] = self.transform(d[key], fixed_mesh)
        return d


ProcrustesMeshToMatchD = ProcrustesMeshToMatchDict = ProcrustesMeshToMatchd


class RigidMeshToMatchd(ProcrustesMeshToMatchd):
    """
    Dictionary-based wrapper of :py:class:`monai.transforms.RigidMeshToMatch`.

    Args:
        keys: keys of moving meshes to transform.
        key_dst: key of the fixed mesh used to estimate the rigid transform.
        dtype: output dtype for moved vertices and normals.
        store_affine: if True, store the estimated affine in each moved mesh metadata.
        allow_missing_keys: do not raise if a moving mesh key is missing.
    """

    def __init__(
        self,
        keys: KeysCollection,
        key_dst: str,
        dtype: DtypeLike | torch.dtype | None = None,
        store_affine: bool = True,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        self.key_dst = key_dst
        self.transform = RigidMeshToMatch(dtype=dtype, store_affine=store_affine)


RigidMeshToMatchD = RigidMeshToMatchDict = RigidMeshToMatchd
