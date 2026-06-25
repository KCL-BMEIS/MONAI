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
Dictionary-based wrappers for mesh IO transforms.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping

from monai.config import DtypeLike, KeysCollection
from monai.data.mesh_reader import MeshReader, resolve_reference_affine
from monai.transforms.io.mesh_array import LoadMesh
from monai.transforms.transform import MapTransform
from monai.utils import PostFix, ensure_tuple, ensure_tuple_rep

__all__ = ["LoadMeshd", "LoadMeshD", "LoadMeshDict"]

DEFAULT_POST_FIX = PostFix.meta()


class LoadMeshd(MapTransform):
    """
    Dictionary-based wrapper of :py:class:`monai.transforms.LoadMesh`.

    Loads mesh file path(s) from the specified key(s) and stores a :py:class:`monai.data.MetaTensor`
    of vertex coordinates. Face indices and normals are stored in ``mesh.meta`` under ``faces`` and ``normals``.

    When ``reference_affine_key`` is set, the affine of a companion MRI NIfTI volume is resolved from
    that dictionary entry (file path, loaded :py:class:`monai.data.MetaTensor`, or raw affine array).
    Mesh vertices in RAS world space are mapped into the reference NIfTI voxel space via ``inv(affine)``.

    Args:
        keys: keys of the corresponding mesh file paths to load.
        reader: optional mesh reader specification (see :py:class:`monai.transforms.LoadMesh`).
        mesh_only: if True store only the mesh MetaTensor under each key.
        dtype: floating dtype for vertices and normals.
        reference_affine_key: optional key in ``data`` pointing to a reference NIfTI path, MetaTensor, or affine.
        to_nifti_voxel_space: map RAS world vertices to NIfTI voxel coordinates using ``inv(reference_affine)``.
        meta_keys: explicit metadata dict keys per input key. Defaults to ``{key}_meta_dict``.
        meta_key_postfix: postfix for metadata dict keys when ``meta_keys`` is None.
        overwriting: allow overwriting existing metadata keys.
        allow_missing_keys: do not raise if a key is missing.
        expanduser: expand ``~`` in mesh file paths.
        args: forwarded to reader constructors.
        kwargs: forwarded to reader constructors.
    """

    def __init__(
        self,
        keys: KeysCollection,
        reader: type[MeshReader] | str | None = None,
        mesh_only: bool = True,
        dtype: DtypeLike | None = None,
        reference_affine_key: str | None = None,
        to_nifti_voxel_space: bool = True,
        meta_keys: KeysCollection | None = None,
        meta_key_postfix: str = DEFAULT_POST_FIX,
        overwriting: bool = False,
        allow_missing_keys: bool = False,
        expanduser: bool = True,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.reference_affine_key = reference_affine_key
        self.mesh_only = mesh_only
        self.overwriting = overwriting
        self._loader = LoadMesh(
            reader,
            mesh_only,
            dtype,
            None,
            to_nifti_voxel_space,
            False,
            None,
            ".",
            expanduser,
            *args,
            **kwargs,
        )
        if not isinstance(meta_key_postfix, str):
            raise TypeError(f"meta_key_postfix must be a str but is {type(meta_key_postfix).__name__}.")
        self.meta_keys = ensure_tuple_rep(None, len(self.keys)) if meta_keys is None else ensure_tuple(meta_keys)
        if len(self.keys) != len(self.meta_keys):
            raise ValueError(
                f"meta_keys should have the same length as keys, got {len(self.keys)} and {len(self.meta_keys)}."
            )
        self.meta_key_postfix = ensure_tuple_rep(meta_key_postfix, len(self.keys))

    def register(self, reader: MeshReader) -> None:
        self._loader.register(reader)

    def __call__(self, data: Mapping[Hashable, object], reader: MeshReader | None = None):
        d = dict(data)
        reference_affine = None
        if self.reference_affine_key is not None:
            if self.reference_affine_key not in d:
                raise KeyError(f"reference_affine_key '{self.reference_affine_key}' is missing from data.")
            reference_affine = resolve_reference_affine(d[self.reference_affine_key])

        for key, meta_key, meta_key_postfix in self.key_iterator(d, self.meta_keys, self.meta_key_postfix):
            result = self._loader(d[key], reader=reader, reference_affine=reference_affine)
            if self._loader.mesh_only:
                d[key] = result
            else:
                if not isinstance(result, (tuple, list)):
                    raise ValueError(
                        f"loader must return a tuple when mesh_only=False, got {type(result)}."
                    )
                d[key] = result[0]
                meta_key = meta_key or f"{key}_{meta_key_postfix}"
                if meta_key in d and not self.overwriting:
                    raise KeyError(f"Metadata with key {meta_key} already exists and overwriting=False.")
                d[meta_key] = result[1]
        return d


LoadMeshD = LoadMeshDict = LoadMeshd
