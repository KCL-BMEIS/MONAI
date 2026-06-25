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
Array transforms for loading surface meshes.
"""

from __future__ import annotations

import inspect
import logging
import traceback
import warnings
from collections.abc import Sequence
from pathlib import Path
from pydoc import locate

import numpy as np
import torch

from monai.config import DtypeLike, PathLike
from monai.data.mesh_reader import (
    GiftiReader,
    MeshReader,
    TrimeshReader,
    align_mesh_to_nifti_space,
    resolve_reference_affine,
)
from monai.data.meta_tensor import MetaTensor
from monai.transforms.io.array import switch_endianness
from monai.transforms.transform import Transform
from monai.utils import MeshKeys, MeshMetaKeys, MetaKeys, OptionalImportError, convert_to_dst_type, convert_to_tensor, ensure_tuple, look_up_option, optional_import

__all__ = ["LoadMesh", "SUPPORTED_MESH_READERS"]

SUPPORTED_MESH_READERS = {
    "trimeshreader": TrimeshReader,
    "giftireader": GiftiReader,
}


def _wrap_mesh_as_metatensor(
    mesh_arrays: dict[str, np.ndarray],
    meta_data: dict,
    dtype: DtypeLike | None,
    simple_keys: bool,
    pattern: str | None,
    sep: str,
) -> MetaTensor:
    """Wrap vertex coordinates as a MetaTensor; store faces and normals in ``meta``."""
    vertices = convert_to_dst_type(mesh_arrays[MeshKeys.VERTICES], dst=mesh_arrays[MeshKeys.VERTICES], dtype=dtype)[0]
    faces = convert_to_dst_type(mesh_arrays[MeshKeys.FACES], dst=mesh_arrays[MeshKeys.FACES], dtype=np.int64)[0]
    normals_dtype: DtypeLike = np.float32 if dtype is None else dtype
    normals = convert_to_dst_type(
        mesh_arrays[MeshKeys.NORMALS], dst=mesh_arrays[MeshKeys.NORMALS], dtype=normals_dtype
    )[0]
    meta = dict(meta_data)
    meta[MeshKeys.FACES] = convert_to_tensor(faces, dtype=torch.int64)
    meta[MeshKeys.NORMALS] = convert_to_tensor(normals, dtype=torch.float32 if dtype is None else dtype)
    return MetaTensor.ensure_torch_and_prune_meta(vertices, meta, simple_keys, pattern=pattern, sep=sep)


class LoadMesh(Transform):
    """
    Load surface mesh files from disk using registered :py:class:`monai.data.MeshReader` backends.

    Supported formats by default:

        - ``.stl``, ``.ply``, ``.obj`` via :py:class:`monai.data.TrimeshReader`
        - ``.gii``, ``.surf.gii`` via :py:class:`monai.data.GiftiReader` (nibabel)

    Returns a :py:class:`monai.data.MetaTensor` of vertex coordinates with shape ``(N, 3)``.
    Face indices and normals are stored in ``meta`` under keys ``faces`` and ``normals``.
    NIfTI-compatible metadata (``affine``, ``space``) is attached when a reference affine is supplied.

    Meshes are assumed to be in RAS world space. When a reference NIfTI affine is provided, vertices and
    normals are mapped into the reference volume's voxel/index space using ``inv(reference_affine)``.

    Args:
        reader: optional reader name, class, or instance (same semantics as :py:class:`monai.transforms.LoadImage`).
        mesh_only: if True return only the mesh MetaTensor, otherwise return ``(mesh, meta_dict)``.
        dtype: floating dtype for vertices and normals. Faces are always ``int64``.
        reference_affine: optional 4x4 NIfTI affine, file path, or :py:class:`monai.data.MetaTensor` from a
            reference MRI volume (maps voxel indices to RAS world).
        to_nifti_voxel_space: when True (default) and ``reference_affine`` is set, map RAS world vertices
            to NIfTI voxel coordinates via ``inv(reference_affine)``.
        simple_keys: whether to prune redundant metadata keys on :py:class:`monai.data.MetaTensor`.
        prune_meta_pattern: regex pattern for pruning metadata keys.
        prune_meta_sep: separator used with ``prune_meta_pattern``.
        expanduser: expand ``~`` in file paths.
        args: forwarded to reader constructors when specifying reader by name.
        kwargs: forwarded to reader constructors when specifying reader by name.
    """

    def __init__(
        self,
        reader=None,
        mesh_only: bool = True,
        dtype: DtypeLike | None = np.float32,
        reference_affine=None,
        to_nifti_voxel_space: bool = True,
        simple_keys: bool = False,
        prune_meta_pattern: str | None = None,
        prune_meta_sep: str = ".",
        expanduser: bool = True,
        *args,
        **kwargs,
    ) -> None:
        self.auto_select = reader is None
        self.mesh_only = mesh_only
        self.dtype = dtype
        self.reference_affine = reference_affine
        self.to_nifti_voxel_space = to_nifti_voxel_space
        self.simple_keys = simple_keys
        self.pattern = prune_meta_pattern
        self.sep = prune_meta_sep
        self.expanduser = expanduser

        self.readers: list[MeshReader] = []
        for r in SUPPORTED_MESH_READERS:
            try:
                self.register(SUPPORTED_MESH_READERS[r](*args, **kwargs))
            except OptionalImportError:
                logging.getLogger(self.__class__.__name__).debug(
                    f"required package for mesh reader {r} is not installed, or the version doesn't match requirement."
                )
            except TypeError:
                logging.getLogger(self.__class__.__name__).debug(
                    f"{r} is not supported with the given parameters {args} {kwargs}."
                )
                self.register(SUPPORTED_MESH_READERS[r]())
        if reader is None:
            return

        for _r in ensure_tuple(reader):
            if isinstance(_r, str):
                the_reader, has_built_in = optional_import("monai.data", name=f"{_r}")
                if not has_built_in:
                    the_reader = locate(f"{_r}")
                if the_reader is None:
                    the_reader = look_up_option(_r.lower(), SUPPORTED_MESH_READERS)
                try:
                    self.register(the_reader(*args, **kwargs))
                except OptionalImportError:
                    warnings.warn(
                        f"required package for reader {_r} is not installed, or the version doesn't match requirement."
                    )
                except TypeError:
                    warnings.warn(f"{_r} is not supported with the given parameters {args} {kwargs}.")
                    self.register(the_reader())
            elif inspect.isclass(_r):
                self.register(_r(*args, **kwargs))
            else:
                self.register(_r)

    def register(self, reader: MeshReader) -> None:
        if not isinstance(reader, MeshReader):
            warnings.warn(f"Preferably the reader should inherit MeshReader, but got {type(reader)}.")
        self.readers.append(reader)

    def __call__(
        self,
        filename: Sequence[PathLike] | PathLike,
        reader: MeshReader | None = None,
        reference_affine=None,
        to_nifti_voxel_space: bool | None = None,
    ):
        filename = tuple(
            f"{Path(s).expanduser()}" if self.expanduser else s for s in ensure_tuple(filename)  # allow Path objects
        )
        mesh_obj, err = None, []
        active_reader: MeshReader | None = reader
        if active_reader is not None:
            mesh_obj = active_reader.read(filename)
        else:
            for active_reader in self.readers[::-1]:
                if self.auto_select:
                    if active_reader.verify_suffix(filename):
                        mesh_obj = active_reader.read(filename)
                        break
                else:
                    try:
                        mesh_obj = active_reader.read(filename)
                    except Exception as e:
                        err.append(traceback.format_exc())
                        logging.getLogger(self.__class__.__name__).debug(e, exc_info=True)
                        logging.getLogger(self.__class__.__name__).info(
                            f"{active_reader.__class__.__name__}: unable to load {filename}.\n"
                        )
                    else:
                        err = []
                        break

        if mesh_obj is None or active_reader is None:
            if isinstance(filename, Sequence) and len(filename) == 1:
                filename = filename[0]
            msg = "\n".join([f"{e}" for e in err])
            raise RuntimeError(
                f"{self.__class__.__name__} cannot find a suitable reader for file: {filename}.\n"
                "    Please install trimesh and/or nibabel for mesh loading.\n"
                f"   The current registered readers: {self.readers}.\n{msg}"
            )

        mesh_arrays, meta_data = active_reader.get_data(mesh_obj)

        #checks on the datatype of the reference_affine
        ref_affine = resolve_reference_affine(
            self.reference_affine if reference_affine is None else reference_affine
        )
        align_voxel = self.to_nifti_voxel_space if to_nifti_voxel_space is None else to_nifti_voxel_space
        mesh_arrays, align_meta = align_mesh_to_nifti_space(
            mesh_arrays, ref_affine, to_nifti_voxel_space=align_voxel
        )
        meta_data.update(align_meta)
        meta_data = switch_endianness(meta_data, "<")
        meta_data[MeshMetaKeys.FILENAME_OR_OBJ] = f"{ensure_tuple(filename)[0]}"

        mesh = _wrap_mesh_as_metatensor(mesh_arrays, meta_data, self.dtype, self.simple_keys, self.pattern, self.sep)
        if self.mesh_only:
            return mesh
        return mesh, mesh.meta if isinstance(mesh, MetaTensor) else meta_data
