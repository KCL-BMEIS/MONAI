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

import os
import tempfile
import unittest

import numpy as np
import torch

from monai.data import GiftiReader, TrimeshReader, apply_inverse_affine_to_vertices, resolve_reference_affine
from monai.data.meta_tensor import MetaTensor
from monai.transforms import Compose, LoadImaged, LoadMesh, LoadMeshd
from monai.utils import MeshKeys, MeshMetaKeys, optional_import

nib, has_nib = optional_import("nibabel")
trimesh, has_trimesh = optional_import("trimesh")

if has_nib:
    from nibabel import gifti


def _make_trimesh_files(tempdir: str) -> dict[str, str]:
    mesh = trimesh.creation.icosphere(subdivisions=1)
    paths = {}
    for ext in ("stl", "ply", "obj"):
        path = os.path.join(tempdir, f"mesh.{ext}")
        mesh.export(path)
        paths[ext] = path
    return paths


def _make_gifti_file(tempdir: str, name: str = "mesh.surf.gii") -> str:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)
    normals = np.array([[0, 0, 1]] * 4, dtype=np.float32)
    gimg = gifti.GiftiImage()
    gimg.add_gifti_data_array(gifti.GiftiDataArray(data=verts, intent="NIFTI_INTENT_POINTSET"))
    gimg.add_gifti_data_array(gifti.GiftiDataArray(data=faces, intent="NIFTI_INTENT_TRIANGLE"))
    gimg.add_gifti_data_array(gifti.GiftiDataArray(data=normals, intent="NIFTI_INTENT_NORMAL"))
    path = os.path.join(tempdir, name)
    nib.save(gimg, path)
    return path


class TestMeshReaders(unittest.TestCase):
    @unittest.skipUnless(has_trimesh, "trimesh not available")
    def test_trimesh_reader_suffixes(self):
        reader = TrimeshReader()
        with tempfile.TemporaryDirectory() as tempdir:
            paths = _make_trimesh_files(tempdir)
            for path in paths.values():
                self.assertTrue(reader.verify_suffix(path))
            arrays, meta = reader.get_data(reader.read(paths["stl"]))
            self.assertEqual(arrays[MeshKeys.VERTICES].ndim, 2)
            self.assertEqual(arrays[MeshKeys.VERTICES].shape[1], 3)
            self.assertEqual(arrays[MeshKeys.FACES].shape[1], 3)
            self.assertEqual(arrays[MeshKeys.NORMALS].shape, arrays[MeshKeys.VERTICES].shape)
            self.assertIn(MeshMetaKeys.NUM_VERTICES, meta)

    @unittest.skipUnless(has_nib, "nibabel not available")
    def test_gifti_reader(self):
        reader = GiftiReader()
        with tempfile.TemporaryDirectory() as tempdir:
            path = _make_gifti_file(tempdir)
            self.assertTrue(reader.verify_suffix(path))
            arrays, meta = reader.get_data(reader.read(path))
            self.assertEqual(arrays[MeshKeys.VERTICES].shape, (4, 3))
            self.assertEqual(arrays[MeshKeys.FACES].shape, (4, 3))
            self.assertEqual(arrays[MeshKeys.NORMALS].shape, (4, 3))
            self.assertEqual(meta[MeshMetaKeys.FORMAT], "surf.gii")


class TestLoadMesh(unittest.TestCase):
    @unittest.skipUnless(has_trimesh, "trimesh not available")
    def test_load_mesh_trimesh_formats(self):
        with tempfile.TemporaryDirectory() as tempdir:
            paths = _make_trimesh_files(tempdir)
            for ext in ("stl", "ply", "obj"):
                with self.subTest(ext=ext):
                    mesh = LoadMesh()(paths[ext])
                    self.assertIsInstance(mesh, MetaTensor)
                    self.assertEqual(mesh.ndim, 2)
                    self.assertEqual(mesh.shape[1], 3)
                    self.assertIn(MeshKeys.FACES, mesh.meta)
                    self.assertIn(MeshKeys.NORMALS, mesh.meta)
                    self.assertEqual(mesh.meta[MeshKeys.FACES].dtype, torch.int64)
                    self.assertEqual(mesh.meta[MeshKeys.NORMALS].shape, mesh.shape)

    @unittest.skipUnless(has_nib, "nibabel not available")
    def test_load_mesh_gifti(self):
        with tempfile.TemporaryDirectory() as tempdir:
            path = _make_gifti_file(tempdir)
            mesh = LoadMesh()(path)
            self.assertEqual(mesh.shape[0], 4)
            self.assertEqual(mesh.meta[MeshKeys.FACES].shape[0], 4)

    @unittest.skipUnless(has_nib and has_trimesh, "nibabel and trimesh required")
    def test_reference_affine_from_nifti(self):
        affine = np.diag([2.0, 2.0, 2.0, 1.0]).astype(np.float64)
        with tempfile.TemporaryDirectory() as tempdir:
            nifti_path = os.path.join(tempdir, "ref.nii.gz")
            nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), affine), nifti_path)
            path = _make_trimesh_files(tempdir)["stl"]
            mesh = LoadMesh(reference_affine=nifti_path)(path)
            self.assertTrue(np.allclose(mesh.affine, affine))
            self.assertEqual(mesh.meta[MeshMetaKeys.SPACE], "RAS")
            self.assertEqual(mesh.meta["vertex_space"], "voxel")

    @unittest.skipUnless(has_nib and has_trimesh, "nibabel and trimesh required")
    def test_to_nifti_voxel_space(self):
        affine = np.diag([2.0, 2.0, 2.0, 1.0]).astype(np.float64)
        with tempfile.TemporaryDirectory() as tempdir:
            nifti_path = os.path.join(tempdir, "ref.nii.gz")
            nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), affine), nifti_path)
            path = _make_trimesh_files(tempdir)["stl"]
            mesh_world = LoadMesh()(path)
            mesh_voxel = LoadMesh(reference_affine=nifti_path)(path)
            expected = mesh_world.numpy() / 2.0
            self.assertTrue(np.allclose(mesh_voxel.numpy(), expected, atol=1e-5))

    def test_inverse_affine_matches_notebook_style(self):
        affine = np.array(
            [
                [-1.0, 0.0, 0.0, 100.0],
                [0.0, 1.0, 0.0, -50.0],
                [0.0, 0.0, 1.5, 20.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        vertices_xyz = np.array(
            [[100.0, -50.0, 20.0], [99.0, -49.0, 21.5], [101.0, -51.0, 23.0]],
            dtype=np.float64,
        )
        inv_affine = np.linalg.inv(affine)
        n = vertices_xyz.shape[0]
        hom = np.hstack((vertices_xyz, np.ones((n, 1))))
        expected = (inv_affine @ hom.T).T[:, :3]
        out = apply_inverse_affine_to_vertices(vertices_xyz, affine)
        self.assertTrue(np.allclose(out, expected, atol=1e-6))

    @unittest.skipUnless(has_nib and has_trimesh, "nibabel and trimesh required")
    def test_inverse_affine_round_trip(self):
        affine = np.array(
            [
                [0.0, -1.0, 0.0, 120.0],
                [1.0, 0.0, 0.0, -80.0],
                [0.0, 0.0, 1.2, 15.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        with tempfile.TemporaryDirectory() as tempdir:
            nifti_path = os.path.join(tempdir, "ref.nii.gz")
            nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), affine), nifti_path)
            path = _make_trimesh_files(tempdir)["stl"]
            mesh_world = LoadMesh()(path).numpy()
            mesh_voxel = LoadMesh(reference_affine=nifti_path)(path).numpy()
            n = mesh_voxel.shape[0]
            hom = np.hstack((mesh_voxel, np.ones((n, 1))))
            recovered = (affine @ hom.T).T[:, :3]
            self.assertTrue(np.allclose(recovered, mesh_world, atol=1e-4))

    def test_resolve_reference_affine_array(self):
        aff = np.eye(4)
        out = resolve_reference_affine(aff)
        self.assertTrue(np.allclose(out, aff))

    @unittest.skipUnless(has_nib, "nibabel not available")
    def test_resolve_reference_affine_metatensor(self):
        aff = np.diag([1.5, 1.5, 1.5, 1.0])
        img = MetaTensor(torch.zeros(1, 4, 4, 4), affine=aff)
        out = resolve_reference_affine(img)
        self.assertTrue(np.allclose(out, aff))


class TestLoadMeshd(unittest.TestCase):
    @unittest.skipUnless(has_nib and has_trimesh, "nibabel and trimesh required")
    def test_compose_with_reference_image(self):
        affine = np.diag([1.0, 1.0, 1.0, 1.0]).astype(np.float64)
        with tempfile.TemporaryDirectory() as tempdir:
            image_path = os.path.join(tempdir, "mri.nii.gz")
            mesh_path = _make_trimesh_files(tempdir)["ply"]
            nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine), image_path)
            data = {"image": image_path, "mesh": mesh_path}
            transforms = Compose(
                [
                    LoadImaged(keys="image", image_only=True),
                    LoadMeshd(keys="mesh", reference_affine_key="image"),
                ]
            )
            out = transforms(data)
            self.assertIsInstance(out["image"], MetaTensor)
            self.assertIsInstance(out["mesh"], MetaTensor)
            self.assertTrue(np.allclose(out["mesh"].affine, affine))
            self.assertEqual(out["mesh"].meta["vertex_space"], "voxel")
            self.assertIn(MeshKeys.FACES, out["mesh"].meta)


if __name__ == "__main__":
    unittest.main()
