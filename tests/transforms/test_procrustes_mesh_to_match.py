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

import unittest

import torch

from monai.data.meta_tensor import MetaTensor
from monai.transforms.spatial.mesh_array import ProcrustesMeshToMatch
from monai.transforms.spatial.mesh_dictionary import ProcrustesMeshToMatchd
from monai.utils import MeshKeys, MetaKeys, optional_import
from tests.test_utils import assert_allclose

_, has_scipy = optional_import("scipy.linalg")


def _make_mesh_pair():
    fixed_vertices = torch.as_tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    rotation = torch.as_tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    translation = torch.as_tensor([2.0, -1.0, 0.5], dtype=torch.float32)
    moving_vertices = (fixed_vertices - translation) @ rotation.T
    faces = torch.as_tensor([[0, 1, 2], [0, 1, 3], [1, 2, 4]], dtype=torch.int64)
    normals = torch.as_tensor([[0.0, 0.0, 1.0]] * len(moving_vertices), dtype=torch.float32)
    fixed = MetaTensor(fixed_vertices, meta={MeshKeys.FACES: faces, MeshKeys.NORMALS: normals})
    moving = MetaTensor(moving_vertices, meta={MeshKeys.FACES: faces.clone(), MeshKeys.NORMALS: normals.clone()})
    return moving, fixed


@unittest.skipUnless(has_scipy, "scipy.linalg required")
class TestProcrustesMeshToMatch(unittest.TestCase):
    def test_array_transform(self):
        moving, fixed = _make_mesh_pair()
        moved = ProcrustesMeshToMatch()(moving, fixed)

        assert_allclose(moved, fixed, atol=1e-5, rtol=1e-5)
        assert_allclose(moved.meta[MeshKeys.FACES], moving.meta[MeshKeys.FACES])
        self.assertEqual(moved.meta[MeshKeys.NORMALS].shape, moving.meta[MeshKeys.NORMALS].shape)
        self.assertIn("procrustes_affine", moved.meta)
        self.assertEqual(moved.meta["procrustes_affine_space"], "world")

    def test_dictionary_transform(self):
        moving, fixed = _make_mesh_pair()
        data = {"moving": moving, "fixed": fixed}

        out = ProcrustesMeshToMatchd(keys="moving", key_dst="fixed")(data)

        assert_allclose(out["moving"], fixed, atol=1e-5, rtol=1e-5)
        assert_allclose(out["moving"].meta[MeshKeys.FACES], moving.meta[MeshKeys.FACES])
        self.assertIs(out["fixed"], fixed)

    def test_reflection_allowed(self):
        fixed_vertices = torch.as_tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        moving_vertices = fixed_vertices.clone()
        moving_vertices[:, 0] *= -1

        moved = ProcrustesMeshToMatch()(moving_vertices, fixed_vertices)

        assert_allclose(moved, fixed_vertices, atol=1e-5, rtol=1e-5)

    def test_reflection_disallowed(self):
        fixed_vertices = torch.as_tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        moving_vertices = fixed_vertices.clone()
        moving_vertices[:, 0] *= -1

        moved = ProcrustesMeshToMatch(allow_reflection=False)(moving_vertices, fixed_vertices)

        self.assertGreater(torch.linalg.norm(moved - fixed_vertices, dim=1).mean(), 0.1)

    def test_metatensor_affine_space(self):
        moving_vertices = torch.as_tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.float32)
        fixed_vertices = torch.as_tensor([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]], dtype=torch.float32)
        moving_affine = torch.diag(torch.as_tensor([0.5, 0.5, 1.0, 1.0]))
        fixed_affine = torch.eye(4)
        moving = MetaTensor(moving_vertices, affine=moving_affine)
        fixed = MetaTensor(fixed_vertices, affine=fixed_affine, meta={"vertex_space": "world"})

        moved = ProcrustesMeshToMatch()(moving, fixed)

        assert_allclose(moved, fixed_vertices, atol=1e-5, rtol=1e-5)
        assert_allclose(moved.affine, fixed_affine, type_test=False)
        self.assertEqual(moved.meta[MetaKeys.AFFINE].shape, torch.Size([4, 4]))
        self.assertEqual(moved.meta["vertex_space"], "world")


if __name__ == "__main__":
    unittest.main()
