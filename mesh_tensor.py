class MeshTensor:
    def __init__(self, vertices, faces=None, vertex_normals=None,
                 vertex_attributes=None, meta=None):
        self.vertices = torch.as_tensor(vertices, dtype=torch.float32)   # (N, 3)
        self.faces = torch.as_tensor(faces, dtype=torch.long) if faces is not None else None
        self.vertex_normals = vertex_normals   # (N, 3) optional
        self.vertex_attributes = vertex_attributes or {}
        self.meta = meta or {"coordinate_system": "world", "space": "RAS"}
        self.applied_operations = []

    def apply_affine(self, affine_4x4):
        """Apply 4×4 homogeneous affine to vertices. Normals use inverse-transpose."""
        verts_h = torch.cat([self.vertices, torch.ones(len(self.vertices), 1)], dim=-1)
        self.vertices = (affine_4x4 @ verts_h.T).T[:, :3]
        if self.vertex_normals is not None:
            n_xform = torch.linalg.inv(affine_4x4[:3, :3]).T
            self.vertex_normals = (n_xform @ self.vertex_normals.T).T
            self.vertex_normals = torch.nn.functional.normalize(self.vertex_normals, dim=-1)
        return self
