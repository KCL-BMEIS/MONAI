class MeshReader:
    """Load mesh from file. Returns MeshTensor."""
    SUPPORTED_FORMATS = {".obj", ".ply", ".stl", ".off", ".vtp", ".vtk", ".gii"}

    def verify_suffix(self, filename):
        return Path(filename).suffix.lower() in self.SUPPORTED_FORMATS

    def read(self, filename):
        import trimesh
        self._mesh = trimesh.load(filename, force="mesh")
        return self

    def get_data(self):
        vertices = torch.from_numpy(self._mesh.vertices.astype("float32"))
        faces = torch.from_numpy(self._mesh.faces.astype("int64"))
        normals = torch.from_numpy(self._mesh.vertex_normals.astype("float32"))
        meta = {"filename": str(self._mesh.metadata.get("file_path", "")),
                "coordinate_system": "world"}
        return MeshTensor(vertices, faces, normals, meta=meta)

