class LoadMesh(Transform):
    """Load a mesh file and return a MeshTensor. Integrates with dict pipelines as LoadMeshd."""
    def __init__(self, reader=None):
        self.reader = reader or MeshReader()

    def __call__(self, filename):
        self.reader.read(filename)
        return self.reader.get_data()
