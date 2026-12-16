"""Use raw graph files from the local data directory."""

from pathlib import Path
from torch_geometric import datasets


class LocalFiles:
    @property
    def raw_dir(self):
        return str(Path(self.root).parent / "raw")

    def download(self):
        missing = [str(path) for path in self.raw_paths if not Path(path).is_file()]
        raise FileNotFoundError("Supply the raw files listed in README.md: " + ", ".join(missing))


class Planetoid(LocalFiles, datasets.Planetoid):
    pass


class HeterophilousGraphDataset(LocalFiles, datasets.HeterophilousGraphDataset):
    pass
