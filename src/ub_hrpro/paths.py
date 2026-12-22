"""The single on-disk layout shared by every step of the pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetPaths:
    """Layout of ``<data_root>/<dataset>``."""

    root: Path

    @property
    def annotations(self) -> Path:
        return self.root / "annotations.toml"

    def split(self, name: str) -> Path:
        return self.root / f"split_{name}.txt"

    def features(self, name: str) -> Path:
        return self.root / "features" / name

    # Legacy format only.
    @property
    def ground_truth(self) -> Path:
        return self.root / "gt_full.json"

    @property
    def points(self) -> Path:
        return self.root / "point_labels" / "point_gaussian.csv"
