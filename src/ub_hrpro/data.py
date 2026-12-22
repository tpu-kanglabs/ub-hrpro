"""Dataset download, preparation and loading."""

import csv
import json
import random
import tomllib
from dataclasses import dataclass
from pathlib import Path

import decord
from huggingface_hub import snapshot_download

from .paths import DatasetPaths

SPLITS = ("train", "test")


def download(paths: DatasetPaths, repo_id: str, revision: str | None) -> None:
    """Download the continuous videos and annotations from the Hugging Face Hub."""
    snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=paths.root,
        # Isolated clips are not used by the localization pipeline.
        ignore_patterns=["isolated/*", "syllables/*"],
    )


def _ground_truth_from_toml(path: Path) -> dict:
    with path.open("rb") as f:
        videos = tomllib.load(f)
    return {
        video_id: {
            "duration": float(info["duration"]),
            "fps": float(info["fps"]),
            "annotations": [
                {k: ann[k] for k in ("label", "label_id", "segment")}
                for ann in info.get("annotations", [])
            ],
        }
        for video_id, info in videos.items()
    }


def _read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _usable_videos(paths: DatasetPaths, database: dict) -> list[str]:
    """Annotated videos, limited to the downloaded ones if there are any."""
    ids = [v for v, info in database.items() if info["annotations"]]
    available = {p.stem for p in paths.root.rglob("*.mp4")}
    if not available:
        return ids
    found = [v for v in ids if v in available]
    if len(found) < len(ids):
        print(
            f"Warning: skipping {len(ids) - len(found)} annotated videos without file"
        )
    return found


def _make_split(
    video_ids: list[str],
    test_ratio: float,
    seed: int,
    split_from: Path | None,
) -> dict[str, list[str]]:
    if split_from is not None:
        reference = json.loads(split_from.read_text())
        split = {}
        for name in SPLITS:
            split[name] = [v for v in reference[name] if v in video_ids]
            missing = len(reference[name]) - len(split[name])
            if missing:
                print(f"Warning: {missing} {name} videos of {split_from} are unknown")
        return split
    shuffled = sorted(video_ids)
    random.Random(seed).shuffle(shuffled)
    num_test = max(1, round(len(shuffled) * test_ratio))
    return {"train": sorted(shuffled[num_test:]), "test": sorted(shuffled[:num_test])}


def prepare(
    paths: DatasetPaths,
    *,
    test_ratio: float = 0.1,
    seed: int = 0,
    split_from: Path | None = None,
    force: bool = False,
) -> None:
    """Derive the ground truth, split files and point labels.

    Existing files are kept so that hand-made splits or point labels are never
    silently replaced. ``force`` regenerates them.
    """
    if force or not paths.ground_truth.exists():
        if not paths.annotations.exists():
            raise FileNotFoundError(
                f"{paths.annotations} not found. Run `ub-hrpro data download` first."
            )
        database = _ground_truth_from_toml(paths.annotations)
        paths.ground_truth.write_text(json.dumps({"database": database}, indent=2))
        print(f"Wrote {paths.ground_truth} ({len(database)} videos)")
    database = load_ground_truth(paths)

    existing = [paths.split(name).exists() for name in SPLITS]
    if force or split_from is not None or not any(existing):
        split = _make_split(
            _usable_videos(paths, database), test_ratio, seed, split_from
        )
        for name, ids in split.items():
            paths.split(name).write_text("".join(f"{v}\n" for v in ids))
            print(f"Wrote {paths.split(name)} ({len(ids)} videos)")
    elif not all(existing):
        raise FileNotFoundError(f"Only one of the split files exists in {paths.root}")

    if force or not paths.points.exists():
        write_points(paths, database)
        print(f"Wrote {paths.points}")


def write_points(paths: DatasetPaths, database: dict) -> None:
    """Use the central frame of every annotated segment as its point label."""
    with paths.points.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["class", "class_index", "start_frame", "stop_frame", "video_id", "point"]
        )
        for video_id, info in database.items():
            for ann in info["annotations"]:
                start, stop = ann["segment(frames)"]
                writer.writerow(
                    [
                        ann["label"],
                        ann["label_id"],
                        int(start),
                        int(stop),
                        video_id,
                        int((start + stop) / 2),
                    ]
                )


def load_ground_truth(paths: DatasetPaths) -> dict:
    """Return the ground truth database, with segments in seconds and frames."""
    database = json.loads(paths.ground_truth.read_text())["database"]
    for info in database.values():
        for ann in info["annotations"]:
            ann.setdefault("segment(frames)", [t * info["fps"] for t in ann["segment"]])
    return database


@dataclass
class Annotations:
    """Everything the training and evaluation code needs to know about a dataset."""

    paths: DatasetPaths
    database: dict
    splits: dict[str, list[str]]
    # video id -> [(frame, class name)], sorted by frame
    points: dict[str, list[tuple[float, str]]]
    class_names: list[str]

    @property
    def class_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.class_names)}

    @classmethod
    def load(cls, paths: DatasetPaths) -> "Annotations":
        required = [
            paths.ground_truth,
            paths.points,
            *(paths.split(name) for name in SPLITS),
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing {', '.join(missing)}. Run `ub-hrpro data prepare` first."
            )

        database = load_ground_truth(paths)
        splits = {name: _read_ids(paths.split(name)) for name in SPLITS}

        points: dict[str, list[tuple[float, str]]] = {}
        with paths.points.open(newline="") as f:
            for row in csv.DictReader(f):
                points.setdefault(row["video_id"], []).append(
                    (float(row["point"]), row["class"])
                )
        for video_points in points.values():
            video_points.sort(key=lambda p: p[0])

        # Classes present in the dataset, ordered by their label id.
        label_ids = {
            ann["label"]: ann["label_id"]
            for info in database.values()
            for ann in info["annotations"]
        }
        class_names = sorted(label_ids, key=label_ids.__getitem__)
        return cls(paths, database, splits, points, class_names)


def find_videos(paths: DatasetPaths, video_ids: list[str]) -> dict[str, Path]:
    """Locate ``<video_id>.mp4`` anywhere below the dataset directory."""
    available = {p.stem: p for p in sorted(paths.root.rglob("*.mp4"))}
    missing = [v for v in video_ids if v not in available]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} videos not found under {paths.root}, e.g. {missing[:3]}"
        )
    return {v: available[v] for v in video_ids}


def open_video(path: Path) -> decord.VideoReader:
    return decord.VideoReader(str(path), num_threads=1, ctx=decord.cpu(0))
