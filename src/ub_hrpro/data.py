"""Dataset download and loading.

Two layouts of ``data/<dataset>`` are understood:

``toml``
    The current ub-MOJI release: ``annotations.toml`` next to the videos. Point
    labels and the split are derived in memory.
``legacy``
    ``gt_full.json``, ``split_{train,test}.txt`` and
    ``point_labels/point_gaussian.csv``, as used for the paper.
"""

import csv
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import decord
from huggingface_hub import snapshot_download

from .config import DataConfig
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


@dataclass
class Annotations:
    """Everything the training and evaluation code needs to know about a dataset."""

    paths: DatasetPaths
    format: str
    # video id -> {"fps", "duration", "annotations"}
    database: dict
    splits: dict[str, list[str]]
    # video id -> [(frame, class name)], sorted by frame
    points: dict[str, list[tuple[float, str]]]
    class_names: list[str]

    @property
    def class_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.class_names)}

    @classmethod
    def load(cls, paths: DatasetPaths, cfg: DataConfig | None = None) -> "Annotations":
        cfg = cfg or DataConfig()
        fmt = cfg.format
        if fmt == "auto":
            if paths.annotations.exists():
                fmt = "toml"
            elif paths.ground_truth.exists():
                fmt = "legacy"
            else:
                raise FileNotFoundError(
                    f"Neither {paths.annotations} nor {paths.ground_truth} exists. "
                    "Run `ub-hrpro data download` first."
                )
        return _load_toml(paths, cfg) if fmt == "toml" else _load_legacy(paths, cfg)


def _with_frames(database: dict) -> dict:
    for info in database.values():
        for ann in info["annotations"]:
            ann.setdefault("segment(frames)", [t * info["fps"] for t in ann["segment"]])
    return database


def _class_names(database: dict, max_label_id: int | None = None) -> list[str]:
    """Labels of the dataset ordered by their label id."""
    label_ids = {
        ann["label"]: ann["label_id"]
        for info in database.values()
        for ann in info["annotations"]
        if max_label_id is None or ann["label_id"] <= max_label_id
    }
    return sorted(label_ids, key=label_ids.__getitem__)


def _read_split_files(paths: DatasetPaths) -> dict[str, list[str]] | None:
    existing = [paths.split(name).exists() for name in SPLITS]
    if not any(existing):
        return None
    if not all(existing):
        raise FileNotFoundError(f"Only one of the split files exists in {paths.root}")
    return {
        name: [s.strip() for s in paths.split(name).read_text().split() if s.strip()]
        for name in SPLITS
    }


def read_toml_database(path: Path) -> dict:
    with path.open("rb") as f:
        videos = tomllib.load(f)
    return _with_frames(
        {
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
    )


def participant_id(video_id: str) -> int:
    """Participant of a ``{content}_{participant}_{yyyymm}_{take}`` video id."""
    parts = video_id.rsplit("_", 3)
    if len(parts) != 4 or not parts[1].isdigit():
        raise ValueError(
            f"Cannot read a participant from {video_id!r}; provide split_train.txt "
            "and split_test.txt instead."
        )
    return int(parts[1])


def _split_by_participant(ids: list[str], cfg: DataConfig) -> dict[str, list[str]]:
    participants = {v: participant_id(v) for v in ids}
    unknown = set(cfg.test_participants) - set(participants.values())
    if unknown:
        raise ValueError(
            f"No video of test participants {sorted(unknown)}; the dataset has "
            f"{sorted(set(participants.values()))}. Set data.test_participants."
        )
    held_out = set(cfg.test_participants)
    skipped = held_out | set(cfg.exclude_participants)
    return {
        "train": [v for v in ids if participants[v] not in skipped],
        "test": [v for v in ids if participants[v] in held_out],
    }


def _load_toml(paths: DatasetPaths, cfg: DataConfig) -> Annotations:
    database = read_toml_database(paths.annotations)
    class_names = _class_names(database, cfg.max_label_id)

    # Videos that have no annotation are never used. Whole videos are dropped
    # for max_label_id: an unlabelled gesture would count as background.
    ids = sorted(
        v
        for v, info in database.items()
        if info["annotations"]
        and (
            cfg.max_label_id is None
            or all(a["label_id"] <= cfg.max_label_id for a in info["annotations"])
        )
    )
    # Some annotated videos are not public; skip them once videos are present.
    available = {p.stem for p in paths.root.rglob("*.mp4")}
    if available:
        ids = [v for v in ids if v in available]

    splits = _read_split_files(paths)
    if splits is None:
        splits = _split_by_participant(ids, cfg)
    else:
        usable = set(ids)
        for name, listed in splits.items():
            splits[name] = [v for v in listed if v in usable]
            if len(splits[name]) < len(listed):
                print(
                    f"Warning: {len(listed) - len(splits[name])} videos of "
                    f"{paths.split(name)} are not usable and were skipped"
                )
    empty = [name for name in SPLITS if not splits[name]]
    if empty:
        raise ValueError(f"The {' and '.join(empty)} split of {paths.root} is empty")

    points = {
        video_id: sorted(
            (int(sum(a["segment(frames)"]) / 2), a["label"])
            for a in database[video_id]["annotations"]
        )
        for video_id in ids
    }
    return Annotations(paths, "toml", database, splits, points, class_names)


def _load_legacy(paths: DatasetPaths, cfg: DataConfig) -> Annotations:
    if cfg.max_label_id is not None:
        raise ValueError("data.max_label_id is not supported by the legacy format")
    splits = _read_split_files(paths)
    missing = [p for p in (paths.ground_truth, paths.points) if not p.exists()]
    if splits is None:
        missing += [paths.split(name) for name in SPLITS]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(map(str, missing))}")

    database = _with_frames(json.loads(paths.ground_truth.read_text())["database"])
    points: dict[str, list[tuple[float, str]]] = {}
    with paths.points.open(newline="") as f:
        for row in csv.DictReader(f):
            points.setdefault(row["video_id"], []).append(
                (float(row["point"]), row["class"])
            )
    for video_points in points.values():
        video_points.sort(key=lambda p: p[0])
    return Annotations(
        paths, "legacy", database, splits, points, _class_names(database)
    )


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
