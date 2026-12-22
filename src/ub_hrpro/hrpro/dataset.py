"""Snippet features with video- and point-level labels."""

import random
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..config import SNIPPET_FRAMES
from ..data import Annotations


class SnippetFeatures(Dataset):
    """One video per item, for stage 1.

    ``features`` names a directory in ``data/<dataset>/features``; several names
    joined with ``+`` are concatenated along the feature dimension.
    """

    def __init__(self, annotations: Annotations, split: str, features: str):
        self.annotations = annotations
        self.split = split
        self.ids = annotations.splits[split]
        self.dirs = [self._feature_dir(name) for name in features.split("+")]
        for directory in self.dirs:
            missing = [v for v in self.ids if not (directory / f"{v}.npy").exists()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} feature files missing in {directory}, "
                    f"e.g. {missing[:3]}. Run `ub-hrpro extract` first."
                )

    def _feature_dir(self, name: str) -> Path:
        directory = self.annotations.paths.features(name)
        # The legacy layout kept its features in features/{train,test}.
        legacy = self.annotations.format == "legacy" and name == "videomae"
        if legacy and not directory.exists():
            return self.annotations.paths.features(self.split)
        return directory

    def _load(self, video_id: str) -> np.ndarray:
        arrays = [np.load(d / f"{video_id}.npy") for d in self.dirs]
        lengths = [len(a) for a in arrays]
        # Decoders can disagree by a frame, which changes the count by one.
        if max(lengths) - min(lengths) > 1:
            raise ValueError(
                f"Features of {video_id} have different lengths {lengths}; they "
                "must be extracted with one row per snippet."
            )
        joined = np.concatenate([a[: min(lengths)] for a in arrays], axis=1)
        return joined.astype(np.float32)

    @property
    def feature_dim(self) -> int:
        return self._load(self.ids[0]).shape[1]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        video_id = self.ids[idx]
        info = self.annotations.database[video_id]
        features = self._load(video_id)
        class_index = self.annotations.class_index

        vid_label = np.zeros(len(class_index), dtype=np.float32)
        for ann in info["annotations"]:
            vid_label[class_index[ann["label"]]] = 1.0

        point_label = np.zeros((len(features), len(class_index)), dtype=np.float32)
        for frame, label in self.annotations.points.get(video_id, []):
            snippet = int(frame // SNIPPET_FRAMES)
            if snippet < len(features):
                point_label[snippet, class_index[label]] = 1

        return dict(
            data=features,
            vid_label=vid_label,
            point_label=point_label,
            vid_name=video_id,
            fps=info["fps"],
        )


class ProposalDataset(Dataset):
    """Features plus the stage 1 proposals (in snippet units), for stage 2."""

    def __init__(
        self,
        snippets: SnippetFeatures,
        proposals: dict,
        train: bool,
        max_proposal: int,
    ):
        self.snippets = snippets
        self.train = train
        self.max_proposal = max_proposal
        class_index = snippets.annotations.class_index

        self.proposals = {}
        for video_id in snippets.ids:
            # seconds -> snippets
            t_factor = snippets.annotations.database[video_id]["fps"] / SNIPPET_FRAMES
            video = proposals[video_id]
            positive = [
                [
                    round(p[0] * t_factor, 3),
                    round(p[1] * t_factor, 3),
                    p[2],
                    class_index[label],
                ]
                for label, props in video["PP"].items()
                for p in props
            ]
            entry = {
                "PP": np.array(positive or [[0, 0, 0, 0]], dtype=np.float64),
                "t_factor": t_factor,
            }
            if train:
                reliable = [
                    [round(p[0] * t_factor, 3), round(p[1] * t_factor, 3), p[2]]
                    for props in video["RP"].values()
                    for p in props
                    if p is not None
                ]
                entry["RP"] = np.array(reliable or [[0, 0, 0]], dtype=np.float64)
                entry["NP"] = np.array(video["NP"], dtype=np.float64).reshape(-1, 3)
            self.proposals[video_id] = entry

    def __len__(self):
        return len(self.snippets)

    def __getitem__(self, idx):
        sample = self.snippets[idx]
        entry = self.proposals[sample["vid_name"]]
        item = dict(
            vid_name=sample["vid_name"],
            data=sample["data"],
            t_factor=entry["t_factor"],
            proposals=entry["PP"],
        )
        if self.train:
            proposals = np.concatenate((entry["PP"][:, :3], entry["NP"]), axis=0)
            if len(proposals) > self.max_proposal:
                proposals = proposals[
                    random.sample(range(len(proposals)), self.max_proposal)
                ]
            item.update(proposals=proposals, pseudo_label=entry["RP"])
        return item

    @staticmethod
    def collate_fn(batch):
        return {key: [sample[key] for sample in batch] for key in batch[0]}
