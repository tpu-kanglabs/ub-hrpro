"""Point-centred clips for contrastive training of the encoder."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

from ..config import SNIPPET_FRAMES
from ..data import open_video


def get_augmentations(image_size: tuple[int, int] = (224, 224)):
    """Two distinct augmentations tuned for sign language videos."""
    spatial1 = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05
            ),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.4),
            transforms.RandomRotation(degrees=5),
            transforms.RandomGrayscale(p=0.1),
        ]
    )
    spatial2 = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02
            ),
            transforms.RandomApply([transforms.GaussianBlur(5)], p=0.6),
            transforms.RandomRotation(degrees=10),
            transforms.RandomSolarize(threshold=160, p=0.1),
        ]
    )
    return spatial1, spatial2


def augment_clip(clip: torch.Tensor, spatial, size: int = 224) -> torch.Tensor:
    """Turn a [T, H, W, C] uint8 clip into an augmented [C, T, H, W] float clip."""
    clip = clip.permute(3, 0, 1, 2).float() / 255.0
    clip = F.interpolate(
        clip,
        scale_factor=size / min(clip.shape[-2:]),
        mode="bilinear",
        align_corners=False,
    )
    to_pil, to_tensor = transforms.ToPILImage(), transforms.ToTensor()
    frames = [to_tensor(spatial(to_pil(f))) for f in clip.permute(1, 0, 2, 3)]
    return torch.stack(frames, dim=1)


def _overlap_weight(start: int, end: int, annotations: list[dict]) -> float:
    overlap = 0
    for ann in annotations:
        a0, a1 = ann["segment(frames)"]
        overlap += max(0, min(end, a1) - max(start, a0))
    return overlap / (end - start)


def build_snippets_and_sampler(database: dict, video_ids: list[str]):
    """Return (video id, centre frame, label id) triplets and their sampler."""
    half = SNIPPET_FRAMES // 2
    snippets = []
    weights = []
    for video_id in video_ids:
        info = database[video_id]
        video_len = int(info["duration"] * info["fps"])
        for ann in info["annotations"]:
            start, end = ann["segment(frames)"]
            center = int((start + end) / 2)
            for offset in (-half // 2, 0, half // 2):
                c = max(half, min(center + offset, video_len - half))
                snippets.append((video_id, c, ann["label_id"]))
                weight = _overlap_weight(c - half, c + half, info["annotations"])
                sigma = half / 2
                weights.append(weight * math.exp(-(offset**2) / (2 * sigma**2)))

    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return snippets, sampler


class SnippetDataset(Dataset):
    """Two augmented views of the clip around a point, with its label."""

    def __init__(self, snippets: list, videos: dict[str, Path]):
        self.snippets = snippets
        self.videos = videos
        self.aug1, self.aug2 = get_augmentations()

    def __len__(self):
        return len(self.snippets)

    def __getitem__(self, idx):
        video_id, center, label = self.snippets[idx]
        reader = open_video(self.videos[video_id])
        start = center - SNIPPET_FRAMES // 2
        # Frames outside of the video repeat its first or last frame.
        indices = np.clip(np.arange(start, start + SNIPPET_FRAMES), 0, len(reader) - 1)
        clip = torch.from_numpy(reader.get_batch(indices).asnumpy())
        v1 = augment_clip(clip, self.aug1)
        v2 = augment_clip(clip, self.aug2)
        return v1, v2, torch.tensor(label, dtype=torch.long)
