"""Snippet features from the VideoMAE v2 encoder."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ..config import SNIPPET_FRAMES
from ..data import open_video
from ..encoder.model import build_backbone
from ..utils import get_device


def snippet_indices(num_frames: int) -> list[np.ndarray]:
    """Non-overlapping windows; a video shorter than one window is padded."""
    return [
        np.minimum(np.arange(start, start + SNIPPET_FRAMES), num_frames - 1)
        for start in range(0, max(num_frames - SNIPPET_FRAMES, 0) + 1, SNIPPET_FRAMES)
    ]


@torch.no_grad()
def extract(
    videos: dict[str, Path],
    checkpoint: Path,
    out_dir: Path,
    *,
    model_name: str = "vit_base_patch16_224",
    device_name: str | None = None,
    overwrite: bool = False,
) -> None:
    """Save one [num_snippets, dim] array per video to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(device_name)
    model = build_backbone(model_name, checkpoint).to(device).eval()

    for video_id, path in tqdm(videos.items(), desc="VideoMAE features"):
        out = out_dir / f"{video_id}.npy"
        if out.exists() and not overwrite:
            continue
        reader = open_video(path)
        features = []
        for indices in snippet_indices(len(reader)):
            frames = torch.from_numpy(reader.get_batch(indices).asnumpy())
            clip = frames.permute(3, 0, 1, 2).float() / 255
            clip = F.interpolate(
                clip, size=(224, 224), mode="bilinear", align_corners=False
            )
            feature = model.forward_features(clip.unsqueeze(0).to(device))
            features.append(feature.cpu().numpy())
        np.save(out, np.vstack(features))
