"""Third-party pretrained weights, downloaded on first use."""

import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

VIDEOMAE_REPO = "OpenGVLab/VideoMAE2"
# ViT-B distilled from ViT-G, trained on Kinetics-710.
VIDEOMAE_FILE = "distill/vit_b_k710_dl_from_giant.pth"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def videomae_pretrained(weights_dir: Path) -> Path:
    return Path(
        hf_hub_download(
            VIDEOMAE_REPO, VIDEOMAE_FILE, local_dir=weights_dir / "videomae"
        )
    )


def hand_landmarker(weights_dir: Path) -> Path:
    path = weights_dir / "hand_landmarker.task"
    if not path.exists():
        weights_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, partial)
        partial.rename(path)
    return path
