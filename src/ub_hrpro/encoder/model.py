"""Construction of the VideoMAE v2 backbone."""

from pathlib import Path

import torch

from ..config import SNIPPET_FRAMES
from . import vit


def load_state(path: Path) -> dict:
    """Read the model weights from the checkpoint formats used by VideoMAE v2."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "model", "module"):
        if key in ckpt:
            return ckpt[key]
    return ckpt


def build_backbone(name: str, checkpoint: Path) -> vit.VisionTransformer:
    model = vit.MODELS[name](
        img_size=224,
        num_classes=710,
        all_frames=SNIPPET_FRAMES,
        tubelet_size=2,
        drop_path_rate=0.3,
        use_mean_pooling=True,
    )
    missing, unexpected = model.load_state_dict(load_state(checkpoint), strict=False)
    # Without this check a mismatched checkpoint silently leaves random weights.
    missing = [k for k in missing if not k.startswith("head.")]
    if missing:
        raise RuntimeError(
            f"{checkpoint} lacks {len(missing)} weights of {name}, e.g. {missing[:3]}"
        )
    if unexpected:
        print(f"Ignored {len(unexpected)} entries of {checkpoint}")
    return model
