"""Two-stream I3D features with RAFT optical flow.

The networks, their weights and the preprocessing come from the
``third_party/video_features`` submodule. Only the windowing is ours, so that the
features line up with the other extractors.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms as T
from tqdm import tqdm

from ..data import open_video
from ..utils import get_device
from . import snippet_indices

RGB_WEIGHTS = "models/i3d/checkpoints/i3d_rgb.pt"
FLOW_WEIGHTS = "models/i3d/checkpoints/i3d_flow.pt"
RAFT_WEIGHTS = "models/raft/checkpoints/raft-sintel.pth"


class _Extractor:
    def __init__(self, repo: Path, device: torch.device):
        missing = [
            f
            for f in (RGB_WEIGHTS, FLOW_WEIGHTS, RAFT_WEIGHTS)
            if not (repo / f).exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"{repo} lacks {missing}. Run `git submodule update --init`."
            )
        # video_features is not a package; its modules import from its root.
        if str(repo.resolve()) not in sys.path:
            sys.path.append(str(repo.resolve()))
        from models.i3d.i3d_src.i3d_net import I3D
        from models.raft.raft_src.raft import RAFT, InputPadder
        from models.transforms import (
            Clamp,
            PermuteAndUnsqueeze,
            PILToTensor,
            ResizeImproved,
            ScaleTo1_1,
            TensorCenterCrop,
            ToFloat,
            ToUInt8,
        )

        def load(model, weights):
            state = torch.load(repo / weights, map_location="cpu", weights_only=True)
            # RAFT was saved from a DataParallel wrapper.
            model.load_state_dict(
                {k.removeprefix("module."): v for k, v in state.items()}
            )
            return model.to(device).eval()

        self.device = device
        self.padder = InputPadder
        self.rgb = load(I3D(num_classes=400, modality="rgb"), RGB_WEIGHTS)
        self.flow = load(I3D(num_classes=400, modality="flow"), FLOW_WEIGHTS)
        self.raft = load(RAFT(), RAFT_WEIGHTS)
        self.resize = T.Compose(
            [T.ToPILImage(), ResizeImproved(256), PILToTensor(), ToFloat()]
        )
        self.rgb_transform = T.Compose(
            [TensorCenterCrop(224), ScaleTo1_1(), PermuteAndUnsqueeze()]
        )
        self.flow_transform = T.Compose(
            [
                TensorCenterCrop(224),
                Clamp(-20, 20),
                ToUInt8(),
                ScaleTo1_1(),
                PermuteAndUnsqueeze(),
            ]
        )

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """[T + 1, H, W, 3] frames -> [1, 2048] RGB and flow features."""
        frames = torch.stack([self.resize(f) for f in frames]).to(self.device)
        padded = self.padder(frames.shape).pad(frames)
        flow = self.raft(padded[:-1], padded[1:])
        features = [
            self.rgb(self.rgb_transform(frames[:-1]), features=True),
            self.flow(self.flow_transform(flow), features=True),
        ]
        return torch.cat(features, dim=1).cpu().numpy()


@torch.no_grad()
def extract(
    videos: dict[str, Path],
    repo: Path,
    out_dir: Path,
    *,
    device_name: str | None = None,
    overwrite: bool = False,
) -> None:
    """Save one [num_snippets, 2048] array per video to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    extractor = _Extractor(repo, get_device(device_name))
    for video_id, path in tqdm(videos.items(), desc="I3D features"):
        out = out_dir / f"{video_id}.npy"
        if out.exists() and not overwrite:
            continue
        reader = open_video(path)
        # One frame more than a snippet: flow is computed between neighbours.
        features = [
            extractor(reader.get_batch(indices).asnumpy())
            for indices in snippet_indices(len(reader), extra=1)
        ]
        np.save(out, np.vstack(features))
