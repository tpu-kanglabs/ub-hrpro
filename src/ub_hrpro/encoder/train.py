"""SimCLR-style point-supervised contrastive learning with a memory bank."""

from pathlib import Path

import torch
import torch.nn.functional as F
from schedulefree import RAdamScheduleFree
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..config import EncoderConfig
from ..data import Annotations, find_videos
from ..utils import get_device, set_seed
from .dataset import SnippetDataset, build_snippets_and_sampler
from .model import build_backbone

FEATURE_DIM = 512


class MemoryBank:
    """Label-aware circular buffer of past projections."""

    def __init__(self, size: int, dim: int, device: torch.device):
        self.features = F.normalize(torch.randn(size, dim), dim=1).to(device)
        self.labels = torch.full((size,), -1, dtype=torch.long, device=device)
        self.ptr = 0

    @torch.no_grad()
    def push(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        size = self.features.size(0)
        index = (torch.arange(len(features), device=labels.device) + self.ptr) % size
        self.features[index] = F.normalize(features.float(), dim=1)
        self.labels[index] = labels
        self.ptr = (self.ptr + len(features)) % size

    def sample(self, num: int) -> tuple[torch.Tensor, torch.Tensor]:
        num = min(num, self.features.size(0))
        index = torch.randint(0, self.features.size(0), (num,))
        index = index.to(self.features.device)
        return self.features[index], self.labels[index]


def contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    labels: torch.Tensor,
    bank_feats: torch.Tensor,
    bank_lbls: torch.Tensor,
    temperature: float,
):
    """Supervised contrastive loss over the batch and memory bank samples."""
    features = torch.cat([z1, z2, bank_feats], dim=0)
    lbls = torch.cat([labels, labels, bank_lbls], dim=0)
    features = F.normalize(features, dim=1)

    sim = torch.matmul(features, features.T) / temperature
    max_sim, _ = torch.max(sim, dim=1, keepdim=True)
    logits = sim - max_sim.detach()

    identity = torch.eye(lbls.size(0), device=features.device)
    positives = (lbls.unsqueeze(1) == lbls.unsqueeze(0)).float() - identity
    exp_logits = torch.exp(logits) * (1 - identity)
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

    pos_counts = positives.sum(1)
    mean_log_prob = (positives * log_prob).sum(1) / pos_counts.clamp(min=1)

    valid = pos_counts > 0
    if valid.any():
        return -mean_log_prob[valid].mean()
    return torch.tensor(0.0, device=features.device)


def build_projector(in_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, 1024),
        nn.BatchNorm1d(1024),
        nn.ReLU(inplace=True),
        nn.Dropout(0.1),
        nn.Linear(1024, FEATURE_DIM),
        nn.BatchNorm1d(FEATURE_DIM, affine=False),
    )


def train_encoder(
    cfg: EncoderConfig,
    annotations: Annotations,
    pretrained: Path,
    out_dir: Path,
    device_name: str | None = None,
) -> Path:
    """Train on the training split and return the path of the final checkpoint."""
    set_seed(cfg.seed)
    device = get_device(device_name)
    amp = device.type == "cuda"

    train_ids = annotations.splits["train"]
    snippets, sampler = build_snippets_and_sampler(annotations.database, train_ids)
    loader = DataLoader(
        SnippetDataset(snippets, find_videos(annotations.paths, train_ids)),
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=amp,
        drop_last=True,
    )
    if len(loader) == 0:
        raise ValueError(f"Fewer snippets than batch_size={cfg.batch_size}")

    model = build_backbone(cfg.model, pretrained).to(device).train()
    projector = build_projector(model.num_features).to(device)
    bank = MemoryBank(cfg.bank_size, FEATURE_DIM, device)
    scaler = GradScaler(enabled=amp)
    optimizer = RAdamScheduleFree(
        [
            {"params": model.parameters(), "lr": cfg.lr_model},
            {"params": projector.parameters(), "lr": cfg.lr_proj},
        ]
    )

    def features(x: torch.Tensor) -> torch.Tensor:
        x = x.requires_grad_()
        return checkpoint(model.forward_features, x, use_reentrant=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(out_dir / "tensorboard")
    latest = out_dir / "encoder.pth"
    for epoch in range(1, cfg.epochs + 1):
        total_loss = 0.0
        optimizer.train()
        for v1, v2, labels in tqdm(loader, desc=f"Epoch {epoch}/{cfg.epochs}"):
            v1, v2, labels = v1.to(device), v2.to(device), labels.to(device)
            with autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                z1, z2 = projector(features(v1)), projector(features(v2))
                bank.push(torch.cat([z1, z2]).detach(), torch.cat([labels, labels]))
                bank_feats, bank_lbls = bank.sample(cfg.num_negatives)
                loss = contrastive_loss(
                    z1, z2, labels, bank_feats, bank_lbls, cfg.temperature
                )

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        writer.add_scalar("loss", total_loss / len(loader), epoch)

        if epoch % cfg.save_interval == 0 or epoch == cfg.epochs:
            # Schedule-free optimizers hold the weights to evaluate in eval mode.
            optimizer.eval()
            state = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "config": cfg.model_dump(),
            }
            torch.save(state, out_dir / f"encoder_epoch{epoch}.pth")
            torch.save(state, latest)
            print(f"Saved checkpoint: {out_dir / f'encoder_epoch{epoch}.pth'}")
    writer.close()
    return latest
