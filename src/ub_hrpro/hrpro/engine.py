"""Training and evaluation of the two HR-Pro stages.

Everything is written to one run directory::

    stage1.pt  stage2.pt  proposals.json  predictions_stage{1,2}.json
    metrics.json  config.yaml  tensorboard/
"""

import json
from itertools import chain, repeat
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..config import HRProConfig
from ..data import SPLITS, Annotations
from ..utils import get_device, set_seed
from . import proposals as P
from .dataset import ProposalDataset, SnippetFeatures
from .inference import predict_instances, predict_snippets
from .instance_model import InstanceModel
from .metrics import evaluate, format_metrics
from .snippet_model import SnippetModel


class Trainer:
    def __init__(
        self,
        cfg: HRProConfig,
        annotations: Annotations,
        features: str,
        run_dir: Path,
        device_name: str | None = None,
    ):
        self.cfg = cfg
        self.annotations = annotations
        self.run_dir = run_dir
        self.device = get_device(device_name)
        set_seed(cfg.seed)
        self.data = {s: SnippetFeatures(annotations, s, features) for s in SPLITS}
        self.feature_dim = self.data["train"].feature_dim
        if self.feature_dim % cfg.rab_heads:
            # e.g. 788 = 768 (VideoMAE) + 20 (angles) cannot be split in 8 heads.
            heads = max(
                h for h in range(1, cfg.rab_heads + 1) if self.feature_dim % h == 0
            )
            print(
                f"Using {heads} attention heads instead of {cfg.rab_heads}: the "
                f"feature dimension of '{features}' is {self.feature_dim}"
            )
            self.cfg = cfg = cfg.model_copy(update={"rab_heads": heads})
        run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ helpers
    def _snippet_model(self, checkpoint: Path | None = None) -> SnippetModel:
        model = SnippetModel(
            self.cfg, self.feature_dim, len(self.annotations.class_names)
        )
        if checkpoint is not None:
            self._load(model, checkpoint)
        return model.to(self.device)

    def _instance_model(self, checkpoint: Path | None = None) -> InstanceModel:
        model = InstanceModel(self.cfg, self.feature_dim)
        if checkpoint is not None:
            self._load(model, checkpoint)
        return model.to(self.device)

    @staticmethod
    def _load(model: torch.nn.Module, checkpoint: Path) -> None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

    def _save_json(self, name: str, content: dict) -> None:
        (self.run_dir / name).write_text(json.dumps(content))

    def _evaluate(self, predictions: dict) -> dict:
        return evaluate(
            self.annotations.database,
            self.annotations.splits["test"],
            predictions,
            self.cfg.tiou_thresholds,
        )

    def _record(self, stage: str, step: int, metrics: dict) -> None:
        path = self.run_dir / "metrics.json"
        content = json.loads(path.read_text()) if path.exists() else {}
        content[stage] = {"step": step, **metrics}
        path.write_text(json.dumps(content, indent=2))

    def _log_metrics(self, writer, metrics: dict, step: int) -> None:
        for name, value in metrics.items():
            writer.add_scalar(f"acc/{name}", value, step)

    # ------------------------------------------------------------------ stage 1
    def train_stage1(self) -> Path:
        """Snippet-level training, followed by proposal generation."""
        cfg = self.cfg
        set_seed(cfg.seed)
        checkpoint = self.run_dir / "stage1.pt"
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump()))
        loader = DataLoader(
            self.data["train"],
            batch_size=1,
            shuffle=True,
            num_workers=cfg.num_workers,
        )
        model = self._snippet_model()
        model.memory.init(model, loader, self.device, cfg.num_workers)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        writer = SummaryWriter(self.run_dir / "tensorboard" / "stage1")

        best = -1.0
        steps_per_pass = max(1, len(loader) // cfg.batch_size)
        for step in tqdm(range(1, cfg.num_iters + 1), desc="Stage 1"):
            if (step - 1) % steps_per_pass == 0:
                samples = chain.from_iterable(repeat(loader))
            model.train()
            optimizer.zero_grad()
            cost = 0.0
            logged: dict = {}
            for _ in range(cfg.batch_size):
                sample = next(samples)
                data = sample["data"].to(self.device)
                vid_label = sample["vid_label"].to(self.device)
                point_label = sample["point_label"].to(self.device)
                outputs = model(data, vid_label)
                loss, loss_dict = model.criterion(outputs, vid_label, point_label)
                cost = cost + loss / cfg.batch_size
                for key, value in loss_dict.items():
                    value = float(value)
                    logged[key] = logged.get(key, 0.0) + value / cfg.batch_size
            cost.backward()
            optimizer.step()
            for key, value in logged.items():
                writer.add_scalar(f"loss/{key}", value, step)

            if step % cfg.test_iter == 0 or step == cfg.num_iters:
                predictions, _, accuracy = predict_snippets(
                    model, cfg, self.data["test"], self.device, nms=True
                )
                metrics = self._evaluate(predictions)
                self._log_metrics(writer, {"accuracy": accuracy, **metrics}, step)
                score = metrics["average_mAP"]
                if score > best:
                    best = score
                    torch.save(model.state_dict(), checkpoint)
                    self._record("stage1", step, metrics)
                tqdm.write(f"step {step}: average mAP {score:.4f} (best {best:.4f})")
        writer.close()
        self.generate_proposals(checkpoint)
        return checkpoint

    def generate_proposals(self, checkpoint: Path, splits=SPLITS) -> dict:
        """Reliability-aware ranking: the proposals that stage 2 starts from."""
        set_seed(self.cfg.seed)
        model = self._snippet_model(checkpoint)
        result: dict = {}
        for split in splits:
            dataset = self.data[split]
            predictions, bkg_scores, _ = predict_snippets(
                model, self.cfg, dataset, self.device, nms=False
            )
            videos = result[split] = {}
            for index, video_id in enumerate(dataset.ids):
                positive = P.group_by_label(predictions[video_id])
                videos[video_id] = {"PP": positive}
                if split != "train":
                    continue
                fps = self.annotations.database[video_id]["fps"]
                points = [
                    [frame / fps, label]
                    for frame, label in self.annotations.points.get(video_id, [])
                ]
                videos[video_id]["RP"] = P.match_point(positive, points)
                point_label = torch.from_numpy(dataset[index]["point_label"])
                num_negative = int(0.5 * sum(len(p) for p in positive.values()))
                videos[video_id]["NP"] = P.sample_negatives(
                    bkg_scores[video_id], point_label, num_negative
                )
        if tuple(splits) == SPLITS:
            self._save_json("proposals.json", result)
        return result

    # ------------------------------------------------------------------ stage 2
    def train_stage2(self) -> Path:
        """Instance-level training on the proposals of stage 1."""
        cfg = self.cfg
        set_seed(cfg.seed)
        checkpoint = self.run_dir / "stage2.pt"
        path = self.run_dir / "proposals.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train stage 1 first.")
        proposals = json.loads(path.read_text())
        train_set, test_set = (
            ProposalDataset(self.data[s], proposals[s], s == "train", cfg.max_proposal)
            for s in SPLITS
        )
        loader = DataLoader(
            train_set,
            batch_size=cfg.batch_size2,
            shuffle=True,
            drop_last=len(train_set) >= cfg.batch_size2,
            num_workers=cfg.num_workers,
            collate_fn=train_set.collate_fn,
        )
        model = self._instance_model()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.lr2, weight_decay=cfg.weight_decay
        )
        writer = SummaryWriter(self.run_dir / "tensorboard" / "stage2")

        def to_tensors(arrays):
            return [torch.from_numpy(a).float().to(self.device) for a in arrays]

        best = -1.0
        for epoch in tqdm(range(1, cfg.max_epochs + 1), desc="Stage 2"):
            model.train()
            logged: dict = {}
            for sample in loader:
                outputs = model(
                    to_tensors(sample["data"]),
                    to_tensors(p[:, :2] for p in sample["proposals"]),
                    to_tensors(sample["pseudo_label"]),
                )
                loss_dict = model.criterion(outputs)
                optimizer.zero_grad()
                loss_dict["loss_total"].backward()
                optimizer.step()
                for key, value in loss_dict.items():
                    logged[key] = logged.get(key, 0.0) + value.item() / len(loader)
            for key, value in logged.items():
                writer.add_scalar(f"loss/{key}", value, epoch)

            if epoch % cfg.test_epoch == 0 or epoch == cfg.max_epochs:
                predictions = predict_instances(model, test_set, self.device)
                metrics = self._evaluate(predictions)
                self._log_metrics(writer, metrics, epoch)
                score = metrics["average_mAP"]
                if score > best:
                    best = score
                    torch.save(model.state_dict(), checkpoint)
                    self._record("stage2", epoch, metrics)
                tqdm.write(f"epoch {epoch}: average mAP {score:.4f} (best {best:.4f})")
        writer.close()
        return checkpoint

    # --------------------------------------------------------------- evaluation
    def evaluate(
        self,
        stage: int,
        stage1_checkpoint: Path | None = None,
        stage2_checkpoint: Path | None = None,
    ) -> dict:
        """Evaluate saved checkpoints on the test split."""
        stage1_checkpoint = stage1_checkpoint or self.run_dir / "stage1.pt"
        if stage == 1:
            model = self._snippet_model(stage1_checkpoint)
            predictions, _, _ = predict_snippets(
                model, self.cfg, self.data["test"], self.device, nms=True
            )
        else:
            proposals = self.generate_proposals(stage1_checkpoint, splits=("test",))
            test_set = ProposalDataset(
                self.data["test"], proposals["test"], False, self.cfg.max_proposal
            )
            model = self._instance_model(
                stage2_checkpoint or self.run_dir / "stage2.pt"
            )
            predictions = predict_instances(model, test_set, self.device)
        self._save_json(f"predictions_stage{stage}.json", predictions)
        metrics = self._evaluate(predictions)
        print(format_metrics(metrics))
        return metrics
