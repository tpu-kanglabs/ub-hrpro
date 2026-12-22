"""Run every step of the pipeline on a tiny synthetic dataset (CPU, a few seconds)."""

import json
from functools import partial

import cv2
import numpy as np
import pytest
import torch
from torch import nn
from typer.testing import CliRunner

from ub_hrpro.cli import app
from ub_hrpro.encoder import vit
from ub_hrpro.hrpro.metrics import evaluate

CLASSES = ["a", "i"]
FPS = 30.0
NUM_FRAMES = 96


def _write_video(path, seed):
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 64))
    for _ in range(NUM_FRAMES):
        writer.write(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    writer.release()


def _tiny_vit(**kwargs):
    return vit.VisionTransformer(
        patch_size=16,
        embed_dim=32,
        depth=1,
        num_heads=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    dataset = tmp_path / "data" / "toy"
    videos = dataset / "continuous" / "videos"
    videos.mkdir(parents=True)
    toml = []
    for n in range(4):
        video_id = f"video{n}"
        _write_video(videos / f"{video_id}.mp4", n)
        toml.append(f"[{video_id}]\nduration = {NUM_FRAMES / FPS}\nfps = {FPS}")
        for label_id, (label, segment) in enumerate(
            zip(CLASSES, ([0.2, 1.2], [1.8, 2.8]))
        ):
            toml.append(
                f'[[{video_id}.annotations]]\nlabel = "{label}"\n'
                f"label_id = {label_id}\nsegment = {segment}"
            )
    (dataset / "annotations.toml").write_text("\n".join(toml))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(*args):
    settings = [
        "encoder.model=tiny",
        "encoder.epochs=1",
        "encoder.batch_size=2",
        "encoder.num_workers=0",
        "encoder.bank_size=16",
        "encoder.num_negatives=8",
        "hrpro.num_iters=2",
        "hrpro.test_iter=2",
        "hrpro.batch_size=2",
        "hrpro.max_epochs=1",
        "hrpro.batch_size2=2",
        "hrpro.num_workers=0",
    ]
    options = ["--dataset", "toy", "--device", "cpu"]
    for setting in settings:
        options += ["--set", setting]
    result = CliRunner().invoke(app, [*options, *args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


def test_pipeline(workspace, monkeypatch):
    monkeypatch.setitem(vit.MODELS, "tiny", _tiny_vit)
    pretrained = workspace / "pretrained.pth"
    model = _tiny_vit(img_size=224, num_classes=710, all_frames=16)
    torch.save({"module": model.state_dict()}, pretrained)
    data = workspace / "data" / "toy"
    runs = workspace / "runs" / "toy"

    run("data", "prepare", "--test-ratio", "0.25")
    assert len((data / "split_train.txt").read_text().split()) == 3
    assert len((data / "split_test.txt").read_text().split()) == 1
    assert "a,0,6,36,video0,21" in (data / "points.csv").read_text()

    run("encoder", "train", "--pretrained", str(pretrained))
    run("extract", "videomae")
    assert np.load(data / "features" / "videomae" / "video0.npy").shape == (6, 32)

    run("hrpro", "train")
    for name in ("stage1.pt", "stage2.pt", "proposals.json", "metrics.json"):
        assert (runs / "hrpro" / "videomae" / name).exists()

    for stage in ("1", "2"):
        assert "average_mAP" in run("hrpro", "eval", "--stage", stage)
    predictions = runs / "hrpro" / "videomae" / "predictions_stage2.json"
    assert len(json.loads(predictions.read_text())) == 1


def test_prepare_keeps_existing_split(workspace):
    data = workspace / "data" / "toy"
    (data / "split_train.txt").write_text("video0\n")
    (data / "split_test.txt").write_text("video1\n")
    run("data", "prepare")
    assert (data / "split_train.txt").read_text() == "video0\n"


def test_split_skips_videos_without_file(workspace):
    data = workspace / "data" / "toy"
    (data / "continuous" / "videos" / "video0.mp4").unlink()
    run("data", "prepare")
    ids = (data / "split_train.txt").read_text() + (data / "split_test.txt").read_text()
    assert sorted(ids.split()) == ["video1", "video2", "video3"]


def test_perfect_predictions_score_one():
    database = {"v": {"annotations": [{"label": "a", "segment": [0.0, 1.0]}]}}
    predictions = {"v": [{"label": "a", "segment": [0.0, 1.0], "score": 1.0}]}
    metrics = evaluate(database, ["v"], predictions, [0.1, 0.5, 0.7])
    assert metrics["average_mAP"] == 1.0


def test_unknown_setting_is_rejected(workspace):
    result = CliRunner().invoke(app, ["--set", "hrpro.typo=1", "config"])
    assert result.exit_code != 0
