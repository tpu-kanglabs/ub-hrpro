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
from ub_hrpro.config import DataConfig
from ub_hrpro.data import Annotations, read_toml_database
from ub_hrpro.encoder import vit
from ub_hrpro.features import snippet_indices
from ub_hrpro.features.angle import pool_snippets
from ub_hrpro.hrpro.dataset import SnippetFeatures
from ub_hrpro.hrpro.metrics import evaluate
from ub_hrpro.paths import DatasetPaths

CLASSES = ["a", "i"]
FPS = 30.0
NUM_FRAMES = 96
# Participants 1 (three videos) and 2 (one video).
VIDEOS = [f"aiueo_001_202401_t00{i}" for i in range(3)] + ["aiueo_002_202401_t000"]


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
    for n, video_id in enumerate(VIDEOS):
        _write_video(videos / f"{video_id}.mp4", n)
        toml.append(f'["{video_id}"]\nduration = {NUM_FRAMES / FPS}\nfps = {FPS}')
        for label_id, (label, segment) in enumerate(
            zip(CLASSES, ([0.2, 1.2], [1.8, 2.8]))
        ):
            toml.append(
                f'[["{video_id}".annotations]]\nlabel = "{label}"\n'
                f"label_id = {label_id}\nsegment = {segment}"
            )
    (dataset / "annotations.toml").write_text("\n".join(toml))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def make_legacy(dataset):
    """Rewrite the toy dataset in the layout used for the paper."""
    database = read_toml_database(dataset / "annotations.toml")
    (dataset / "annotations.toml").unlink()
    (dataset / "gt_full.json").write_text(json.dumps({"database": database}))
    (dataset / "split_train.txt").write_text("\n".join(VIDEOS[:3]))
    (dataset / "split_test.txt").write_text(VIDEOS[3])
    (dataset / "point_labels").mkdir()
    rows = ["class,class_index,start_frame,stop_frame,video_id,point"]
    rows += [
        f"{label},{i},0,1,{video_id},{20 + 40 * i}"
        for video_id in VIDEOS
        for i, label in enumerate(CLASSES)
    ]
    (dataset / "point_labels" / "point_gaussian.csv").write_text("\n".join(rows))


def write_features(directory, ids, rows, dim):
    directory.mkdir(parents=True, exist_ok=True)
    for video_id in ids:
        np.save(directory / f"{video_id}.npy", np.random.rand(rows, dim))


def run(*args):
    settings = [
        "data.test_participants=[2]",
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

    summary = run("data", "summary")
    assert "format: toml" in summary
    assert "train: 3 videos" in summary and "test: 1 videos" in summary

    run("encoder", "train", "--pretrained", str(pretrained))
    run("extract", "videomae")
    assert np.load(data / "features" / "videomae" / f"{VIDEOS[0]}.npy").shape == (6, 32)

    run("hrpro", "train")
    for name in ("stage1.pt", "stage2.pt", "proposals.json", "metrics.json"):
        assert (runs / "hrpro" / "videomae" / name).exists()

    for stage in ("1", "2"):
        assert "average_mAP" in run("hrpro", "eval", "--stage", stage)
    predictions = runs / "hrpro" / "videomae" / "predictions_stage2.json"
    assert len(json.loads(predictions.read_text())) == 1


def test_split_files_and_missing_videos(workspace):
    data = workspace / "data" / "toy"
    (data / "continuous" / "videos" / f"{VIDEOS[0]}.mp4").unlink()
    assert "train: 2 videos" in run("data", "summary")
    (data / "split_train.txt").write_text(VIDEOS[1])
    (data / "split_test.txt").write_text(VIDEOS[2])
    assert "train: 1 videos" in run("data", "summary")


def test_max_label_id_drops_whole_videos(workspace):
    data = workspace / "data" / "toy"
    path = data / "annotations.toml"
    # The last video (participant 2) gets a label outside of the basic kana.
    head, _, tail = path.read_text().rpartition('label = "i"\nlabel_id = 1')
    path.write_text(head + 'label = "ga"\nlabel_id = 46' + tail)
    (data / "split_train.txt").write_text("\n".join(VIDEOS[:2]))
    (data / "split_test.txt").write_text("\n".join(VIDEOS[2:]))
    cfg = DataConfig(max_label_id=45)
    annotations = Annotations.load(DatasetPaths(data), cfg)
    assert annotations.class_names == CLASSES
    assert annotations.splits["test"] == [VIDEOS[2]]


def test_concatenated_features(workspace):
    data = workspace / "data" / "toy"
    write_features(data / "features" / "videomae", VIDEOS, 6, 32)
    write_features(data / "features" / "angle", VIDEOS, 6, 20)
    annotations = Annotations.load(
        DatasetPaths(data), DataConfig(test_participants=[2])
    )
    train = SnippetFeatures(annotations, "train", "videomae+angle")
    sample = train[0]["data"]
    assert sample.shape == (6, 52)
    angle = np.load(data / "features" / "angle" / f"{train.ids[0]}.npy")
    np.testing.assert_allclose(sample[:, 32:], angle, rtol=1e-6)

    # 52 is not divisible by the default 8 heads.
    output = run("hrpro", "train", "--features", "videomae+angle")
    assert "Using 4 attention heads" in output
    run("hrpro", "eval", "--features", "videomae+angle")


def test_legacy_format(workspace):
    data = workspace / "data" / "toy"
    make_legacy(data)
    for split, ids in (("train", VIDEOS[:3]), ("test", VIDEOS[3:])):
        write_features(data / "features" / split, ids, 6, 32)
    assert "format: legacy" in run("data", "summary")
    run("hrpro", "train")
    assert "average_mAP" in run("hrpro", "eval")


def test_snippet_windows_match_between_extractors():
    for num_frames in (1, 15, 16, 31, 32, 33, 96):
        angles = pool_snippets(np.zeros((num_frames, 20)))
        assert len(snippet_indices(num_frames)) == len(angles)
        windows = snippet_indices(num_frames, extra=1)
        assert len(windows) == len(angles)
        assert all(len(w) == 17 and w.max() < num_frames for w in windows)


def test_perfect_predictions_score_one():
    database = {"v": {"annotations": [{"label": "a", "segment": [0.0, 1.0]}]}}
    predictions = {"v": [{"label": "a", "segment": [0.0, 1.0], "score": 1.0}]}
    metrics = evaluate(database, ["v"], predictions, [0.1, 0.5, 0.7])
    assert metrics["average_mAP"] == 1.0


def test_unknown_setting_is_rejected(workspace):
    result = CliRunner().invoke(app, ["--set", "hrpro.typo=1", "config"])
    assert result.exit_code != 0
