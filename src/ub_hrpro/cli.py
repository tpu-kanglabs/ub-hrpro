"""Command line interface: ``ub-hrpro <command>``.

Heavy libraries are imported inside the commands to keep ``--help`` fast.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
import yaml

from .config import Config, load_config
from .paths import DatasetPaths

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
data_app = typer.Typer(no_args_is_help=True, help="Download and inspect a dataset.")
extract_app = typer.Typer(no_args_is_help=True, help="Extract snippet features.")
encoder_app = typer.Typer(no_args_is_help=True, help="Train the video encoder.")
hrpro_app = typer.Typer(no_args_is_help=True, help="Train and evaluate HR-Pro.")
app.add_typer(data_app, name="data")
app.add_typer(extract_app, name="extract")
app.add_typer(encoder_app, name="encoder")
app.add_typer(hrpro_app, name="hrpro")


@dataclass
class State:
    dataset: str
    data_root: Path
    runs_root: Path
    weights_dir: Path
    device: str | None
    config: Config

    @property
    def paths(self) -> DatasetPaths:
        return DatasetPaths(self.data_root / self.dataset)

    @property
    def run_dir(self) -> Path:
        return self.runs_root / self.dataset


class Stage(str, Enum):
    one = "1"
    two = "2"
    all = "all"


class EvalStage(str, Enum):
    one = "1"
    two = "2"


def _single_name(name: str) -> str:
    if "+" in name:
        raise typer.BadParameter("'+' is reserved for concatenation")
    return name


Features = Annotated[
    str,
    typer.Option(
        help="Directory in data/<dataset>/features. Join several with + to "
        "concatenate them, e.g. videomae+angle."
    ),
]
OutputName = Annotated[
    str,
    typer.Option(
        callback=_single_name, help="Directory created in data/<dataset>/features."
    ),
]
ExistingFile = Annotated[Path | None, typer.Option(exists=True, dir_okay=False)]


@app.callback()
def main(
    ctx: typer.Context,
    dataset: Annotated[str, typer.Option(help="Dataset name.")] = "ub-moji",
    data_root: Path = Path("data"),
    runs_root: Path = Path("runs"),
    weights_dir: Path = Path("weights"),
    device: Annotated[str | None, typer.Option(help="e.g. cuda:1 or cpu.")] = None,
    config: ExistingFile = None,
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override a setting, e.g. hrpro.num_iters=100."),
    ] = None,
) -> None:
    """Point-supervised Japanese fingerspelling localization."""
    try:
        cfg = load_config(config, set_)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    ctx.obj = State(dataset, data_root, runs_root, weights_dir, device, cfg)


@app.command("config")
def show_config(ctx: typer.Context) -> None:
    """Print the effective configuration."""
    typer.echo(yaml.safe_dump(ctx.obj.config.model_dump(), sort_keys=False), nl=False)


@data_app.command()
def download(
    ctx: typer.Context,
    repo_id: str = "kanglabs/ub-MOJI",
    revision: Annotated[str, typer.Option(help="Dataset version tag.")] = "v26.09",
) -> None:
    """Download the dataset (gated: run `hf auth login` first)."""
    from . import data

    data.download(ctx.obj.paths, repo_id, revision)


def _annotations(state: State):
    from .data import Annotations

    try:
        return Annotations.load(state.paths, state.config.data)
    except (FileNotFoundError, ValueError) as error:
        raise typer.BadParameter(str(error)) from error


@data_app.command()
def summary(ctx: typer.Context) -> None:
    """Show the detected format, classes and split sizes."""
    annotations = _annotations(ctx.obj)
    typer.echo(f"format: {annotations.format}")
    typer.echo(f"classes: {len(annotations.class_names)}")
    for name, ids in annotations.splits.items():
        typer.echo(f"{name}: {len(ids)} videos")


def _videos(state: State) -> dict[str, Path]:
    """Every annotated video, so that changing the split needs no re-extraction."""
    from .data import find_videos

    annotations = _annotations(state)
    if annotations.format == "toml":
        ids = list(annotations.points)
    else:
        ids = [v for split in annotations.splits.values() for v in split]
    return find_videos(state.paths, ids)


@extract_app.command("videomae")
def extract_videomae(
    ctx: typer.Context,
    checkpoint: ExistingFile = None,
    name: OutputName = "videomae",
    overwrite: bool = False,
) -> None:
    """Extract features with the trained encoder."""
    from .features import videomae

    state: State = ctx.obj
    checkpoint = checkpoint or state.run_dir / "encoder" / "encoder.pth"
    if not checkpoint.exists():
        raise typer.BadParameter(
            f"{checkpoint} not found. Run `encoder train` or pass --checkpoint."
        )
    videomae.extract(
        _videos(state),
        checkpoint,
        state.paths.features(name),
        model_name=state.config.encoder.model,
        device_name=state.device,
        overwrite=overwrite,
    )


@extract_app.command("angle")
def extract_angle(
    ctx: typer.Context,
    landmarker: ExistingFile = None,
    name: OutputName = "angle",
    overwrite: bool = False,
) -> None:
    """Extract MediaPipe hand joint angle features."""
    from . import weights
    from .features import angle

    state: State = ctx.obj
    angle.extract(
        _videos(state),
        landmarker or weights.hand_landmarker(state.weights_dir),
        state.paths.features(name),
        overwrite=overwrite,
    )


@extract_app.command("i3d")
def extract_i3d(
    ctx: typer.Context,
    video_features_dir: Path = Path("third_party/video_features"),
    name: OutputName = "i3d",
    overwrite: bool = False,
) -> None:
    """Extract two-stream I3D features (RGB and RAFT flow)."""
    from .features import i3d

    state: State = ctx.obj
    i3d.extract(
        _videos(state),
        video_features_dir,
        state.paths.features(name),
        device_name=state.device,
        overwrite=overwrite,
    )


@encoder_app.command("train")
def encoder_train(
    ctx: typer.Context,
    pretrained: ExistingFile = None,
    wandb: Annotated[bool, typer.Option(help="Mirror the logs to W&B.")] = False,
) -> None:
    """Point-supervised contrastive training of VideoMAE v2."""
    from . import weights
    from .encoder.train import train_encoder

    state: State = ctx.obj
    if wandb:
        _init_wandb(state)
    train_encoder(
        state.config.encoder,
        _annotations(state),
        pretrained or weights.videomae_pretrained(state.weights_dir),
        state.run_dir / "encoder",
        state.device,
    )


def _init_wandb(state: State) -> None:
    try:
        import wandb
    except ImportError as error:
        raise typer.BadParameter("Install with `uv sync --extra wandb`.") from error
    wandb.init(
        project="ub-hrpro",
        config=state.config.model_dump(),
        sync_tensorboard=True,
    )


def _trainer(state: State, features: str):
    from .hrpro.engine import Trainer

    return Trainer(
        state.config.hrpro,
        _annotations(state),
        features,
        state.run_dir / "hrpro" / features,
        state.device,
    )


@hrpro_app.command("train")
def hrpro_train(
    ctx: typer.Context,
    stage: Stage = Stage.all,
    features: Features = "videomae",
    wandb: Annotated[bool, typer.Option(help="Mirror the logs to W&B.")] = False,
) -> None:
    """Train stage 1, stage 2 or both."""
    if wandb:
        _init_wandb(ctx.obj)
    trainer = _trainer(ctx.obj, features)
    if stage in (Stage.one, Stage.all):
        trainer.train_stage1()
    if stage in (Stage.two, Stage.all):
        trainer.train_stage2()


@hrpro_app.command("eval")
def hrpro_eval(
    ctx: typer.Context,
    stage: EvalStage = EvalStage.two,
    features: Features = "videomae",
    stage1_ckpt: ExistingFile = None,
    stage2_ckpt: ExistingFile = None,
) -> None:
    """Report the mAP of saved checkpoints on the test split."""
    _trainer(ctx.obj, features).evaluate(int(stage.value), stage1_ckpt, stage2_ckpt)
