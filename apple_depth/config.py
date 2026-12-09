"""Command-line parsing and output-path helpers."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from depth_pro_2.cli import VIDEO_EXTENSIONS

from apple_depth.schema import Config, Device, ModelPreset, Precision

_MODEL_BY_LETTER: dict[str, ModelPreset] = {
    "s": ModelPreset.S,
    "b": ModelPreset.B,
    "l": ModelPreset.L,
    "h": ModelPreset.H,
}


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        Argument parser with all CLI options defined.
    """
    parser = argparse.ArgumentParser(
        description="Convert an image or video to a Depth Pro 2 depth image/video."
    )
    parser.add_argument("input", type=Path, help="Input image or video path.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output path.")
    parser.add_argument(
        "-m",
        "--model",
        choices=sorted(_MODEL_BY_LETTER),
        default="s",
        help="Model size: s, b, l or h (default s).",
    )
    parser.add_argument(
        "--precision",
        choices=[precision.value for precision in Precision],
        default="auto",
        help="Autocast precision (default auto: bf16 on GPU, fp32 on CPU).",
    )
    parser.add_argument(
        "--device",
        choices=[device.value for device in Device],
        default="auto",
        help="Device to run on (default auto: CUDA if available, else MPS, else CPU).",
    )
    parser.add_argument(
        "--window", type=int, default=16, help="Video clip length (default 16)."
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=4,
        help="Frames shared between clips (default 4).",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=None,
        help="Downscale inputs wider than this; unset keeps full resolution.",
    )
    return parser


def _parse(parser: argparse.ArgumentParser, argv: Sequence[str] | None) -> Config:
    """Parse arguments with a parser into a Config.

    Args:
        parser: Argument parser to parse with.
        argv: Arguments to parse, or None for sys.argv.

    Returns:
        The parsed configuration with output and model preset resolved.
    """
    args = parser.parse_args(argv)
    input_path = cast("Path", args.input)
    output_path = cast("Path | None", args.output) or default_output(input_path)
    return Config(
        input_path=input_path,
        output_path=output_path,
        preset=_MODEL_BY_LETTER[cast("str", args.model)],
        precision=Precision(cast("str", args.precision)),
        device=Device(cast("str", args.device)),
        window=cast("int", args.window),
        overlap=cast("int", args.overlap),
        max_width=cast("int | None", args.max_width),
    )


def parse_args(argv: Sequence[str] | None) -> Config:
    """Parse command-line arguments into a Config.

    Args:
        argv: Arguments to parse, or None for sys.argv.

    Returns:
        The parsed configuration with output and model preset resolved.
    """
    return _parse(_build_parser(), argv)


def validate(config: Config) -> str | None:
    """Return an error message if a Config is invalid, else None.

    Args:
        config: Configuration to validate.

    Returns:
        Human-readable error message, or None if valid.
    """
    if not config.input_path.is_file():
        return f"Input not found: {config.input_path}"
    if config.overlap < 0 or config.overlap >= config.window:
        return f"Invalid overlap {config.overlap} for window {config.window}."
    if config.max_width is not None and config.max_width < 1:
        return "--max-width must be positive."
    expected = expected_suffix(config.input_path)
    if config.output_path.suffix.lower() != expected:
        kind = "video" if expected == ".mp4" else "image"
        return f"Output for {kind} inputs must end in {expected}: {config.output_path}"
    if config.output_path.resolve() == config.input_path.resolve():
        return "Output path must differ from the input path."
    return None


def parse_and_validate(argv: Sequence[str] | None) -> Config:
    """Parse arguments and validate them, exiting via the parser on error.

    Args:
        argv: Arguments to parse, or None for sys.argv.

    Returns:
        The parsed and validated configuration.

    Raises:
        SystemExit: Exit code 2 with usage on stderr if invalid.
    """
    parser = _build_parser()
    config = _parse(parser, argv)
    error = validate(config)
    if error is not None:
        parser.error(error)
    return config


def is_video(path: Path) -> bool:
    """Return whether the path has a video file extension.

    Args:
        path: File path to check.

    Returns:
        True for video extensions, False otherwise.
    """
    return path.suffix.lower() in VIDEO_EXTENSIONS


def expected_suffix(path: Path) -> str:
    """Return the output suffix for an input path.

    Args:
        path: Input file path.

    Returns:
        ``.mp4`` for videos, ``.png`` for images.
    """
    return ".mp4" if is_video(path) else ".png"


def default_output(input_path: Path) -> Path:
    """Return the default output path next to the input.

    Args:
        input_path: Input image or video path.

    Returns:
        ``<stem>-depth.png`` for images, ``<stem>-depth.mp4`` for videos.
    """
    return input_path.with_name(f"{input_path.stem}-depth{expected_suffix(input_path)}")
