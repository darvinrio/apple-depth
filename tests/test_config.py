"""Characterization tests for argument parsing and output path helpers."""

from pathlib import Path

import pytest

from apple_depth.config import default_output, expected_suffix, is_video, parse_args
from apple_depth.schema import Device, ModelPreset, Precision


def test_parse_args_defaults() -> None:
    """Verify defaults when only an input image is given."""
    config = parse_args(["photo.jpg"])

    assert config.input_path == Path("photo.jpg")
    assert config.output_path == Path("photo-depth.png")
    assert config.preset is ModelPreset.S
    assert config.precision is Precision.AUTO
    assert config.device is Device.AUTO
    assert config.window == 16
    assert config.overlap == 4
    assert config.max_width is None


@pytest.mark.parametrize(
    ("letter", "expected_preset"),
    [
        ("s", ModelPreset.S),
        ("b", ModelPreset.B),
        ("l", ModelPreset.L),
        ("h", ModelPreset.H),
    ],
)
def test_parse_args_model_mapping(letter: str, expected_preset: ModelPreset) -> None:
    """Verify each model letter maps to its upstream preset name."""
    config = parse_args(["photo.jpg", "-m", letter])

    assert config.preset == expected_preset


def test_parse_args_explicit_options() -> None:
    """Verify every explicit option overrides its default."""
    config = parse_args(
        [
            "clip.mp4",
            "-o",
            "out/result.mp4",
            "--model",
            "b",
            "--precision",
            "fp16",
            "--device",
            "cpu",
            "--window",
            "8",
            "--overlap",
            "2",
            "--max-width",
            "320",
        ]
    )

    assert config.input_path == Path("clip.mp4")
    assert config.output_path == Path("out/result.mp4")
    assert config.preset is ModelPreset.B
    assert config.precision is Precision.FP16
    assert config.device is Device.CPU
    assert config.window == 8
    assert config.overlap == 2
    assert config.max_width == 320


@pytest.mark.parametrize(
    ("input_path", "expected_output"),
    [
        (Path("photo.jpg"), Path("photo-depth.png")),
        (Path("photo.png"), Path("photo-depth.png")),
        (Path("photo.heic"), Path("photo-depth.png")),
        (Path("clip.mp4"), Path("clip-depth.mp4")),
        (Path("clip.mov"), Path("clip-depth.mp4")),
        (Path("clip.webm"), Path("clip-depth.mp4")),
        (Path("nested/dir/photo.jpg"), Path("nested/dir/photo-depth.png")),
        (Path("nested/dir/clip.mp4"), Path("nested/dir/clip-depth.mp4")),
    ],
)
def test_default_output(input_path: Path, expected_output: Path) -> None:
    """Verify default output keeps the parent and swaps the suffix."""
    assert default_output(input_path) == expected_output


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (Path("clip.mp4"), True),
        (Path("clip.mov"), True),
        (Path("clip.mkv"), True),
        (Path("clip.webm"), True),
        (Path("CLIP.MP4"), True),
        (Path("clip.Mp4"), True),
        (Path("clip.MOV"), True),
        (Path("photo.png"), False),
        (Path("photo.JPG"), False),
        (Path("photo.heic"), False),
        (Path("photo"), False),
    ],
)
def test_is_video(path: Path, expected: bool) -> None:
    """Verify video detection is case-insensitive on the suffix."""
    assert is_video(path) is expected


@pytest.mark.parametrize(
    ("input_path", "expected_output"),
    [
        (Path("PHOTO.JPG"), Path("PHOTO-depth.png")),
        (Path("CLIP.MP4"), Path("CLIP-depth.mp4")),
        (Path("clip.MOV"), Path("clip-depth.mp4")),
    ],
)
def test_default_output_case_insensitive_suffix(
    input_path: Path, expected_output: Path
) -> None:
    """Verify default output suffix ignores input extension case."""
    assert default_output(input_path) == expected_output


def test_parse_args_video_default_output() -> None:
    """Verify a video input defaults to an MP4 output."""
    config = parse_args(["clip.mp4"])

    assert config.output_path == Path("clip-depth.mp4")


def test_parse_args_cuda_device() -> None:
    """Verify --device cuda parses to Device.CUDA."""
    config = parse_args(["photo.jpg", "--device", "cuda"])

    assert config.device is Device.CUDA


@pytest.mark.parametrize(
    ("input_path", "expected"),
    [
        (Path("photo.jpg"), ".png"),
        (Path("photo.JPG"), ".png"),
        (Path("clip.mp4"), ".mp4"),
        (Path("clip.MOV"), ".mp4"),
        (Path("photo"), ".png"),
    ],
)
def test_expected_suffix(input_path: Path, expected: str) -> None:
    """Verify expected suffix is .mp4 for videos and .png otherwise."""
    assert expected_suffix(input_path) == expected
