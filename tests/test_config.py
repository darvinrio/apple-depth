"""Characterization tests for argument parsing and output path helpers."""

from pathlib import Path

import pytest

from main import default_output, is_video, parse_args


def test_parse_args_defaults() -> None:
    """Verify defaults when only an input image is given."""
    config = parse_args(["photo.jpg"])

    assert config.input_path == Path("photo.jpg")
    assert config.output_path == Path("photo-depth.png")
    assert config.preset == "depthpro2-s"
    assert config.precision == "auto"
    assert config.device_name == "auto"
    assert config.window == 16
    assert config.overlap == 4
    assert config.max_width is None


@pytest.mark.parametrize(
    ("letter", "expected_preset"),
    [
        ("s", "depthpro2-s"),
        ("b", "depthpro2-b"),
        ("l", "depthpro2-l"),
        ("h", "depthpro2-h"),
    ],
)
def test_parse_args_model_mapping(letter: str, expected_preset: str) -> None:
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
    assert config.preset == "depthpro2-b"
    assert config.precision == "fp16"
    assert config.device_name == "cpu"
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
