"""Characterization tests for argument parsing and output path helpers."""

from pathlib import Path

import pytest

from apple_depth.cli import main as cli_main
from apple_depth.config import (
    default_output,
    expected_suffix,
    is_video,
    parse_and_validate,
    parse_args,
    validate,
)
from apple_depth.schema import Config, Device, ModelPreset, Precision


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


def _make_config(
    input_path: Path,
    output_path: Path,
    *,
    window: int = 16,
    overlap: int = 4,
    max_width: int | None = None,
) -> Config:
    """Create a Config for validation tests."""
    return Config(
        input_path=input_path,
        output_path=output_path,
        preset=ModelPreset.S,
        precision=Precision.AUTO,
        device=Device.AUTO,
        window=window,
        overlap=overlap,
        max_width=max_width,
    )


def test_validate_valid(tmp_path: Path) -> None:
    """Verify a config with an existing input and default output is valid."""
    input_path = tmp_path / "photo.png"
    input_path.touch()

    assert validate(_make_config(input_path, tmp_path / "photo-depth.png")) is None


@pytest.mark.parametrize(
    (
        "input_name",
        "create_input",
        "output_name",
        "window",
        "overlap",
        "max_width",
        "message",
    ),
    [
        (
            "missing.jpg",
            False,
            "missing-depth.png",
            16,
            4,
            None,
            "Input not found",
        ),
        (
            "photo.png",
            True,
            "photo-depth.png",
            4,
            4,
            None,
            "Invalid overlap 4 for window 4.",
        ),
        (
            "photo.png",
            True,
            "photo-depth.png",
            16,
            -1,
            None,
            "Invalid overlap -1 for window 16.",
        ),
        (
            "photo.png",
            True,
            "photo-depth.png",
            16,
            4,
            0,
            "--max-width must be positive.",
        ),
        (
            "photo.png",
            True,
            "photo-depth.mp4",
            16,
            4,
            None,
            "must end in .png",
        ),
        (
            "clip.mp4",
            True,
            "clip-depth.png",
            16,
            4,
            None,
            "must end in .mp4",
        ),
        (
            "photo.png",
            True,
            "photo.png",
            16,
            4,
            None,
            "must differ from the input path",
        ),
    ],
)
def test_validate_invalid(
    tmp_path: Path,
    input_name: str,
    create_input: bool,
    output_name: str,
    window: int,
    overlap: int,
    max_width: int | None,
    message: str,
) -> None:
    """Verify each invalid config yields its specific error message."""
    input_path = tmp_path / input_name
    if create_input:
        input_path.touch()
    config = _make_config(
        input_path,
        tmp_path / output_name,
        window=window,
        overlap=overlap,
        max_width=max_width,
    )

    error = validate(config)

    assert error is not None
    assert message in error


@pytest.mark.parametrize(
    ("input_name", "create_input", "extra_args", "message"),
    [
        ("missing.jpg", False, [], "Input not found"),
        (
            "photo.png",
            True,
            ["--window", "4", "--overlap", "4"],
            "Invalid overlap 4 for window 4.",
        ),
        (
            "photo.png",
            True,
            ["--overlap=-1"],
            "Invalid overlap -1 for window 16.",
        ),
        ("photo.png", True, ["--max-width", "0"], "--max-width must be positive."),
        ("photo.png", True, ["-o", "out.mp4"], "must end in .png"),
        ("clip.mp4", True, ["-o", "out.png"], "must end in .mp4"),
        ("photo.png", True, ["-o", "{input}"], "must differ from the input path"),
    ],
)
def test_main_invalid_input_exits_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    input_name: str,
    create_input: bool,
    extra_args: list[str],
    message: str,
) -> None:
    """Verify invalid input exits 2 with usage and message on stderr."""
    input_path = tmp_path / input_name
    if create_input:
        input_path.touch()
    argv = [str(input_path)] + [
        arg.replace("{input}", str(input_path)) for arg in extra_args
    ]

    with pytest.raises(SystemExit) as exc_info:
        cli_main(argv)

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "usage:" in captured.err
    assert message in captured.err


def test_parse_and_validate_valid(tmp_path: Path) -> None:
    """Verify parse_and_validate returns a config for valid input."""
    input_path = tmp_path / "photo.png"
    input_path.touch()

    config = parse_and_validate([str(input_path)])

    assert config.input_path == input_path
    assert config.output_path == tmp_path / "photo-depth.png"
