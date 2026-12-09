"""Convert an image or video to a colour depth image or video with Depth Pro 2.

Runs Apple's official ``depth_pro_2`` package on the first available device
(CUDA, then MPS on Apple silicon, then CPU). Image inputs produce a PNG and
video inputs an MP4, coloured red near to blue far.
"""

import argparse
import resource
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import cast

import av
import msgspec
import numpy as np
import torch
from depth_pro_2 import DepthPro2, create_model_and_transforms, load_rgb, upright
from depth_pro_2.cli import (
    VIDEO_EXTENSIONS,
    VideoWriter,
    color_scale,
    colorize,
    inverse_metric_depth,
)
from depth_pro_2.streaming import Prediction
from depth_pro_2.utils import default_device
from loguru import logger
from PIL import Image

MODEL_PRESETS: dict[str, str] = {
    "s": "depthpro2-s",
    "b": "depthpro2-b",
    "l": "depthpro2-l",
    "h": "depthpro2-h",
}

PRECISIONS: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

Transform = Callable[[np.ndarray], torch.Tensor]


class Config(msgspec.Struct):
    """Command-line configuration for depth conversion."""

    input_path: Path
    output_path: Path
    preset: str
    precision: str
    device_name: str
    window: int
    overlap: int
    max_width: int | None


def parse_args(argv: Sequence[str] | None) -> Config:
    """Parse command-line arguments into a Config.

    Args:
        argv: Arguments to parse, or None for sys.argv.

    Returns:
        The parsed configuration with output and model preset resolved.
    """
    parser = argparse.ArgumentParser(
        description="Convert an image or video to a Depth Pro 2 depth image/video."
    )
    parser.add_argument("input", type=Path, help="Input image or video path.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output path.")
    parser.add_argument(
        "-m",
        "--model",
        choices=sorted(MODEL_PRESETS),
        default="s",
        help="Model size: s, b, l or h (default s).",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", *sorted(PRECISIONS)],
        default="auto",
        help="Autocast precision (default auto: bf16 on GPU, fp32 on CPU).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu"],
        default="auto",
        help="Device to run on (default auto: MPS if available, else CPU).",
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
    args = parser.parse_args(argv)
    input_path = cast("Path", args.input)
    output_path = cast("Path | None", args.output) or default_output(input_path)
    return Config(
        input_path=input_path,
        output_path=output_path,
        preset=MODEL_PRESETS[cast("str", args.model)],
        precision=cast("str", args.precision),
        device_name=cast("str", args.device),
        window=cast("int", args.window),
        overlap=cast("int", args.overlap),
        max_width=cast("int | None", args.max_width),
    )


def is_video(path: Path) -> bool:
    """Return whether the path has a video file extension.

    Args:
        path: File path to check.

    Returns:
        True for video extensions, False otherwise.
    """
    return path.suffix.lower() in VIDEO_EXTENSIONS


def default_output(input_path: Path) -> Path:
    """Return the default output path next to the input.

    Args:
        input_path: Input image or video path.

    Returns:
        ``<stem>-depth.png`` for images, ``<stem>-depth.mp4`` for videos.
    """
    suffix = ".mp4" if is_video(input_path) else ".png"
    return input_path.with_name(f"{input_path.stem}-depth{suffix}")


def resize_to_width(
    image: np.ndarray, max_width: int | None
) -> tuple[np.ndarray, float]:
    """Resize an RGB image down to a maximum width.

    Args:
        image: RGB ``(H, W, 3)`` uint8 array.
        max_width: Maximum width in pixels, or None to keep the size.

    Returns:
        The (possibly resized) image and the width scale factor applied.
    """
    height, width = int(image.shape[0]), int(image.shape[1])
    if max_width is None or width <= max_width:
        return image, 1.0
    new_height = max(1, round(height * max_width / width))
    resized = Image.fromarray(image).resize(
        (max_width, new_height), Image.Resampling.LANCZOS
    )
    return np.array(resized), max_width / width


def required_tensors(prediction: Prediction) -> dict[str, torch.Tensor]:
    """Drop None values from a prediction and require the metric-depth keys.

    Args:
        prediction: Model prediction mapping.

    Returns:
        The prediction values as tensors.

    Raises:
        ValueError: If inverse depth or focal length is missing.
    """
    tensors = {key: value for key, value in prediction.items() if value is not None}
    missing = {"inverse_depth", "focallength_px"} - tensors.keys()
    if missing:
        raise ValueError(
            f"Prediction is missing {sorted(missing)}; cannot compute metric depth."
        )
    return tensors


def load_model(
    preset: str, precision_name: str, device_name: str
) -> tuple[DepthPro2, Transform]:
    """Load a Depth Pro 2 model and its input transform.

    Args:
        preset: Upstream preset name, e.g. ``depthpro2-s``.
        precision_name: ``auto``, ``bf16``, ``fp16`` or ``fp32``.
        device_name: ``auto``, ``mps`` or ``cpu``.

    Returns:
        The model on the chosen device and the RGB-to-tensor transform.
    """
    device = default_device() if device_name == "auto" else torch.device(device_name)
    precision = None if precision_name == "auto" else PRECISIONS[precision_name]
    logger.info(f"Loading {preset} onto {device} ...")
    model, transform = create_model_and_transforms(preset, device, precision)
    logger.info(f"Loaded {preset} on {device} in {model.precision}.")
    return model, transform


def predict_image(
    model: DepthPro2,
    transform: Transform,
    input_path: Path,
    output_path: Path,
    max_width: int | None,
) -> None:
    """Predict depth for one image and write a colour PNG.

    Args:
        model: Loaded Depth Pro 2 model.
        transform: RGB-to-tensor transform bound to the model device.
        input_path: Image to process.
        output_path: PNG path to write.
        max_width: Optional downscale width limit.
    """
    image, f_px = load_rgb(input_path)
    image, scale = resize_to_width(image, max_width)
    if f_px is not None:
        f_px *= scale
    started = time.monotonic()
    prediction = required_tensors(model.infer(transform(image), f_px=f_px))
    inverse_depth = inverse_metric_depth(prediction)
    rgb = colorize(inverse_depth, color_scale(inverse_depth))
    Image.fromarray(rgb).save(output_path, compress_level=1)
    elapsed = time.monotonic() - started
    logger.info(
        f"Wrote {output_path} ({rgb.shape[1]}x{rgb.shape[0]}) "
        f"in {elapsed:.1f}s, focal {float(prediction['focallength_px']):.1f}px."
    )


def decode_frames(
    container: av.container.InputContainer,
    stream: av.VideoStream,
    transform: Transform,
    max_width: int | None,
) -> Iterator[torch.Tensor]:
    """Yield normalized upright frames from a video container.

    Args:
        container: Open input container.
        stream: Video stream to decode.
        transform: RGB-to-tensor transform bound to the model device.
        max_width: Optional downscale width limit.

    Yields:
        Normalized ``(3, H, W)`` tensors, one per frame.
    """
    for frame in container.decode(stream):
        image, _scale = resize_to_width(upright(frame), max_width)
        yield transform(image)


def predict_video(
    model: DepthPro2,
    transform: Transform,
    input_path: Path,
    output_path: Path,
    window: int,
    overlap: int,
    max_width: int | None,
) -> None:
    """Predict depth for a video and write a colour MP4.

    Args:
        model: Loaded Depth Pro 2 model.
        transform: RGB-to-tensor transform bound to the model device.
        input_path: Video to process.
        output_path: MP4 path to write.
        window: Frames attended together per clip.
        overlap: Frames shared between consecutive clips.
        max_width: Optional downscale width limit.

    Raises:
        ValueError: If no frames could be decoded from the video.
    """
    started = time.monotonic()
    count = 0
    scale: float | None = None
    with av.open(str(input_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate or 30.0)
        frames = decode_frames(container, stream, transform, max_width)
        predictions = model.infer_video(frames, window, overlap, mode="buffered")
        with VideoWriter(output_path, fps) as writer:
            for prediction in predictions:
                tensors = required_tensors(prediction)
                inverse_depth = inverse_metric_depth(tensors)
                if scale is None:
                    scale = color_scale(inverse_depth)
                    logger.info(
                        f"First frame: focal {float(tensors['focallength_px']):.1f}px, "
                        f"colour scale {scale:.3g}."
                    )
                writer.write(colorize(inverse_depth, scale))
                count += 1
                if count % window == 0:
                    elapsed = time.monotonic() - started
                    logger.info(
                        f"{count} frames in {elapsed:.1f}s ({count / elapsed:.2f} fps)."
                    )
    if count == 0:
        raise ValueError(f"No frames decoded from {input_path}.")
    elapsed = time.monotonic() - started
    rate = count / elapsed
    logger.info(
        f"Wrote {output_path}: {count} frames in {elapsed:.1f}s ({rate:.2f} fps)."
    )


def peak_rss_gb() -> float:
    """Return the peak resident set size of this process in gigabytes.

    Returns:
        Peak RSS in GiB (ru_maxrss is bytes on macOS).
    """
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def main(argv: Sequence[str] | None = None) -> int:
    """Run the depth-conversion CLI.

    Args:
        argv: Arguments to parse, or None for sys.argv.

    Returns:
        Process exit code: 0 on success, 2 on invalid input.
    """
    config = parse_args(argv)
    if not config.input_path.is_file():
        logger.error(f"Input not found: {config.input_path}")
        return 2
    if config.overlap < 0 or config.overlap >= config.window:
        logger.error(f"Invalid overlap {config.overlap} for window {config.window}.")
        return 2
    if config.max_width is not None and config.max_width < 1:
        logger.error("--max-width must be positive.")
        return 2
    expected_suffix = ".mp4" if is_video(config.input_path) else ".png"
    if config.output_path.suffix.lower() != expected_suffix:
        kind = "video" if expected_suffix == ".mp4" else "image"
        logger.error(
            f"Output for {kind} inputs must end in {expected_suffix}: "
            f"{config.output_path}"
        )
        return 2
    if config.output_path.resolve() == config.input_path.resolve():
        logger.error("Output path must differ from the input path.")
        return 2

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        model, transform = load_model(
            config.preset, config.precision, config.device_name
        )
        if is_video(config.input_path):
            predict_video(
                model,
                transform,
                config.input_path,
                config.output_path,
                config.window,
                config.overlap,
                config.max_width,
            )
        else:
            predict_image(
                model,
                transform,
                config.input_path,
                config.output_path,
                config.max_width,
            )
    except (OSError, RuntimeError, ValueError) as error:
        logger.exception(f"Failed: {error}")
        return 1
    logger.info(f"Peak memory: {peak_rss_gb():.2f} GB RSS.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
