"""Image and video depth prediction and writing."""

import resource
import sys
import time
from collections.abc import Iterator

import av
import numpy as np
import torch
from depth_pro_2 import load_rgb, upright
from depth_pro_2.cli import VideoWriter
from loguru import logger
from PIL import Image

from apple_depth.model import colorize_prediction
from apple_depth.schema import Config, ModelBundle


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


def _elapsed_seconds(started: float) -> float:
    """Return seconds elapsed since a monotonic start time.

    Args:
        started: Value previously returned by ``time.monotonic()``.

    Returns:
        Seconds elapsed since ``started``.
    """
    return time.monotonic() - started


def predict_image(config: Config, bundle: ModelBundle) -> None:
    """Predict depth for one image and write a colour PNG.

    Args:
        config: Parsed command-line configuration.
        bundle: Loaded model and its input transform.
    """
    image, f_px = load_rgb(config.input_path)
    image, scale = resize_to_width(image, config.max_width)
    if f_px is not None:
        f_px *= scale
    started = time.monotonic()
    prediction = bundle.model.infer(bundle.transform(image), f_px=f_px)
    rgb, _scale, focal_px = colorize_prediction(prediction)
    Image.fromarray(rgb).save(config.output_path, compress_level=1)
    elapsed = _elapsed_seconds(started)
    logger.info(
        f"Wrote {config.output_path} ({rgb.shape[1]}x{rgb.shape[0]}) "
        f"in {elapsed:.1f}s, focal {focal_px:.1f}px."
    )


def decode_frames(
    container: av.container.InputContainer,
    stream: av.VideoStream,
    bundle: ModelBundle,
    max_width: int | None,
) -> Iterator[torch.Tensor]:
    """Yield normalized upright frames from a video container.

    Args:
        container: Open input container.
        stream: Video stream to decode.
        bundle: Loaded model bundle; its transform is applied to each frame.
        max_width: Optional downscale width limit.

    Yields:
        Normalized ``(3, H, W)`` tensors, one per frame.
    """
    for frame in container.decode(stream):
        image, _scale = resize_to_width(upright(frame), max_width)
        yield bundle.transform(image)


def predict_video(config: Config, bundle: ModelBundle) -> None:
    """Predict depth for a video and write a colour MP4.

    Args:
        config: Parsed command-line configuration.
        bundle: Loaded model and its input transform.

    Raises:
        ValueError: If no frames could be decoded from the video.
    """
    started = time.monotonic()
    count = 0
    scale: float | None = None
    with av.open(str(config.input_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate or 30.0)
        frames = decode_frames(container, stream, bundle, config.max_width)
        predictions = bundle.model.infer_video(
            frames, config.window, config.overlap, mode="buffered"
        )
        with VideoWriter(config.output_path, fps) as writer:
            for prediction in predictions:
                rgb, scale, focal_px = colorize_prediction(prediction, scale)
                if count == 0:
                    logger.info(
                        f"First frame: focal {focal_px:.1f}px, "
                        f"colour scale {scale:.3g}."
                    )
                writer.write(rgb)
                count += 1
                if count % config.window == 0:
                    elapsed = _elapsed_seconds(started)
                    logger.info(
                        f"{count} frames in {elapsed:.1f}s ({count / elapsed:.2f} fps)."
                    )
    if count == 0:
        raise ValueError(f"No frames decoded from {config.input_path}.")
    elapsed = _elapsed_seconds(started)
    rate = count / elapsed
    logger.info(
        f"Wrote {config.output_path}: {count} frames in {elapsed:.1f}s "
        f"({rate:.2f} fps)."
    )


def peak_rss_gb() -> float:
    """Return the peak resident set size of this process in gigabytes.

    Returns:
        Peak RSS in GB (``ru_maxrss`` is bytes on macOS, KiB on Linux).
    """
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024
    return rss_bytes / 1e9
