"""Model loading and prediction colourisation."""

from collections.abc import Callable

import numpy as np
import torch
from depth_pro_2 import create_model_and_transforms
from depth_pro_2.cli import color_scale, colorize, inverse_metric_depth
from depth_pro_2.streaming import Prediction
from depth_pro_2.utils import default_device
from loguru import logger

from apple_depth.schema import Device, ModelBundle, ModelPreset, Precision

PRECISIONS: dict[Precision, torch.dtype] = {
    Precision.BF16: torch.bfloat16,
    Precision.FP16: torch.float16,
    Precision.FP32: torch.float32,
}

Transform = Callable[[np.ndarray], torch.Tensor]


def load_model(
    preset: ModelPreset, precision: Precision, device: Device
) -> ModelBundle:
    """Load a Depth Pro 2 model and its input transform.

    Args:
        preset: Model preset, e.g. ``ModelPreset.S``.
        precision: Autocast precision, or ``Precision.AUTO`` for the default.
        device: Device to load onto, or ``Device.AUTO`` for the default device.

    Returns:
        The model on the chosen device and the RGB-to-tensor transform.
    """
    resolved_device = (
        default_device() if device is Device.AUTO else torch.device(device.value)
    )
    resolved_precision = None if precision is Precision.AUTO else PRECISIONS[precision]
    logger.info(f"Loading {preset.value} onto {resolved_device} ...")
    model, transform = create_model_and_transforms(
        preset.value, resolved_device, resolved_precision
    )
    logger.info(f"Loaded {preset.value} on {resolved_device} in {model.precision}.")
    return ModelBundle(model=model, transform=transform)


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


def colorize_prediction(
    prediction: Prediction, scale: float | None = None
) -> tuple[np.ndarray, float, float]:
    """Colourise a prediction into an RGB depth image.

    Args:
        prediction: Model prediction mapping.
        scale: Colour scale to map to the top of the colour map, or None to
            derive it from this prediction.

    Returns:
        RGB uint8 image, the colour scale used, and the focal length in pixels.

    Raises:
        ValueError: If inverse depth or focal length is missing.
    """
    tensors = required_tensors(prediction)
    inverse_depth = inverse_metric_depth(tensors)
    resolved_scale = color_scale(inverse_depth) if scale is None else scale
    return (
        colorize(inverse_depth, resolved_scale),
        resolved_scale,
        float(tensors["focallength_px"]),
    )
