"""Typed configuration schema for depth conversion."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple

import msgspec

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import numpy as np
    import torch
    from depth_pro_2 import DepthPro2


class ModelPreset(StrEnum):
    """Depth Pro 2 model preset names."""

    S = "depthpro2-s"
    B = "depthpro2-b"
    L = "depthpro2-l"
    H = "depthpro2-h"


class Precision(StrEnum):
    """Autocast precision names."""

    AUTO = "auto"
    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"


class Device(StrEnum):
    """Device names."""

    AUTO = "auto"
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"


class Config(msgspec.Struct):
    """Command-line configuration for depth conversion."""

    input_path: Path
    output_path: Path
    preset: ModelPreset
    precision: Precision
    device: Device
    window: int
    overlap: int
    max_width: int | None


class ModelBundle(NamedTuple):
    """Loaded model and its input transform."""

    model: DepthPro2
    transform: Callable[[np.ndarray], torch.Tensor]
