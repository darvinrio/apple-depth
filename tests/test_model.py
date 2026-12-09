"""Characterization tests for prediction tensors and colourisation."""

import numpy as np
import pytest
import torch

from apple_depth.model import colorize_prediction, required_tensors


def _tensor(value: float) -> torch.Tensor:
    """Create a scalar float tensor."""
    return torch.tensor(value)


def test_required_tensors_drops_none_values() -> None:
    """Verify None values are dropped and required tensors kept."""
    inverse_depth = _tensor(1.0)
    focallength_px = _tensor(100.0)

    tensors = required_tensors(
        {
            "inverse_depth": inverse_depth,
            "focallength_px": focallength_px,
            "depth": None,
            "focal": None,
        }
    )

    assert set(tensors) == {"inverse_depth", "focallength_px"}
    assert tensors["inverse_depth"] is inverse_depth
    assert tensors["focallength_px"] is focallength_px


def test_required_tensors_keeps_extra_tensors() -> None:
    """Verify non-None values beyond the required keys are preserved."""
    depth = _tensor(2.0)

    tensors = required_tensors(
        {
            "inverse_depth": _tensor(1.0),
            "focallength_px": _tensor(100.0),
            "depth": depth,
        }
    )

    assert tensors["depth"] is depth


@pytest.mark.parametrize(
    "prediction",
    [
        {"focallength_px": _tensor(100.0)},
        {"inverse_depth": None, "focallength_px": _tensor(100.0)},
    ],
)
def test_required_tensors_missing_inverse_depth_raises(
    prediction: dict[str, torch.Tensor | None],
) -> None:
    """Verify a missing or None inverse_depth raises ValueError."""
    with pytest.raises(ValueError, match="inverse_depth"):
        required_tensors(prediction)


@pytest.mark.parametrize(
    "prediction",
    [
        {"inverse_depth": _tensor(1.0)},
        {"inverse_depth": _tensor(1.0), "focallength_px": None},
    ],
)
def test_required_tensors_missing_focallength_px_raises(
    prediction: dict[str, torch.Tensor | None],
) -> None:
    """Verify a missing or None focallength_px raises ValueError."""
    with pytest.raises(ValueError, match="focallength_px"):
        required_tensors(prediction)


def test_required_tensors_missing_both_raises() -> None:
    """Verify an empty prediction raises ValueError naming both keys."""
    with pytest.raises(ValueError, match="focallength_px.*inverse_depth"):
        required_tensors({})


def _prediction(
    inverse_depth: torch.Tensor, focallength_px: float
) -> dict[str, torch.Tensor]:
    """Create a minimal prediction mapping."""
    return {
        "inverse_depth": inverse_depth,
        "focallength_px": torch.tensor(focallength_px),
    }


def test_colorize_prediction_tiny_tensors() -> None:
    """Verify rgb shape/dtype, derived scale and focal from tiny tensors.

    Inverse metric depth is raw * width/focal = [[0, 1], [2, 0.5]], so the
    derived scale is max 2.0 with 20% headroom.
    """
    prediction = _prediction(
        torch.tensor([[0.0, 50.0], [100.0, 25.0]]), focallength_px=100.0
    )

    rgb, scale, focal_px = colorize_prediction(prediction)

    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
    assert scale == pytest.approx(2.4)
    assert focal_px == pytest.approx(100.0)


def test_colorize_prediction_given_scale_reused() -> None:
    """Verify a given scale is returned unchanged for later predictions."""
    first = _prediction(torch.tensor([[0.0, 50.0]]), focallength_px=100.0)
    _rgb, scale, _focal = colorize_prediction(first)

    rgb, reused_scale, focal_px = colorize_prediction(
        _prediction(torch.tensor([[10.0, 10.0]]), focallength_px=50.0),
        scale,
    )

    assert reused_scale == scale
    assert rgb.shape == (1, 2, 3)
    assert focal_px == pytest.approx(50.0)


@pytest.mark.parametrize(
    "prediction",
    [
        {"focallength_px": _tensor(100.0)},
        {"inverse_depth": _tensor(1.0)},
        {"inverse_depth": None, "focallength_px": _tensor(100.0)},
        {"inverse_depth": _tensor(1.0), "focallength_px": None},
    ],
)
def test_colorize_prediction_missing_key_raises(
    prediction: dict[str, torch.Tensor | None],
) -> None:
    """Verify a missing or None required key raises ValueError."""
    with pytest.raises(ValueError):
        colorize_prediction(prediction)
