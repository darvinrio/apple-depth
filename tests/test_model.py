"""Characterization tests for required prediction tensors."""

import pytest
import torch

from main import required_tensors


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
