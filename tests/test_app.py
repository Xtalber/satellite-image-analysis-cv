"""Unit tests for Satellite Image Analysis."""
import torch
from src.model import SatelliteMLP


def test_satellite_mlp_forward():
    m = SatelliteMLP(36, 6)
    x = torch.randn(8, 36)
    out = m(x)
    assert out.shape == (8, 6)
