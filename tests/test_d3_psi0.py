"""D3 expansion must preserve both the pretrained overlap and new initializers."""

import pytest
import torch

from psi.models.d3_weights import resize_d3_projections


def projections(width, horizon):
    shapes = {
        "action_proj_in.ac_proj.0.weight": (width, width),
        "action_proj_in.ac_proj.0.bias": (width,),
        "action_proj_in.ac_proj.2.weight": (5, width),
        "action_proj_out.linear.weight": (width, 5),
        "action_proj_out.linear.bias": (width,),
        "obs_proj._obs_proc.1.weight": (5, width),
        "action_proj_in.dec_pos": (horizon, 5),
        "transformer.weight": (5, 5),
    }
    return {name: torch.randn(shape) for name, shape in shapes.items()}


@pytest.mark.parametrize("source_width,source_steps", [(36, 16), (55, 40)])
def test_pretrained_overlap_and_new_coordinates(source_width, source_steps):
    source = projections(source_width, source_steps)
    target = projections(55, 50)
    actual = resize_d3_projections(source, target)
    for name, original in source.items():
        overlap = tuple(slice(0, n) for n in original.shape)
        expected = target[name].clone()
        expected[overlap] = original
        assert torch.equal(actual[name], expected), name


def test_reject_incompatible_hidden_axis():
    source = projections(36, 16)
    source["action_proj_out.linear.weight"] = torch.randn(36, 6)
    with pytest.raises(ValueError, match="hidden dimension"):
        resize_d3_projections(source, projections(55, 50))


def test_reject_missing_pretrained_position_table():
    source = projections(36, 16)
    del source["action_proj_in.dec_pos"]
    with pytest.raises(ValueError, match="dec_pos"):
        resize_d3_projections(source, projections(55, 50))
