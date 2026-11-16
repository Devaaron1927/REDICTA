import torch
from pathlib import Path
import numpy as np
import pytest

D = Path("data/processed/villages.pt")
pytestmark = pytest.mark.skipif(not D.exists(), reason="run build_graph first")


@pytest.fixture(scope="module")
def graphs():
    return torch.load(D, weights_only=False)["graphs"]


def test_village_count(graphs):
    assert len(graphs) == 75


def test_labeled_village_count(graphs):
    assert sum(bool(g["household"].has_label.all()) for g in graphs.values()) == 49


def test_feature_width_is_consistent(graphs):
    widths = {g["household"].x.shape[1] for g in graphs.values()}
    assert len(widths) == 1, f"feature widths differ: {widths}"


def test_no_nan_inf(graphs):
    for v, g in graphs.items():
        assert torch.isfinite(g["household"].x).all(), v


def test_edges_in_range_no_self_loops(graphs):
    for v, g in graphs.items():
        n = g["household"].x.shape[0]
        for et in g.edge_types:
            ei = g[et].edge_index
            assert ei.max() < n and ei.min() >= 0
            assert (ei[0] != ei[1]).all()


def test_labels_binary(graphs):
    for v, g in graphs.items():
        h = g["household"]
        if h.has_label.all():
            assert set(h.y.unique().tolist()) <= {0, 1}, v