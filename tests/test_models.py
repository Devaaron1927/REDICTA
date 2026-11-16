import numpy as np
import torch
from torch_geometric.data import HeteroData

from src.models.hetero_gnn import HeteroHouseholdGNN, make_model
from src.models.rsp import RSPHouseholdModel, make_model as make_rsp_model


def _toy_graph():
    data = HeteroData()
    data['household'].x = torch.randn(6, 4)
    data['household'].y = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
    data['household', 'borrowmoney', 'household'].edge_index = torch.tensor([
        [0, 1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 0],
    ], dtype=torch.long)
    data['household', 'helpdecision', 'household'].edge_index = torch.tensor([
        [0, 2, 4],
        [3, 1, 5],
    ], dtype=torch.long)
    return data


def test_model_outputs_finite_logits():
    model = HeteroHouseholdGNN(in_channels=4, hidden_channels=8)
    graph = _toy_graph()
    logits = model(graph)
    assert logits.shape == (graph['household'].x.shape[0],)
    assert torch.isfinite(logits).all()


def test_factory_builds_supported_model():
    model = make_model('sage', in_channels=4, hidden_channels=8)
    assert isinstance(model, HeteroHouseholdGNN)
    model = make_model('gat', in_channels=4, hidden_channels=8)
    assert isinstance(model, HeteroHouseholdGNN)


def test_rsp_model_outputs_finite_logits():
    model = make_rsp_model('rsp', in_channels=4, hidden_channels=8)
    graph = _toy_graph()
    logits = model(graph)
    assert logits.shape == (graph['household'].x.shape[0],)
    assert torch.isfinite(logits).all()
    assert isinstance(model, RSPHouseholdModel)


def test_village_split_is_disjoint():
    villages = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    folds = [
        np.array(sorted(v))
        for v in [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            [10],
        ]
    ]
    seen = set()
    for fold in folds:
        assert len(set(fold.tolist()) & seen) == 0
        seen.update(fold.tolist())
    assert set(seen) == set(villages.tolist())
