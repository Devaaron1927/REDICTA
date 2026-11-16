from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch import nn
from torch_geometric.utils import scatter

NODE = "household"
DEFAULT_RELATIONS = [
    "borrowmoney",
    "giveadvice",
    "helpdecision",
    "keroricecome",
    "keroricego",
    "lendmoney",
    "medic",
    "nonrel",
    "rel",
    "templecompany",
    "visitcome",
    "visitgo",
]


class RSPHouseholdModel(nn.Module):
    """A light-weight RSP-inspired relation-aware GNN with a GRU-style update."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        num_steps: int = 2,
        edge_types: Optional[Iterable[str]] = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_steps = int(num_steps)
        self.edge_types = list(edge_types) if edge_types is not None else DEFAULT_RELATIONS

        self.input_encoder = nn.Linear(self.in_channels, self.hidden_channels)
        self.relation_proj = nn.ModuleDict({
            rel: nn.Linear(self.hidden_channels, self.hidden_channels)
            for rel in self.edge_types
        })
        self.relation_attention = nn.ModuleDict({
            rel: nn.Linear(self.hidden_channels, 1)
            for rel in self.edge_types
        })
        self.gru = nn.GRUCell(self.hidden_channels, self.hidden_channels)
        self.readout = nn.Linear(self.hidden_channels, 1)

    def _edge_index_dict(self, graph):
        if hasattr(graph, "edge_index_dict"):
            return graph.edge_index_dict
        return { (NODE, rel, NODE): graph[NODE, rel, NODE].edge_index for rel in self.edge_types }

    def forward(self, graph):
        x = graph[NODE].x
        h = self.input_encoder(x)
        edge_index_dict = self._edge_index_dict(graph)

        for _ in range(self.num_steps):
            relation_messages = []
            for rel in self.edge_types:
                edge_key = (NODE, rel, NODE)
                if edge_key not in edge_index_dict:
                    continue
                edge_index = edge_index_dict[edge_key]
                if edge_index.numel() == 0:
                    continue
                src, dst = edge_index
                msg = self.relation_proj[rel](h[src])
                score = torch.sigmoid(self.relation_attention[rel](msg)).squeeze(-1)
                agg = torch.zeros(h.size(0), msg.size(-1), device=msg.device, dtype=msg.dtype)
                agg.index_add_(0, dst, score.unsqueeze(-1) * msg)
                relation_messages.append(agg)

            if relation_messages:
                pooled = torch.stack(relation_messages, dim=0).mean(dim=0)
            else:
                pooled = h.clone()
            h = self.gru(pooled, h)

        return self.readout(h).squeeze(-1)

    def predict_proba(self, graph):
        return torch.sigmoid(self(graph))


def make_rsp_model(
    in_channels: int,
    hidden_channels: int = 32,
    num_steps: int = 2,
    edge_types: Optional[Iterable[str]] = None,
) -> RSPHouseholdModel:
    return RSPHouseholdModel(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_steps=num_steps,
        edge_types=edge_types,
    )


def make_model(name: str, in_channels: int, hidden_channels: int = 32, num_steps: int = 2, edge_types=None):
    name = (name or "rsp").lower()
    if name in {"rsp", "rsp_gnn", "relation_aware"}:
        return make_rsp_model(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_steps=num_steps,
            edge_types=edge_types,
        )
    raise ValueError(f"Unsupported model '{name}'. Expected 'rsp'.")
