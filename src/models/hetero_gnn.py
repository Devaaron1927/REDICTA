from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, HeteroConv, SAGEConv

NODE = "household"
DEFAULT_EDGE_TYPES = [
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


class HeteroHouseholdGNN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        num_layers: int = 2,
        conv_type: str = "sage",
        edge_types: Optional[Iterable[str]] = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_layers = int(num_layers)
        self.conv_type = conv_type.lower()
        self.rel_names = list(edge_types) if edge_types is not None else DEFAULT_EDGE_TYPES
        self.edge_types = [(NODE, rel, NODE) for rel in self.rel_names]

        self.input_encoder = nn.Linear(self.in_channels, self.hidden_channels)
        self.layers = nn.ModuleList()
        for layer_idx in range(self.num_layers):
            convs = {}
            for edge_type in self.edge_types:
                if self.conv_type == "sage":
                    convs[edge_type] = SAGEConv((-1, -1), self.hidden_channels, aggr="mean")
                elif self.conv_type == "gat":
                    convs[edge_type] = GATConv((-1, -1), self.hidden_channels, heads=2, concat=False)
                else:
                    raise ValueError(f"Unsupported conv_type '{conv_type}'")
            self.layers.append(HeteroConv(convs, aggr="sum"))
        self.output_head = nn.Linear(self.hidden_channels, 1)

    def _edge_index_dict(self, graph) -> Dict[tuple, torch.Tensor]:
        if hasattr(graph, "edge_index_dict"):
            return graph.edge_index_dict
        if hasattr(graph, "edge_index"):
            return {self.edge_types[0]: graph.edge_index}
        raise TypeError("Expected a PyG HeteroData object with edge_index_dict")

    def _node_x_dict(self, graph) -> Dict[str, torch.Tensor]:
        if hasattr(graph, "x_dict"):
            return graph.x_dict
        if hasattr(graph, NODE):
            x = graph[NODE].x
            return {NODE: x}
        raise TypeError("Expected node feature dictionary on the graph")

    def forward(self, graph):
        x_dict = self._node_x_dict(graph)
        edge_index_dict = self._edge_index_dict(graph)

        h = {node_type: self.input_encoder(x) for node_type, x in x_dict.items()}
        for layer in self.layers:
            h = layer(h, edge_index_dict)
            h = {node_type: F.relu(x) for node_type, x in h.items()}
        logits = self.output_head(h[NODE]).squeeze(-1)
        return logits

    def predict_proba(self, graph):
        logits = self(graph)
        return torch.sigmoid(logits)


def make_model(
    name: str,
    in_channels: int,
    hidden_channels: int = 32,
    num_layers: int = 2,
    edge_types: Optional[Iterable[str]] = None,
) -> HeteroHouseholdGNN:
    name = (name or "sage").lower()
    if name not in {"sage", "gat"}:
        raise ValueError(f"Unsupported model '{name}'. Expected one of: sage, gat")
    return HeteroHouseholdGNN(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        conv_type=name,
        edge_types=edge_types,
    )
