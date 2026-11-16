from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models.hetero_gnn import make_model

N = "household"
K = 5
SEEDS = [13, 17, 23, 29, 31]
PROCESSED_PATH = Path("data/processed/villages.pt")


def make_folds(villages: Iterable[int], k: int, seed: int):
    rng = np.random.RandomState(seed)
    vs = np.array(sorted(villages), dtype=int)
    rng.shuffle(vs)
    return [vs[i::k] for i in range(k)]


def load_graphs(path: str | Path = PROCESSED_PATH):
    data = torch.load(Path(path), weights_only=False)
    return data["graphs"]


def _village_oof(graphs, model_name: str, seed: int, epochs: int = 25, lr: float = 1e-3):
    labeled = [v for v in sorted(graphs) if bool(graphs[v][N].has_label.all())]
    folds = make_folds(labeled, K, seed)
    oof = {v: None for v in labeled}
    y_all = {}
    for test_v in folds:
        test_set = set(int(v) for v in test_v)
        train_villages = [v for v in labeled if v not in test_set]
        model = make_model(model_name, in_channels=graphs[labeled[0]][N].x.shape[1], hidden_channels=32)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        for _ in range(epochs):
            model.train()
            total_loss = 0.0
            count = 0
            for v in train_villages:
                g = graphs[v]
                y = g[N].y.float()
                logits = model(g)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(y)
                count += len(y)
            if count == 0:
                break

        model.eval()
        with torch.no_grad():
            for v in test_v:
                g = graphs[int(v)]
                logits = model(g)
                probs = torch.sigmoid(logits)
                oof[int(v)] = probs.cpu().numpy().astype(np.float64)
                y_all[int(v)] = g[N].y.cpu().numpy().astype(np.float64)
    return oof, y_all


def evaluate_graph_model(graphs, model_name: str = "sage", seed: int = 13):
    labeled = [v for v in sorted(graphs) if bool(graphs[v][N].has_label.all())]
    oof = np.zeros(len(labeled) * 0)
    if not labeled:
        return {}, {}

    per_seed = []
    for s in SEEDS:
        fold_oof, y_map = _village_oof(graphs, model_name, s)
        full_pred = []
        full_y = []
        full_vid = []
        for v in sorted(labeled):
            full_pred.append(fold_oof[v])
            full_y.append(y_map[v])
            full_vid.append(np.full(len(y_map[v]), v, dtype=int))
        full_pred = np.concatenate(full_pred)
        full_y = np.concatenate(full_y)
        full_vid = np.concatenate(full_vid)
        per_seed.append((roc_auc_score(full_y, full_pred), average_precision_score(full_y, full_pred)))
    return per_seed, labeled


if __name__ == "__main__":
    graphs = load_graphs()
    for model_name in ["sage", "gat"]:
        scores, villages = evaluate_graph_model(graphs, model_name=model_name, seed=13)
        print(model_name, scores)
