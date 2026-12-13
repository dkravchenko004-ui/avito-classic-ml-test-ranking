"""Сеть с одним выходом. Потеря — ListNet внутри выдачи, цель — target / IDCG@10."""

import numpy as np
import torch
import torch.nn as nn

from ranker.conf import (
    MLP_BATCH_GROUPS,
    MLP_CLIP,
    MLP_CLIP_X,
    MLP_DROP_1,
    MLP_DROP_2,
    MLP_EPOCHS,
    MLP_EVAL_CHUNK,
    MLP_FILL,
    MLP_HIDDEN,
    MLP_LR,
    MLP_MID,
    MLP_SEED,
    MLP_TAIL_AVERAGE,
    MLP_THREADS,
    SKIP_FOR_TREES,
)
from ranker.layers.stack import ndcg_pieces

torch.set_num_threads(MLP_THREADS)


def _numeric_names(frame) -> list[str]:
    return [name for name in frame.columns if name not in SKIP_FOR_TREES]


def _standardize(train_col: np.ndarray, test_col: np.ndarray):
    mu = np.nanmean(train_col)
    sd = np.nanstd(train_col) + 1e-6

    def scale(values):
        return np.nan_to_num((values - mu) / sd, nan=MLP_FILL).clip(-MLP_CLIP_X, MLP_CLIP_X)

    return scale(train_col), scale(test_col)


def _mlp(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, MLP_HIDDEN),
        nn.LayerNorm(MLP_HIDDEN),
        nn.GELU(),
        nn.Dropout(MLP_DROP_1),
        nn.Linear(MLP_HIDDEN, MLP_MID),
        nn.GELU(),
        nn.Dropout(MLP_DROP_2),
        nn.Linear(MLP_MID, 1),
    )


def fit_list_mlp(train, test, seed: int = MLP_SEED, epochs: int = MLP_EPOCHS) -> np.ndarray:
    torch.manual_seed(seed)
    names = _numeric_names(train)
    sized, target, ideal, _ = ndcg_pieces(train)
    train_cols = []
    test_cols = []
    for name in names:
        scaled_train, scaled_test = _standardize(train[name].to_numpy(), test[name].to_numpy())
        train_cols.append(scaled_train)
        test_cols.append(scaled_test)
    X = torch.from_numpy(np.array(train_cols, dtype=np.float32).T.copy())
    del train_cols
    Z = torch.from_numpy(np.array(test_cols, dtype=np.float32).T.copy())
    del test_cols
    Y = torch.tensor(np.divide(target, ideal, out=np.zeros_like(target), where=ideal > 0), dtype=torch.float32)
    net = _mlp(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=MLP_LR, weight_decay=1e-4)
    ends = np.cumsum(sized)
    tail = []
    for _epoch in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(sized)).split(MLP_BATCH_GROUPS):
            lengths = sized[batch.numpy()]
            ids = np.repeat(np.arange(len(batch)), lengths)
            ix = torch.from_numpy(np.arange(len(ids)) + (ends[batch.numpy()] - np.cumsum(lengths))[ids])
            scores = net(X[ix]).flatten().clamp(-MLP_CLIP, MLP_CLIP)
            denom = torch.zeros(len(batch)).index_add_(0, torch.from_numpy(ids), scores.exp())
            loss = ((denom.log()[ids] - scores) * Y[ix]).sum() / len(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tail.append(torch.cat([net(chunk) for chunk in Z.split(MLP_EVAL_CHUNK)]).flatten().numpy())
        blended = np.mean(tail[-MLP_TAIL_AVERAGE:], axis=0)
    return blended
