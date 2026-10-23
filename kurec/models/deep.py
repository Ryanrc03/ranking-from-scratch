"""Deep CTR models on (categorical field indices, dense vector) inputs: Embedding+MLP, DeepFM, DCN-v2.

All three share FieldEmbedding (one table, per-field offsets) and the MLP tower; they differ only in the explicit
interaction part (docs/DEEP_CTR.zh-CN.md §3). fit() evaluates valid AUC several times per epoch, keeps the best
weights and returns the curve, which is what the one-epoch-phenomenon experiment reads.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from kurec.metrics import auc, logloss


class FieldEmbedding(nn.Module):
    def __init__(self, cardinalities: list[int], dim: int, std: float = 0.01):
        super().__init__()
        self.embedding = nn.Embedding(int(sum(cardinalities)), dim)
        nn.init.normal_(self.embedding.weight, std=std)
        self.register_buffer("offsets", torch.tensor(np.concatenate([[0], np.cumsum(cardinalities)[:-1]]), dtype=torch.long))

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight

    def forward(self, cat: torch.Tensor) -> torch.Tensor:  # [B, F] -> [B, F, d]
        return self.embedding(cat + self.offsets)


def fm_interaction(v: torch.Tensor) -> torch.Tensor:
    """Sum over field pairs i<j of <v_i, v_j>, via 0.5 * ((sum v)^2 - sum v^2). [B, F, d] -> [B]."""
    return 0.5 * (v.sum(1).pow(2) - v.pow(2).sum(1)).sum(-1)


class CrossLayer(nn.Module):
    """DCN-v2 full-rank cross: x_{l+1} = x_0 * (W x_l + b) + x_l."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return x0 * self.linear(xl) + xl


def mlp(in_dim: int, hidden, dropout: float) -> tuple[nn.Sequential, int]:
    layers = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
        in_dim = h
    return nn.Sequential(*layers), in_dim


class EmbMLP(nn.Module):
    def __init__(self, cardinalities, n_dense, dim=16, hidden=(512, 256, 128), dropout=0.1):
        super().__init__()
        self.emb = FieldEmbedding(cardinalities, dim)
        self.tower, out = mlp(len(cardinalities) * dim + n_dense, hidden, dropout)
        self.head = nn.Linear(out, 1)

    def inputs(self, cat, dense):
        e = self.emb(cat)
        return e, torch.cat([e.flatten(1), dense], dim=1)

    def forward(self, cat, dense):
        _, x = self.inputs(cat, dense)
        return self.head(self.tower(x)).squeeze(-1)


class DeepFM(EmbMLP):
    """Linear + FM over all field vectors (dense column j enters as x_j * v_j) + the MLP tower on shared embeddings."""

    def __init__(self, cardinalities, n_dense, dim=16, hidden=(512, 256, 128), dropout=0.1):
        super().__init__(cardinalities, n_dense, dim, hidden, dropout)
        self.lin_cat = FieldEmbedding(cardinalities, 1)
        self.lin_dense = nn.Linear(n_dense, 1)
        self.dense_v = nn.Parameter(torch.randn(n_dense, dim) * 0.01)

    def forward(self, cat, dense):
        e, x = self.inputs(cat, dense)
        linear = self.lin_cat(cat).sum((1, 2)) + self.lin_dense(dense).squeeze(-1)
        fm = fm_interaction(torch.cat([e, dense.unsqueeze(-1) * self.dense_v], dim=1))
        return linear + fm + self.head(self.tower(x)).squeeze(-1)


class DCNv2(EmbMLP):
    """Stacked DCN-v2: n_cross full-rank cross layers on x_0 = [embeddings, dense], then the MLP tower."""

    def __init__(self, cardinalities, n_dense, dim=16, hidden=(512, 256, 128), dropout=0.1, n_cross=3):
        super().__init__(cardinalities, n_dense, dim, hidden, dropout)
        self.cross = nn.ModuleList([CrossLayer(len(cardinalities) * dim + n_dense) for _ in range(n_cross)])

    def forward(self, cat, dense):
        _, x0 = self.inputs(cat, dense)
        x = x0
        for layer in self.cross:
            x = layer(x0, x)
        return self.head(self.tower(x)).squeeze(-1)


ARCHS = {"mlp": EmbMLP, "deepfm": DeepFM, "dcnv2": DCNv2}


def build_model(arch: str, cardinalities, n_dense: int, seed: int = 0, **kw) -> nn.Module:
    torch.manual_seed(seed)
    if arch != "dcnv2":
        kw.pop("n_cross", None)
    return ARCHS[arch](list(cardinalities), n_dense, **kw)


def popularity_weights(video_ids: np.ndarray, alpha: float = 0.5, clip: float | None = 10.0) -> np.ndarray:
    """IPS-style loss weights with a popularity propensity: w ∝ n_video^-alpha (n = exposures of the row's video in the
    given rows), clipped at `clip` times the mean and normalised to mean 1 (docs/DEBIAS.zh-CN.md §3)."""
    _, inv, counts = np.unique(np.asarray(video_ids), return_inverse=True, return_counts=True)
    w = counts[inv].astype(np.float64) ** (-alpha)
    w /= w.mean()
    if clip is not None:
        for _ in range(50):  # clipping lowers the mean; renormalising can push values back over the cap
            w = np.minimum(w, clip)
            w /= w.mean()
            if w.max() <= clip + 1e-9:
                break
    return w.astype(np.float32)


def _device(device):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _long(a, dev) -> torch.Tensor:
    return torch.from_numpy(np.asarray(a, dtype=np.int64)).to(dev, non_blocking=True)


@torch.no_grad()
def predict(model: nn.Module, cat, dense, *extra, batch_size: int = 1 << 16, device=None) -> np.ndarray:
    """extra: further integer inputs row-aligned with cat (sequence pointers for kurec.models.din)."""
    dev = _device(device)
    model.to(dev).eval()  # no-op during fit; needed for a model rebuilt on CPU from model.pt
    batch_size = min(batch_size, getattr(model, "predict_batch_size", batch_size))
    out = None  # [n] for single-task models, [n, tasks] for kurec.models.mtl
    for a in range(0, cat.shape[0], batch_size):
        c = _long(cat[a:a + batch_size], dev)
        d = torch.from_numpy(np.asarray(dense[a:a + batch_size], dtype=np.float32)).to(dev)
        xs = [_long(x[a:a + batch_size], dev) for x in extra]
        p = torch.sigmoid(model(c, d, *xs)).double().cpu().numpy()
        if out is None:
            out = np.empty((cat.shape[0], *p.shape[1:]), dtype=np.float64)
        out[a:a + c.shape[0]] = p
    return out


def _valid_metrics(vy, p) -> dict:
    """Single task: valid_auc / valid_logloss. Several: per-task valid_auc_k / valid_logloss_k, valid_auc = their mean."""
    if p.ndim == 1:
        return {"valid_auc": auc(vy, p), "valid_logloss": logloss(vy, p)}
    out = {}
    for k in range(p.shape[1]):
        out[f"valid_auc_{k}"] = auc(vy[:, k], p[:, k])
        out[f"valid_logloss_{k}"] = logloss(vy[:, k], p[:, k])
    out["valid_auc"] = float(np.mean([out[f"valid_auc_{k}"] for k in range(p.shape[1])]))
    out["valid_logloss"] = float(np.mean([out[f"valid_logloss_{k}"] for k in range(p.shape[1])]))
    return out


def fit(model: nn.Module, stream, valid, label_col, lr: float = 1e-3, epochs: int = 3, evals_per_epoch: int = 4,
        patience: int = 4, weight_decay: float = 0.0, device=None, log_fn=print):
    """Train with Adam/BCE; evaluate valid AUC evals_per_epoch times per epoch; return (best model, info).

    valid = (cat, dense, y, *extra); stream batches = (cat, dense, y, *extra), extra passed to the model after dense.
    label_col: one column of the stream's y, or a list of columns for a multi-task model with one logit per task
    (loss = sum of the per-task BCEs; checkpoint chosen by the mean valid AUC; valid y then has those columns).
    """
    dev = _device(device)
    model.to(dev)
    vcat, vdense, vy, *vextra = valid
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    weighted = getattr(stream, "has_weight", False)
    steps = stream.steps_per_epoch
    eval_at = {round(k * steps / evals_per_epoch) for k in range(1, evals_per_epoch + 1)}
    history, best_auc, best_state, bad, step = [], -1.0, None, 0, 0
    t0 = time.time()
    run_loss, run_n = 0.0, 0
    for e in range(epochs):
        model.train()
        for i, (c, d, y, *extra) in enumerate(stream.epoch(e), start=1):
            w = torch.from_numpy(extra.pop().astype(np.float32)).to(dev, non_blocking=True) if weighted else None
            c = _long(c, dev)
            d = torch.from_numpy(d).to(dev, non_blocking=True)
            t = torch.from_numpy(y[:, label_col].astype(np.float32)).to(dev, non_blocking=True)
            logits = model(c, d, *[_long(x, dev) for x in extra])
            per_row = loss_fn(logits, t)
            if per_row.ndim == 2:  # several tasks: sum of the per-task losses
                per_row = per_row.sum(1)
            loss = (per_row * w).mean() if w is not None else per_row.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            run_loss += float(loss.detach()) * t.shape[0]
            run_n += t.shape[0]
            if i not in eval_at:
                continue
            p = predict(model, vcat, vdense, *vextra, device=dev)
            h = {"epoch": round(e + i / steps, 4), "step": step, "train_loss": run_loss / max(run_n, 1),
                 **_valid_metrics(vy, p), "seconds": round(time.time() - t0, 1)}
            history.append(h)
            run_loss, run_n = 0.0, 0
            if log_fn is not None:
                log_fn(f"epoch {h['epoch']:.2f} step {step} train_loss={h['train_loss']:.4f} "
                       f"valid_auc={h['valid_auc']:.4f} valid_logloss={h['valid_logloss']:.4f}")
            if h["valid_auc"] > best_auc:
                best_auc, bad = h["valid_auc"], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            model.train()
            if bad >= patience:
                break
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    best = max(history, key=lambda h: h["valid_auc"]) if history else {}
    info = {"history": history, "best_valid_auc": best_auc, "best_epoch": best.get("epoch"), "best_step": best.get("step"),
            "train_seconds": time.time() - t0, "steps_per_epoch": steps,
            "n_params": int(sum(p.numel() for p in model.parameters()))}
    return model, info
