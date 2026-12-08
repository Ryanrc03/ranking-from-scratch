"""A language-model backbone over semantic-ID tokens (the MiniOneRec / OneRec layout on one GPU).

A user's history becomes one token sequence: a short text prefix, then L code tokens per item. The backbone is any
Hugging Face causal LM (Qwen2.5 pretrained, or the same architecture with random weights, at any size). The code
tokens live in their own embedding table (L * k rows, tied between input and output) instead of the text vocabulary:
a code is scored only against the k codes of its level, restricted to the codes that continue the prefix to a real
item, so p(item) = prod_l p(c_l | history, c_1..c_{l-1}) is a distribution over the items.

Beam search feeds the candidate codes of a level as extra tokens after the history in the same forward pass: each one
attends to the history and to its own ancestors only (a tree-shaped attention mask), so the history is encoded once
however wide the beam is.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from kurec.pure.genrec.model import beam_ranks
from kurec.pure.genrec.sid import prefix_tables
from kurec.pure.nextitem.evaluate import summarize

NEG = float("-inf")
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update, scale * B A x; B starts at zero."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(r, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale, self.drop = alpha / r, nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale


def add_lora(model: nn.Module, r: int, alpha: float, targets=LORA_TARGETS, dropout: float = 0.0) -> int:
    """Freeze `model` and wrap its linear layers named in `targets`; returns how many were wrapped."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, r, alpha, dropout))
                n += 1
    return n


class SidLM(nn.Module):
    def __init__(self, backbone, codes: torch.Tensor, k: int, prefix_ids: torch.Tensor, hist_mask: bool = True,
                 emb_std: float | None = None):
        super().__init__()
        self.backbone, self.k, self.hist_mask = backbone, k, hist_mask
        self.n_items, self.levels = codes.shape
        t = prefix_tables(codes.cpu(), k)
        self.register_buffer("codes", codes.long().cpu(), persistent=False)
        self.register_buffer("prefix_ids", prefix_ids.long(), persistent=False)
        for lv in range(self.levels):
            self.register_buffer(f"allowed{lv}", t["allowed"][lv], persistent=False)
            self.register_buffer(f"child{lv}", t["child"][lv], persistent=False)
            self.register_buffer(f"node{lv}", t["item_prefix"][lv], persistent=False)
        self.sid_emb = nn.Embedding(self.levels * k, backbone.config.hidden_size)
        std = emb_std or float(backbone.get_input_embeddings().weight.float().std())
        nn.init.normal_(self.sid_emb.weight, std=std)
        self.text = None

    allowed = property(lambda self: [getattr(self, f"allowed{lv}") for lv in range(self.levels)])
    child = property(lambda self: [getattr(self, f"child{lv}") for lv in range(self.levels)])
    node = property(lambda self: [getattr(self, f"node{lv}") for lv in range(self.levels)])

    # ---- tokens -----------------------------------------------------------------------------------------------------
    def tokens(self, item: torch.Tensor) -> torch.Tensor:
        """Code tokens [B, W * L] of items [B, W]: level * k + code (a padded item gives the codes of item 1)."""
        off = torch.arange(self.levels, device=item.device) * self.k
        return (self.codes[(item - 1).clamp(min=0)] + off).flatten(1)

    def _text_emb(self, ids: torch.Tensor) -> torch.Tensor:
        return self.backbone.get_input_embeddings()(ids)

    def _states(self, emb: torch.Tensor, **kw):
        return self.backbone.model(inputs_embeds=emb, **kw)

    def _level(self, lv: int, q: torch.Tensor, node: torch.Tensor) -> torch.Tensor:
        """Logits [..., k] of the level-lv codes for states q at tree nodes `node`; codes that lead nowhere are -inf."""
        w = self.sid_emb.weight[lv * self.k:(lv + 1) * self.k].float()
        return (q.float() @ w.T).masked_fill(~self.allowed[lv][node], NEG)

    def _sequence(self, item: torch.Tensor) -> torch.Tensor:
        prefix = self._text_emb(self.prefix_ids)
        body = self.sid_emb(self.tokens(item)).to(prefix.dtype)
        return torch.cat([prefix[None].expand(item.shape[0], -1, -1), body], 1)

    # ---- next-item loss ---------------------------------------------------------------------------------------------
    def loss(self, w: dict) -> torch.Tensor:
        """Mean of -log p(item t | items before t) over the rows 1..n-1 of each window (item [B, W], n [B])."""
        item, n = w["item"], w["n"]
        width, p, lev = item.shape[1], self.prefix_ids.numel(), self.levels
        h = self._states(self._sequence(item)).last_hidden_state
        t = torch.arange(1, width, device=item.device)
        valid = t[None, :] < n[:, None]
        if self.hist_mask:  # an item of the history is not a candidate at evaluation, so it is not a target here
            earlier = torch.arange(width, device=item.device)[None, :] < t[:, None]  # [W - 1, W]
            valid = valid & ~((item[:, 1:, None] == item[:, None, :]) & earlier[None]).any(-1)
        rows, cols = valid.nonzero(as_tuple=True)
        y = item[:, 1:][rows, cols] - 1
        at = p + t[cols] * lev - 1  # the state that predicts the first code of the target
        nll = 0.0
        for lv in range(lev):
            nll = nll + F.cross_entropy(self._level(lv, h[rows, at + lv], self.node[lv][y]), self.codes[y, lv], reduction="none")
        return nll.mean()

    # ---- beam search ------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def beam(self, w: dict, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The `width` best next items of each window, best first, with their log-probabilities. The last row of a
        window is its target and is not read."""
        item, n = w["item"], w["n"]
        b, lev, k = item.shape[0], self.levels, self.k
        dev = item.device
        rows = torch.arange(b, device=dev)
        length = self.prefix_ids.numel() + (n - 1) * lev  # tokens of prefix + history
        emb = self._sequence(item[:, :-1])
        total_len = emb.shape[1]
        out = self._states(emb, use_cache=True)
        past, q = out.past_key_values, out.last_hidden_state[rows, length - 1][:, None, :]
        node = torch.zeros(b, 1, dtype=torch.long, device=dev)
        score = torch.zeros(b, 1, device=dev)
        anc = torch.zeros(b, 1, 0, dtype=torch.long, device=dev)  # cache slots of the ancestors of each beam
        seen = (torch.arange(total_len, device=dev)[None, :] < length[:, None])  # history tokens each row may read
        blocks = []
        for lv in range(lev):
            ok = (node >= 0)[..., None]
            logp = F.log_softmax(self._level(lv, q, node.clamp(min=0)), -1)
            logp = torch.where(ok & torch.isfinite(logp), logp, torch.full_like(logp, NEG))
            flat = (score[:, :, None] + logp).flatten(1)
            score, idx = flat.topk(min(width, flat.shape[1]), dim=1)
            parent, code = idx // k, idx % k
            node = self.child[lv][node.gather(1, parent).clamp(min=0), code]
            node = torch.where(torch.isfinite(score), node, torch.full_like(node, -1))
            if lv == lev - 1:
                break
            wb = code.shape[1]
            own = torch.arange(wb, device=dev)[None, :, None].expand(b, -1, 1)
            anc = torch.cat([anc.gather(1, parent[..., None].expand(-1, -1, anc.shape[2])), own], 2)
            blocks.append(wb)
            mask = [seen[:, None, :].expand(-1, wb, -1)]
            for j, size in enumerate(blocks):  # one block of cache slots per earlier level: only the ancestor is read
                mask.append(torch.arange(size, device=dev)[None, None, :] == anc[:, :, j:j + 1])
            mask = torch.cat(mask, 2)[:, None]
            pos = (length[:, None] + lv).expand(-1, wb)
            tok = self.sid_emb(lv * k + code).to(emb.dtype)
            out = self._states(tok, attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True)
            past, q = out.past_key_values, out.last_hidden_state
        keep = min(width, self.n_items)
        return node[:, :keep].clamp(min=0), score[:, :keep]

    # ---- text <-> ID alignment --------------------------------------------------------------------------------------
    def set_text(self, text: dict[int, list[int]], to_sid: list[int], to_text: list[int], eos: int, max_text: int = 64):
        """Token ids of each item's text (item id -> ids, truncated to max_text) and of the two connecting phrases."""
        longest = min(max_text, max(len(v) for v in text.values()))
        ids = torch.zeros(self.n_items + 1, longest, dtype=torch.long)
        length = torch.zeros(self.n_items + 1, dtype=torch.long)
        for i, v in text.items():
            v = v[:longest]
            ids[i, :len(v)], length[i] = torch.tensor(v, dtype=torch.long), len(v)
        dev = self.codes.device
        self.text = {"ids": ids.to(dev), "len": length.to(dev), "to_sid": torch.tensor(to_sid, device=dev),
                     "to_text": torch.tensor(to_text, device=dev), "eos": eos}

    def align_loss(self, items: torch.Tensor, mode: str) -> torch.Tensor:
        """text2sid: text + connecting phrase -> the item's codes (mean over items and levels).
        sid2text: the item's codes + connecting phrase -> its text and an end token (mean over text tokens)."""
        tx, lev, k = self.text, self.levels, self.k
        ids, ln = tx["ids"][items], tx["len"][items]
        m, dev = items.numel(), items.device
        rows = torch.arange(m, device=dev)
        sid = self.tokens(items[:, None])  # [M, L]
        if mode == "text2sid":
            sep = tx["to_sid"]
            pos = torch.arange(int(ln.max()) + sep.numel() + lev, device=dev)[None, :]
            rel = pos - ln[:, None]
            words = torch.where(rel < 0, ids.gather(1, pos.clamp(max=ids.shape[1] - 1).expand(m, -1)), sep[rel.clamp(0, sep.numel() - 1)])
            is_sid = (rel >= sep.numel()) & (rel < sep.numel() + lev)
            code = sid.gather(1, (rel - sep.numel()).clamp(0, lev - 1))
            e_text = self._text_emb(words)
            emb = torch.where(is_sid[..., None], self.sid_emb(code).to(e_text.dtype), e_text)
            h = self._states(emb).last_hidden_state
            y, nll = items - 1, 0.0
            for lv in range(lev):
                q = h[rows, ln + sep.numel() + lv - 1]
                nll = nll + F.cross_entropy(self._level(lv, q, self.node[lv][y]), self.codes[y, lv], reduction="none")
            return nll.mean() / lev
        sep = tx["to_text"]
        head = lev + sep.numel()
        pos = torch.arange(head + int(ln.max()) + 1, device=dev)[None, :].expand(m, -1)
        rel = pos - head
        words = torch.where(rel < 0, sep[(pos - lev).clamp(0, sep.numel() - 1)], ids.gather(1, rel.clamp(0, ids.shape[1] - 1)))
        words = torch.where(rel == ln[:, None], torch.full_like(words, tx["eos"]), words)
        e_text = self._text_emb(words)
        emb = torch.where((pos < lev)[..., None], self.sid_emb(sid.gather(1, pos.clamp(max=lev - 1))).to(e_text.dtype), e_text)
        h = self._states(emb).last_hidden_state
        target = (rel >= 0) & (rel <= ln[:, None])  # the text tokens and the end token
        r, c = target.nonzero(as_tuple=True)
        logits = self.backbone.lm_head(h[r, c - 1]).float()
        return F.cross_entropy(logits, words[r, c])


# ---- training and evaluation ----------------------------------------------------------------------------------------
def chunks(offset: torch.Tensor, drop: int, max_items: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Training spans [start, end) of rows: each user's rows without the last `drop`, cut into pieces of max_items from
    the end; pieces of fewer than two rows have nothing to predict and are left out."""
    start, end = [], []
    lo, hi = offset[:-1], offset[1:] - drop
    e = hi.clone()
    while True:
        s = torch.maximum(lo, e - max_items)
        ok = e - s >= 2
        if not bool(ok.any()):
            break
        start.append(s[ok])
        end.append(e[ok])
        e = torch.where(ok, s, lo)
    return torch.cat(start), torch.cat(end)


def _rows(data, start: torch.Tensor, end: torch.Tensor) -> dict:
    n = end - start
    idx = start[:, None] + torch.arange(int(n.max()), device=start.device)[None, :]
    valid = idx < end[:, None]
    return {"n": n, "item": data.cols["item"][idx.clamp(max=data.cols["item"].numel() - 1)] * valid}


@torch.no_grad()
def evaluate_lm(model: SidLM, data, drop: int, users: torch.Tensor, width: int, max_items: int, batch: int = 64, amp: bool = False):
    """Rank of each user's target (the last row once `drop` rows are removed) in the beam list, history items removed;
    n_items + 1 when the beam misses it. Users are processed in order of their window length."""
    model.eval()
    users = users.to(data.device)
    length = torch.minimum(data.lengths(drop)[users], torch.tensor(max_items + 1, device=data.device))
    order = torch.argsort(length)
    ranks = torch.zeros(users.numel(), dtype=torch.long)
    for part in order.split(batch):
        w = data.window(users[part], drop, max_items)
        rows = torch.arange(part.numel(), device=data.device)
        target = w["item"][rows, w["n"] - 1]
        history = w["item"].clone()
        history[rows, w["n"] - 1] = 0
        with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=amp):
            items, _ = model.beam({"item": w["item"], "n": w["n"]}, width)
        ranks[part.cpu()] = beam_ranks(items, target, history, data.n_items).cpu()
    return ranks.numpy()


def train_lm(cfg: dict, model: SidLM, data, drop: int, eval_drop: int | None = None, log=print, on_eval=None) -> list[dict]:
    """Train on every span of chunks(...). A batch holds as many spans of similar length as fit cfg["tokens"] tokens.
    With cfg["align"] > 0 that share of the steps also takes an alignment batch (alternating the two directions).
    The code embeddings learn at cfg["lr_emb"] (default: cfg["lr"]), everything else that is trainable at cfg["lr"].
    Evaluates cfg["eval_users"] users every cfg["eval_every"] epochs; on_eval(history) runs after each evaluation."""
    dev = data.device
    amp = bool(cfg.get("amp", True)) and dev.type == "cuda"
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    named = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    groups = [{"params": [p for k, p in named if k.startswith("sid_emb")], "base": cfg.get("lr_emb", cfg["lr"])},
              {"params": [p for k, p in named if not k.startswith("sid_emb")], "base": cfg["lr"]}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    start, end = chunks(data.offset, drop, cfg["max_items"])
    size = (end - start).cpu()
    per_item, fixed = model.levels, model.prefix_ids.numel()
    users = torch.randperm(data.n_users, generator=torch.Generator().manual_seed(0))[:cfg["eval_users"]]

    def batches():
        perm = torch.randperm(size.numel(), generator=gen)
        out = []
        for pool in perm.split(4096):  # sort by length inside a pool, so a batch pads little
            pool = pool[torch.argsort(size[pool], descending=True)]
            i = 0
            while i < pool.numel():
                take = max(1, cfg["tokens"] // (fixed + int(size[pool[i]]) * per_item))
                out.append(pool[i:i + take])
                i += take
        return [out[j] for j in torch.randperm(len(out), generator=gen).tolist()]

    steps_per_epoch = len(batches())
    total, step, t0, hist = steps_per_epoch * cfg["epochs"], 0, time.time(), []
    align_p, align_n, flip = cfg.get("align", 0.0), cfg.get("align_batch", 32), 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tot, tot_a, n_a, plan = 0.0, 0.0, 0, batches()
        for done, part in enumerate(plan, 1):
            warm = cfg.get("warmup", 0)
            factor = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base"] * max(factor, cfg.get("lr_floor", 0.0))
            opt.zero_grad(set_to_none=True)
            w = _rows(data, start[part.to(dev)], end[part.to(dev)])
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                loss = model.loss(w)
            loss.backward()
            tot += float(loss.detach())
            if align_p > 0 and float(torch.rand(1, generator=gen)) < align_p:
                items = torch.randint(1, model.n_items + 1, (align_n,), generator=gen).to(dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    extra = model.align_loss(items, ("text2sid", "sid2text")[flip % 2])
                (extra * cfg.get("align_w", 1.0)).backward()
                tot_a, n_a, flip = tot_a + float(extra.detach()), n_a + 1, flip + 1
            torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 1.0))
            opt.step()
            step += 1
            if cfg.get("log_every") and step % cfg["log_every"] == 0:
                log(f"  step {step}/{total} loss {tot / done:.4f} | {time.time() - t0:.0f}s")
        row = {"epoch": epoch, "seconds": time.time() - t0, "loss": tot / len(plan), "align_loss": tot_a / max(n_a, 1)}
        if eval_drop is not None and (epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]):
            ranks = evaluate_lm(model, data, eval_drop, users, cfg["width"], cfg["max_items"], cfg.get("eval_batch", 64), amp)
            row.update(summarize(ranks))
            log(f"epoch {epoch:3d} loss {row['loss']:.4f} align {row['align_loss']:.4f} | hr@10 {row['hr@10']:.4f} "
                f"ndcg@10 {row['ndcg@10']:.4f} hr@50 {row['hr@50']:.4f} | {row['seconds']:.0f}s")
        else:
            log(f"epoch {epoch:3d} loss {row['loss']:.4f} align {row['align_loss']:.4f} | {row['seconds']:.0f}s")
        hist.append(row)
        if on_eval is not None:
            on_eval(hist)
    return hist
