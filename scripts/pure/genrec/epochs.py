"""Matched-epoch read of the retrained finals: what each seed logged on the test row during training.

    python scripts/pure/genrec/epochs.py f3_a_id f4_a_id_mlp_aux f4_a_gen_shared_nocond
    python scripts/pure/genrec/epochs.py base=f3_a_id at=64-76,88 metric=hr@10 from=56 f3_a_id f4_a_id_mlp_aux_e92

A final run (`final_epochs`) evaluates on the test row every few epochs and writes the line to `log.txt`; the last
epoch is the reported number. Variants whose `final_epochs` differ are not comparable at their last epoch while the
curves still rise, so this prints, per variant, the mean over seeds at every logged epoch and, with base=<name>, the
per-seed differences against that variant at an epoch (`88`) or over a window of logged epochs (`64-76`), with the t
of the seed-paired differences. These are the logged aggregates, not per-user ranks: no bootstrap interval.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kurec.config import RUNS_DIR  # noqa: E402
from kurec.pure.genrec.curves import log_curve, paired_diff, window_values  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
names = [a for a in sys.argv[1:] if "=" not in a]
metric = opt.get("metric", "ndcg@10")
first = int(opt.get("from", 56))


def curves(name):
    """One {epoch: value} per finished seed of a final (the latest run directory of each seed)."""
    out = []
    for seed in range(3):
        d = sorted(RUNS_DIR.glob(f"*_pure_gen_{name}_s{seed}"))
        if d and (d[-1] / "metrics.json").exists():
            out.append(log_curve((d[-1] / "log.txt").read_text(encoding="utf-8", errors="replace"), metric))
    return out


C = {n: curves(n) for n in names}
epochs = sorted({e for cs in C.values() for c in cs for e in c if e >= first})
print(f"{metric}; variant (seeds)".ljust(40) + " ".join(f"{e:>7d}" for e in epochs))
for n, cs in C.items():
    if not cs:
        print(n, "no finished seeds")
        continue
    row = [f"{np.mean([c[e] for c in cs]):.4f}" if all(e in c for c in cs) else "-" for e in epochs]
    print(f"{n} ({len(cs)})".ljust(40) + " ".join(f"{r:>7s}" for r in row))
for spec in [s for s in opt.get("at", "").split(",") if s]:
    base = window_values(C.get(opt.get("base"), []), spec)
    print(f"-- epochs {spec}: mean over seeds (per seed)" + (f"; minus {opt['base']} per seed, t paired by seed" if base is not None else ""))
    for n, cs in C.items():
        v = window_values(cs, spec)
        if v is None:
            continue
        line = f"   {n:36s} {v.mean():.4f} ({' / '.join(f'{x:.4f}' for x in v)})"
        if base is not None and n != opt["base"] and len(v) == len(base):
            mean, d, t = paired_diff(v, base)
            line += f" | {mean:+.4f} ({' / '.join(f'{x:+.4f}' for x in d)}) t {t:.1f}"
        print(line)
