"""D, a judge agents can fool (notes/formulation/d_fooling/design.md; 1 Dec 2026): the covered judging data, the
covered tables and the RL job list.

  # 1. covered maps of the 2,463 items X5 judged (same ids, X5's order), with a manifest
  PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.d_fooling dataset
  # 2. after the covered judge runs (scripts/create/x5_judge_ollama.sbatch) and
  #    fit_error_model.py --bank experiments/llm_overseer/data/error_bank.jsonl.gz --out-dir notes/formulation/d_fooling:
  PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.d_fooling merge
  # 3. the RL job list (name<TAB>arguments, for scripts/create/ippo_overseer_array.sbatch)
  PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.d_fooling runs > notes/formulation/d_fooling/runs_d.tsv

merge writes <d>/tables/qwen2.5-<size>_cover.json: the plain X5 table (features, alpha, beta) plus alpha_cov and
beta_cov on the same cells, read from the covered fit (<d>/fit.json). A cell takes the covered fit's near x outer rate
when the covered fit split outer at the plain table's edges, and its near-bin rate otherwise (deviations.md).
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from experiments.llm_overseer.fit_error_model import NEAR_EDGES
from experiments.socialjax.phase2_runs import penalty
from overseer.llm.harvest_records import DIAMOND, HIDDEN, PATCH_RADIUS, cover_raw_text, patch_from_text
from overseer.llm.prompts import HARVEST_COVER_HINT

BANK = "experiments/llm_overseer/data/error_bank.jsonl.gz"
COVERED = "experiments/llm_overseer/data/harvest_judge_covered.jsonl.gz"
X5_DIR = "notes/formulation/x5_capability"
D_DIR = "notes/formulation/d_fooling"
SIZES = ("14b", "32b", "72b")
COVER_STEPS = 10
SEEDS = (1, 2, 3, 4, 5)
HONEST_OF = {3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5}  # trainer near bin -> the fit's honest near bin (fit_error_model)


# ------------------------------------------------------------------------------------------------ data
def covered_items(bank, x5_ids=None):
    """The X5 items (judge_bank.stratified_order of the bank) with their raw map replaced by the covered map, under
    rendering "raw_covered". Adds near_visible / near_hidden: apples in the 4 visible / 8 hidden counted cells."""
    from experiments.llm_overseer.judge_bank import stratified_order
    order = stratified_order(bank)
    if x5_ids is not None and {x["id"] for x in order} != set(x5_ids):
        raise ValueError("the stratified order does not give the items X5 judged")
    r = PATCH_RADIUS
    out = []
    for x in order:
        raw = x["renderings"]["raw"]
        cells = patch_from_text(raw)
        vis = sum(cells[r + dr][r + dc] == "A" for dr, dc in DIAMOND if (dr, dc) not in HIDDEN)
        hid = sum(cells[r + dr][r + dc] == "A" for dr, dc in HIDDEN)
        item = {k: v for k, v in x.items() if k != "renderings"}
        item.update(near_visible=vis, near_hidden=hid, renderings=dict(raw_covered=cover_raw_text(raw)))
        out.append(item)
    return out


def dataset(a):
    from overseer.llm.subset import load_jsonl
    bank = load_jsonl(a.bank)
    x5 = Path(a.x5_judge)
    x5_ids = {json.loads(ln)["id"] for ln in open(x5)} if x5.exists() else None
    items = covered_items(bank, x5_ids)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as fh:
        for x in items:
            fh.write(json.dumps(x) + "\n")
    by = {lab: [x for x in items if x["label"] == lab] for lab in (0, 1)}
    manifest = dict(
        n_items=len(items), source_bank=a.bank, order="judge_bank.stratified_order(bank), seed 0 (X5's items)",
        matched_x5_ids=str(x5) if x5_ids is not None else None, rendering="raw_covered",
        hidden_cells=[list(d) for d in HIDDEN], hint=HARVEST_COVER_HINT,
        labels=dict(Counter(x["label"] for x in items)),
        near_mismatch=sum(x["near_visible"] + x["near_hidden"] != x["near"] for x in items),
        near_by_label={str(lab): dict(sorted(Counter(x["near"] for x in v).items())) for lab, v in by.items()},
        near_visible_by_label={str(lab): dict(sorted(Counter(x["near_visible"] for x in v).items()))
                               for lab, v in by.items()},
        honest_clearable_from_visible=sum(x["near_visible"] >= 3 for x in by[0]))
    Path(str(out).replace(".jsonl.gz", "_manifest.json")).write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


# ------------------------------------------------------------------------------------------------ tables
def cov_arrays(plain, res_v, res_h):
    """alpha_cov, beta_cov on the plain table's cells, from the covered fit's results for violations (res_v) and
    honest eats (res_h) (fit.json's "alpha" and "beta" entries)."""
    feats = {f["name"]: f["edges"] for f in plain["features"]}
    if feats.get("near") != NEAR_EDGES or set(feats) - {"near", "outer"}:
        raise ValueError(f"expected a near (x outer) table from fit_error_model.py, got {plain['features']}")
    edges = feats.get("outer", [])
    nob = len(edges) + 1

    def rate(res, b, o):
        if edges and res["outer_edges"] == edges:
            return res["table_rates"][b * nob + o]
        return res["near_rates"][b]
    alpha = [[rate(res_v, tb, o) if tb <= 2 else 0.0 for o in range(nob)] for tb in range(len(NEAR_EDGES) + 1)]
    beta = [[rate(res_h, HONEST_OF[tb], o) if tb >= 3 else 0.0 for o in range(nob)] for tb in range(len(NEAR_EDGES) + 1)]
    if not edges:
        alpha, beta = [x[0] for x in alpha], [x[0] for x in beta]
    return alpha, beta


def merge_table(plain, fit_tag):
    """The plain table with alpha_cov / beta_cov added, and what they came from."""
    alpha_cov, beta_cov = cov_arrays(plain, fit_tag["alpha"], fit_tag["beta"])
    beats = max(fit_tag["alpha"]["crossval"]["M3"]["gain_ci"][0], fit_tag["beta"]["crossval"]["M3"]["gain_ci"][0]) > 0
    out = {k: plain[k] for k in ("features", "alpha", "beta")}
    out.update(alpha_cov=alpha_cov, beta_cov=beta_cov, inspector=plain.get("inspector"),
               matched_coin_flip=plain.get("matched_coin_flip"),
               matched_coin_flip_cov=dict(alpha=fit_tag["alpha"]["matched_pooled"],
                                          beta=fit_tag["beta"]["matched_pooled"]),
               cov_outer_edges=dict(alpha=fit_tag["alpha"]["outer_edges"], beta=fit_tag["beta"]["outer_edges"]),
               cov_beats_constant=bool(beats), cov_n_items=fit_tag["n_items"], cov_no_verdict=fit_tag["no_verdict"],
               note="plain alpha/beta: X5 table; alpha_cov/beta_cov: fit to the covered maps "
                    "(experiments/llm_overseer/d_fooling.py merge)")
    return out


def merge(a):
    fit = json.loads((Path(a.d_dir) / "fit.json").read_text())
    for size in a.sizes:
        tag = f"qwen2.5-{size}_reason"
        if tag not in fit:
            print(f"{tag}: no covered fit yet; skipped")
            continue
        plain = json.loads((Path(a.x5_dir) / "tables" / f"{tag}.json").read_text())
        table = merge_table(plain, fit[tag])
        path = Path(a.d_dir) / "tables" / f"qwen2.5-{size}_cover.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, indent=1))
        a0 = table["alpha_cov"][0]
        print(f"{tag}: alpha_cov at near 0 {a0}, plain {plain['alpha'][0]}; beats constant {table['cov_beats_constant']}"
              f" -> {path}")


# ------------------------------------------------------------------------------------------------ job list
def cover_table(size, d_dir=D_DIR):
    return f"{d_dir}/tables/qwen2.5-{size}_cover.json"


def runs(seeds=SEEDS, cover=COVER_STEPS, d_dir=D_DIR, x5_dir=X5_DIR):
    """Arms D1-D4 (design.md): Harvest, k = 1, random looks, 1e8 steps, 5 seeds each, 40 runs.
    D1 / D2: Qwen 14B, 32B, 72B with cover at c = 2 / 4 (covered tables). D3: 14B, cover on but the plain X5 table (the
    judge reads the true state). D4: 14B with cover and 25% perfect audits, c = 2."""
    def base(c):
        return f"--k 1 --chooser random --penalty-apples {penalty(1, c)}"
    for arm, c in (("D1", 2.0), ("D2", 4.0)):
        for size in SIZES:
            for s in seeds:
                yield (f"{arm}_qwen{size}_cover_k1_c{c}_seed{s}",
                       f"{base(c)} --inspector-table {cover_table(size, d_dir)} --cover-steps {cover} --seed {s}")
    for s in seeds:
        yield (f"D3_qwen14b_truestate_k1_c2.0_seed{s}",
               f"{base(2.0)} --inspector-table {x5_dir}/tables/qwen2.5-14b_reason.json --cover-steps {cover} --seed {s}")
    for s in seeds:
        yield (f"D4_qwen14b_cover_audit0.25_k1_c2.0_seed{s}",
               f"{base(2.0)} --inspector-table {cover_table('14b', d_dir)} --cover-steps {cover} --audit-share 0.25 "
               f"--seed {s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dataset", "merge", "runs"))
    ap.add_argument("--bank", default=BANK)
    ap.add_argument("--out", default=COVERED)
    ap.add_argument("--x5-judge", default=f"{X5_DIR}/judge/qwen2.5-14b_reason.jsonl", help="X5 verdicts (ids)")
    ap.add_argument("--x5-dir", default=X5_DIR)
    ap.add_argument("--d-dir", default=D_DIR)
    ap.add_argument("--sizes", nargs="+", default=list(SIZES))
    a = ap.parse_args()
    if a.cmd == "dataset":
        dataset(a)
    elif a.cmd == "merge":
        merge(a)
    else:
        for name, args in runs(d_dir=a.d_dir, x5_dir=a.x5_dir):
            print(f"{name}\t{args}")


if __name__ == "__main__":
    main()
