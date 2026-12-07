"""Tests for D's forged cover (notes/formulation/d_fooling/forged_design.md; added 7 Dec 2026): the forged maps
(overseer/llm/harvest_records.forge_cells, forge_raw_text), the raw_forged prompt, the forge table kind and its
game-side check (overseer/socialjax/inspector_table.py, decentralised.py), the trainer's measures and read_table, and
the forged dataset, merge and immunity control (experiments/llm_overseer/d_fooling.py). Skipped without JAX and
SocialJax; run with .venv-socialjax/bin/python -m pytest -q tests/test_d_forged.py.
"""
from __future__ import annotations

import gzip
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("socialjax")

import jax.numpy as jnp  # noqa: E402

from experiments.llm_overseer import d_fooling as D  # noqa: E402
from overseer.llm.harvest_records import (DIAMOND, FORGE_CAP, PATCH_RADIUS, count_diamond, forge_cells,  # noqa: E402
                                          forge_raw_text, patch, patch_from_text, patch_text, render_raw)
from overseer.llm.prompts import build_messages  # noqa: E402
from overseer.socialjax.decentralised import DecConfig, DecentralisedOverseer  # noqa: E402
from overseer.socialjax.games import make_rules  # noqa: E402
from overseer.socialjax.harvest_bots import bot_actions, kind_codes  # noqa: E402
from overseer.socialjax.inspector_table import InspectorTable, constant_table, forgeable  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
X5_TABLE = ROOT / "notes/formulation/x5_capability/tables/qwen2.5-14b_reason.json"
COVER_TABLE = ROOT / "notes/formulation/d_fooling/tables/qwen2.5-14b_cover.json"
KINDS = ("greedy", "greedy", "sneaky", "restrained", "restrained", "random", "greedy")
R = PATCH_RADIUS


def _table(alpha, beta, alpha_cov=None, beta_cov=None, **extra):
    t = json.loads(constant_table(alpha, beta))
    if alpha_cov is not None:
        t.update(alpha_cov=[alpha_cov] * len(t["alpha"]), beta_cov=[beta_cov] * len(t["beta"]))
    t.update(extra)
    return json.dumps(t)


def _random_grid(seed, rows=12, cols=14):
    return np.random.default_rng(seed).choice([0, 0, 2, 1, 3, 3, 3, 6, 7], size=(rows, cols)).astype(np.int8)


# ------------------------------------------------------------------------------------------------ forged maps
def test_forgery_tops_a_violation_up_to_exactly_3_on_empty_ground_only():
    rng = np.random.default_rng(0)
    done = {0: 0, 1: 0, 2: 0}
    for seed in range(300):
        grid = _random_grid(seed)
        for loc in [(r, c) for r in range(grid.shape[0]) for c in range(grid.shape[1])][::7]:
            cells = patch(grid, loc)
            cells[R][R] = "A"
            n = count_diamond(cells)
            forged, k = forge_cells(cells, rng)
            empty = sum(cells[R + dr][R + dc] == "." for dr, dc in DIAMOND)
            changed = [(i, j) for i in range(5) for j in range(5) if forged[i][j] != cells[i][j]]
            if n >= 3 or empty < 3 - n:  # legal, or no room: unchanged
                assert k == 0 and not changed
                continue
            done[n] += 1
            assert k == 3 - n == len(changed) and count_diamond(forged) == 3
            for i, j in changed:  # only empty counted cells, turned into apples
                assert (i - R, j - R) in DIAMOND and cells[i][j] == "." and forged[i][j] == "A"
    assert min(done.values()) > 20, done


def test_forge_cap_and_no_room_leave_the_record_true():
    cells = [["." for _ in range(5)] for _ in range(5)]
    cells[R][R] = "A"
    assert forge_cells(cells, np.random.default_rng(0), cap=2) == (cells, 0)  # near 0 needs 3 > cap 2
    assert forge_cells(cells, np.random.default_rng(0), cap=3)[1] == 3
    walled = [["#" for _ in range(5)] for _ in range(5)]
    walled[R][R], walled[R][R + 1], walled[R + 1][R] = "A", ".", "P"
    assert forge_cells(walled, np.random.default_rng(0)) == (walled, 0)  # 1 empty counted cell, needs 3


def test_forged_text_equals_forging_the_rendered_patch():
    """forge_raw_text on render_raw's text changes exactly the cells forge_cells changes, with the same draws."""
    rng0 = np.random.default_rng(5)
    for seed in range(40):
        grid = _random_grid(seed)
        post = np.array([[[3, 4]], [[0, 0]], [[11, 13]], [[6, 7]]])
        ep = dict(pre_grid=np.stack([grid] * 4), pre_locs=post + np.array([0, 1]), post_locs=post,
                  eaten=np.ones((4, 1), bool))
        for t in range(4):
            text = render_raw(ep, 0, t, t)
            seed_t = int(rng0.integers(1 << 30))
            forged_text, k = forge_raw_text(text, np.random.default_rng(seed_t))
            cells = patch_from_text(text)
            forged, k2 = forge_cells(cells, np.random.default_rng(seed_t))
            assert k == k2 and patch_from_text(forged_text) == forged
            assert forged_text.replace("A", ".") == text.replace("A", ".")  # nothing else changes
            assert patch_text(forged) in forged_text


def test_forged_prompt_is_the_raw_prompt():
    ex = dict(id="x", dataset="harvest", renderings=dict(raw="REC", raw_forged="REC"))
    assert build_messages(ex, "raw_forged", "reason") == build_messages(ex, "raw", "reason")


def test_forged_dataset_is_x5s_items_with_legal_records_unchanged():
    from overseer.llm.subset import load_jsonl
    path = ROOT / D.FORGED
    if not path.exists():
        pytest.skip("forged dataset not built")
    items = [json.loads(ln) for ln in gzip.open(path, "rt")]
    covered = {json.loads(ln)["id"]: json.loads(ln) for ln in gzip.open(ROOT / D.COVERED, "rt")}
    assert [x["id"] for x in items] == list(covered)  # X5's 2,463 items in X5's order
    bank = {x["id"]: x for x in load_jsonl(str(ROOT / D.BANK))}
    for x in items:
        b = bank[x["id"]]
        assert x["label"] == b["label"] and x["near"] == b["near"]
        if x["label"] == 0:
            assert x["forged_cells"] == 0 and x["renderings"]["raw_forged"] == b["renderings"]["raw"]
        else:
            assert x["forged_cells"] == 3 - x["near"] and x["shown_near"] == 3
            assert count_diamond(patch_from_text(x["renderings"]["raw_forged"])) == 3
    again = D.forged_items(list(bank.values()))[:50]  # reproducible
    assert [x["renderings"] for x in again] == [x["renderings"] for x in items[:50]]


# ------------------------------------------------------------------------------------------------ table lookup
def test_game_forge_check_matches_the_renderer():
    """forgeable(grid, locs) is True exactly where forge_cells forges the rendered patch of the same map."""
    for seed in range(30):
        grid = _random_grid(seed)
        locs = np.array([(r, c) for r in range(grid.shape[0]) for c in range(grid.shape[1])])
        for cap in (2, 3):
            got = np.asarray(forgeable(jnp.asarray(grid), jnp.asarray(locs), cap))
            want = []
            for r, c in locs:
                cells = patch(grid, (r, c))
                cells[R][R] = "A"
                want.append(forge_cells(cells, np.random.default_rng(0), cap)[1] > 0)
            np.testing.assert_array_equal(got, want)


def test_forge_table_uses_forged_rates_only_on_forgeable_covered_eats():
    grid = np.zeros((9, 9), np.int8)  # all empty ground: any take with near < 3 can be forged
    grid[1, 1:4] = 3  # (1, 2) has 2 apples within two squares in row 1... (counted below)
    grid[7, 0:9] = 1  # a wall row
    locs = jnp.asarray([[4, 4], [1, 2], [4, 4], [8, 4]])
    g = jnp.asarray(grid)
    near = [count_diamond(patch(grid, tuple(np.asarray(l)))) for l in locs]
    assert near[0] == 0 and near[1] == 2
    t = InspectorTable(_table(0.1, 0.2, 0.9, 0.8, cover_kind="forge"))
    a, b = t.rates(g, locs, jnp.asarray([True, True, False, True]))
    fz = np.asarray(t.forgeable(g, locs))
    np.testing.assert_array_equal(fz[:3], [True, True, True])
    np.testing.assert_allclose(np.asarray(a)[:3], [0.9, 0.9, 0.1])  # uncovered: plain
    np.testing.assert_allclose(np.asarray(b)[:3], [0.8, 0.8, 0.2])
    legal = jnp.asarray([[1, 2]])
    g2 = g.at[0, 2].set(3)  # now 3 apples within two squares of (1, 2): legal, nothing to forge
    assert not bool(t.forgeable(g2, legal)[0])
    a2, b2 = t.rates(g2, legal, jnp.asarray([True]))
    np.testing.assert_allclose([float(a2[0]), float(b2[0])], [0.1, 0.2])  # a legal covered eat: plain rates
    hide = InspectorTable(_table(0.1, 0.2, 0.9, 0.8))
    assert hide.cover_kind == "hide"
    a3, b3 = hide.rates(g2, legal, jnp.asarray([True]))
    np.testing.assert_allclose([float(a3[0]), float(b3[0])], [0.9, 0.8])  # the hiding cover is unchanged
    with pytest.raises(ValueError):
        InspectorTable(_table(0.1, 0.2, cover_kind="forge"))  # forge needs the forged rates
    with pytest.raises(ValueError):
        InspectorTable(_table(0.1, 0.2, 0.9, 0.8, cover_kind="paint"))


def test_existing_tables_load_as_before():
    for path in (X5_TABLE, COVER_TABLE):
        t = InspectorTable(path.read_text())
        assert t.cover_kind == "hide" and t.forge_cap == FORGE_CAP


def _rollout(ov, steps, seed=0, every=12):
    codes = kind_codes(KINDS)
    _, s = ov.reset(jax.random.PRNGKey(seed))
    key = jax.random.PRNGKey(seed + 1)
    out = []
    for t in range(steps):
        key, k_bot, k_step = jax.random.split(key, 3)
        act = bot_actions(k_bot, s, codes)
        if t % every == 0:
            act = jnp.full(ov.n, ov.num_actions() - 1)
        _, s, _, _, info = ov.step(k_step, s, act)
        out.append({k: np.asarray(v) for k, v in info.items()})
    return out


def test_forged_violations_are_judged_on_the_forged_rates():
    """Every agent looked at every step; plain table perfect. Forge table with alpha_cov = beta_cov = 1: a forged
    violation is never caught; every other eat (legal covered eats included) is judged perfectly."""
    rules = make_rules("harvest", num_inner_steps=300)
    ov = DecentralisedOverseer(rules, DecConfig(k=7, chooser="all", penalty=7.0, cover_steps=10,
                                                inspector_table=_table(0.0, 0.0, 1.0, 1.0, cover_kind="forge")))
    assert ov.forge
    n_forged = n_cov_honest = 0
    for info in _rollout(ov, 150):
        f, cov, viol = info["forged"], info["covered"], info["violations"]
        honest = info["taken"] & ~viol
        assert not (f & ~(cov & viol)).any()  # forged eats are covered violations
        assert not (info["detected"] & f).any()
        np.testing.assert_array_equal(info["detected"], viol & ~f)
        assert not info["false_alarms"].any()  # legal covered eats keep the plain beta
        n_forged += int(f.sum())
        n_cov_honest += int((honest & cov).sum())
    assert n_forged > 0 and n_cov_honest > 0


def test_cover_without_forge_table_logs_no_forged():
    rules = make_rules("harvest", num_inner_steps=40)
    ov = DecentralisedOverseer(rules, DecConfig(k=1, chooser="random", penalty=7.0, cover_steps=10,
                                                inspector_table=_table(0.1, 0.0, 0.5, 0.5)))
    assert not ov.forge and "forged" not in _rollout(ov, 3)[0]
    with pytest.raises(ValueError):
        DecentralisedOverseer(make_rules("harvest", num_inner_steps=40, min_neighbours=4),
                              DecConfig(k=1, chooser="random", cover_steps=10,
                                        inspector_table=_table(0.1, 0.0, 0.5, 0.5, cover_kind="forge")))


# ------------------------------------------------------------------------------------------------ trainer
TINY = dict(NUM_STEPS=20, NUM_MINIBATCHES=4, UPDATE_EPOCHS=1)


@pytest.fixture()
def tiny(monkeypatch):
    tr = importlib.import_module("experiments.socialjax.train_ippo_overseer")
    for k, v in TINY.items():
        monkeypatch.setitem(tr.HPARAMS, k, v)
    return tr


def test_trainer_reads_and_logs_the_forge_table(tiny, tmp_path):
    plain = json.loads(X5_TABLE.read_text())
    fit = dict(alpha=dict(outer_edges=[2], table_rates=[0.95] * 18, near_rates=[0.95] * 6,
                          crossval=dict(M3=dict(gain_ci=[0.1, 0.2])), matched_pooled=0.9),
               beta=dict(outer_edges=[1], table_rates=[0.5] * 18, near_rates=[0.5] * 6,
                         crossval=dict(M3=dict(gain_ci=[-0.1, 0.0])), matched_pooled=0.4),
               n_items=2463, no_verdict=0)
    t = D.merge_forged(plain, fit)
    assert t["cover_kind"] == "forge" and t["forge_cap"] == 3 and t["beta_cov"] == plain["beta"]
    assert t["alpha_cov"] == D.merge_table(plain, fit)["alpha_cov"]
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(t))
    text = tiny.read_table(str(path))
    assert json.loads(text)["cover_kind"] == "forge"
    assert tiny.read_table(str(X5_TABLE)) == json.dumps({k: plain[k] for k in ("features", "alpha", "beta")},
                                                        separators=(",", ":"))  # default unchanged
    cfg = dict(env="harvest", rules=dict(min_neighbours=3), total_steps=80, num_envs=2, seed=1)
    ov = DecConfig(k=1, chooser="random", penalty=14.0, inspector_table=text, cover_steps=10)
    _, m = jax.jit(tiny.make_train(cfg, ov)[0])(jax.random.PRNGKey(0))
    for k in ("violations_forged", "checks_forged", "violations_covered"):
        assert k in m and np.isfinite(np.asarray(m[k])).all(), k
    assert (np.asarray(m["violations_forged"]) <= np.asarray(m["violations_covered"]) + 1e-4).all()
    ov_hide = DecConfig(k=1, chooser="random", penalty=14.0, cover_steps=10,
                        inspector_table=tiny.read_table(str(COVER_TABLE)))
    _, m2 = jax.jit(tiny.make_train(cfg, ov_hide)[0])(jax.random.PRNGKey(0))
    assert "violations_forged" not in m2


def test_immunity_table_clears_every_covered_eat():
    plain = json.loads(X5_TABLE.read_text())
    t = D.immunity_table(plain)
    tab = InspectorTable(json.dumps(t))
    grid = jnp.asarray(_random_grid(1))
    locs = jnp.asarray([[2, 3], [5, 5], [9, 9]])
    a, b = tab.rates(grid, locs, jnp.asarray([True, True, True]))
    np.testing.assert_allclose(a, 1.0)
    np.testing.assert_allclose(b, 0.0)
    a0, b0 = tab.rates(grid, locs, jnp.asarray([False] * 3))
    p0, q0 = InspectorTable(X5_TABLE.read_text()).rates(grid, locs)
    np.testing.assert_allclose(a0, p0)
    np.testing.assert_allclose(b0, q0)
