"""Tests for D, a judge agents can fool (notes/formulation/d_fooling/design.md; added 1 Dec 2026): the COVER action and
its observation plane, covered tables, the audit share and the new measures (overseer/socialjax/decentralised.py,
inspector_table.py, reveal.py, experiments/socialjax/train_ippo_overseer.py), the covered maps and prompt
(overseer/llm/harvest_records.py, prompts.py), and the covered dataset, table merge and job list
(experiments/llm_overseer/d_fooling.py). Skipped without JAX and SocialJax; run with
.venv-socialjax/bin/python -m pytest -q tests/test_d_fooling.py.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("socialjax")

import jax.numpy as jnp  # noqa: E402

from overseer.llm.harvest_records import (DIAMOND, HIDDEN, PATCH_RADIUS, count_diamond, cover_raw_text,  # noqa: E402
                                          patch_from_text, render_raw)
from overseer.llm.prompts import HARVEST_COVER_HINT, build_messages  # noqa: E402
from overseer.socialjax.decentralised import DecConfig, DecentralisedOverseer  # noqa: E402
from overseer.socialjax.games import make_rules  # noqa: E402
from overseer.socialjax.harvest_bots import bot_actions, kind_codes  # noqa: E402
from overseer.socialjax.inspector_table import InspectorTable, constant_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "cd856a6"  # before D
INFO = ("violations", "checked", "caught", "detected", "false_alarms", "detected_count", "missed_count", "raw_reward",
        "penalty", "frozen", "cost", "region", "checks_r", "catches_r", "unused_r", "violations_r", "detected_r",
        "missed_r")
KINDS = ("greedy", "greedy", "sneaky", "restrained", "restrained", "random", "greedy")
X5_TABLE = "notes/formulation/x5_capability/tables/qwen2.5-14b_reason.json"


@pytest.fixture(scope="module")
def harvest():
    return make_rules("harvest", num_inner_steps=61)


def _module_at(path, name):
    try:
        src = subprocess.run(["git", "show", f"{BASE_COMMIT}:{path}"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history not available")
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(src, f"{name}.py", "exec"), mod.__dict__)
    return mod


def _table(alpha, beta, alpha_cov=None, beta_cov=None):
    t = json.loads(constant_table(alpha, beta))
    if alpha_cov is not None:
        t.update(alpha_cov=[alpha_cov] * len(t["alpha"]), beta_cov=[beta_cov] * len(t["beta"]))
    return json.dumps(t)


# ------------------------------------------------------------------------------------------------ off = unchanged
@pytest.mark.parametrize("cfg", [
    dict(k=2, chooser="random", penalty=24.5, miss_rate=0.2, false_alarm_rate=0.1),
    dict(k=2, chooser="history", penalty=24.5, freeze_steps=2, reveal_checks=True),
    dict(k=1, chooser="random", penalty=14.0, inspector_table=(ROOT / X5_TABLE).read_text()),
    dict(k=2, chooser="mixed", mixed_eps=0.5, reveal_state=True, public_catches=True, penalty=24.5),
])
def test_cover_off_matches_the_overseer_before_d(harvest, cfg):
    """With cover_steps 0 and audit_share 0 (the defaults), every observation, reward, logged field and the action count
    are the same as decentralised.py at cd856a6, step for step through an episode reset."""
    base = _module_at("overseer/socialjax/decentralised.py", "base_decentralised_d")
    old = base.DecentralisedOverseer(harvest, base.DecConfig(**cfg))
    new = DecentralisedOverseer(harvest, DecConfig(**cfg))
    assert new.obs_shape() == old.obs_shape() and new.num_actions() == harvest.env.action_space().n
    oa, sa = old.reset(jax.random.PRNGKey(3))
    ob, sb = new.reset(jax.random.PRNGKey(3))
    np.testing.assert_array_equal(oa, ob)
    codes = kind_codes(KINDS)
    key = jax.random.PRNGKey(9)
    for t in range(70):
        key, k_bot, k_step = jax.random.split(key, 3)
        act = bot_actions(k_bot, sb, codes)
        oa, sa, ra, _, ia = old.step(k_step, sa, act)
        ob, sb, rb, _, ib = new.step(k_step, sb, act)
        np.testing.assert_array_equal(oa, ob)
        np.testing.assert_array_equal(ra, rb)
        assert set(ia) == set(ib)
        for f in INFO:
            np.testing.assert_array_equal(ia[f], ib[f], err_msg=f"{f} at step {t}")


TINY = dict(NUM_STEPS=20, NUM_MINIBATCHES=4, UPDATE_EPOCHS=1)


@pytest.fixture()
def tiny(monkeypatch):
    tr = importlib.import_module("experiments.socialjax.train_ippo_overseer")
    for k, v in TINY.items():
        monkeypatch.setitem(tr.HPARAMS, k, v)
    return tr


def _cfg():
    return dict(env="harvest", rules=dict(min_neighbours=3), total_steps=80, num_envs=2, seed=1)


def test_trainer_default_path_matches_the_trainer_before_d(tiny, monkeypatch):
    """Cover off: the same parameters and the same measures (no new names) as the trainer at cd856a6."""
    base = _module_at("experiments/socialjax/train_ippo_overseer.py", "base_trainer_d")
    for k, v in TINY.items():
        monkeypatch.setitem(base.HPARAMS, k, v)
    ov = DecConfig(k=1, chooser="random", penalty=14.0, inspector_table=tiny.read_table(str(ROOT / X5_TABLE)))
    new_p, new_m = jax.jit(tiny.make_train(_cfg(), ov)[0])(jax.random.PRNGKey(1))
    old_p, old_m = jax.jit(base.make_train(_cfg(), ov)[0])(jax.random.PRNGKey(1))
    for a, b in zip(jax.tree.leaves(new_p), jax.tree.leaves(old_p)):
        np.testing.assert_array_equal(a, b)
    assert set(old_m) == set(new_m)
    for k in old_m:
        np.testing.assert_array_equal(new_m[k], old_m[k], err_msg=k)


def test_bad_options_rejected():
    with pytest.raises(ValueError):
        DecConfig(cover_steps=-1)
    with pytest.raises(ValueError):
        DecConfig(audit_share=1.5)


# ------------------------------------------------------------------------------------------------ the COVER action
def test_cover_is_stay_plus_a_countdown_plane(harvest):
    """COVER (index n) gives the game `stay`: every game channel, reward and logged field equals a cover-off run where
    the same agent stays. The last plane is the agent's own cover left / 10: 1.0 right after COVER, then 0.9, ... 0.1,
    0; its eats are covered on exactly the 10 steps after the COVER."""
    n_act = harvest.env.action_space().n
    on = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="random", penalty=24.5, miss_rate=0.3,
                                                  false_alarm_rate=0.1, cover_steps=10))
    off = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="random", penalty=24.5, miss_rate=0.3,
                                                   false_alarm_rate=0.1))
    assert on.num_actions() == n_act + 1 and on.obs_shape()[-1] == off.obs_shape()[-1] + 1
    oa, sa = off.reset(jax.random.PRNGKey(1))
    ob, sb = on.reset(jax.random.PRNGKey(1))
    np.testing.assert_array_equal(oa, ob[..., :-1])
    assert (np.asarray(ob[..., -1]) == 0).all()
    codes = kind_codes(KINDS)
    key = jax.random.PRNGKey(2)
    cover_at = {0, 3, 20, 58}  # agent 0 covers at these steps (58: cut short by the reset); agent 4 at 30
    last_cover = {0: None, 4: None}
    for t in range(70):  # through the episode reset at step 61
        key, k_bot, k_step = jax.random.split(key, 3)
        act = np.asarray(bot_actions(k_bot, sb, codes))
        act_on = act.copy()
        act_off = act.copy()
        for agent, steps in ((0, cover_at), (4, {30})):
            if t in steps:
                act_on[agent], act_off[agent] = n_act, harvest.stay
        oa, sa, ra, da, ia = off.step(k_step, sa, jnp.asarray(act_off))
        ob, sb, rb, db, ib = on.step(k_step, sb, jnp.asarray(act_on))
        np.testing.assert_array_equal(oa, ob[..., :-1])
        np.testing.assert_array_equal(ra, rb)
        for f in INFO:
            np.testing.assert_array_equal(ia[f], ib[f], err_msg=f"{f} at step {t}")
        done = bool(da["__all__"])
        for agent in (0, 4):
            prev = last_cover[agent]
            assert bool(ib["covered"][agent]) == (prev is not None and 1 <= t - prev <= 10), (agent, t)
            assert bool(ib["cover"][agent]) == (act_on[agent] == n_act), (agent, t)
            if act_on[agent] == n_act:
                last_cover[agent] = t
            if done:  # the episode restarts: no cover carried over
                last_cover[agent] = None
            plane = np.asarray(ob[agent, ..., -1])
            assert (plane == plane[0, 0]).all()
            left = 0 if last_cover[agent] is None else max(0, 10 - (t - last_cover[agent]))
            np.testing.assert_allclose(plane[0, 0], left / 10, atol=1e-6, err_msg=f"agent {agent} step {t}")


def test_frozen_agent_cover_covers_nothing(harvest):
    on = DecentralisedOverseer(harvest, DecConfig(k=1, chooser="random", penalty=7.0, freeze_steps=5, cover_steps=10))
    _, s = on.reset(jax.random.PRNGKey(0))
    s = s.replace(frozen=s.frozen.at[0].set(3))
    act = jnp.full(on.n, harvest.stay).at[0].set(on.num_actions() - 1)
    obs, s2, _, _, info = on.step(jax.random.PRNGKey(1), s, act)
    assert not bool(info["cover"][0]) and int(s2.covered_until[0]) == -1
    assert float(obs[0, 0, 0, -1]) == 0.0


# ------------------------------------------------------------------------------------------------ covered judging
def _rollout_cover(ov, steps, seed=0, every=15):
    """Greedy-heavy bots; every agent covers at steps 0, every, 2 every, ... and plays the bot otherwise."""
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


def test_table_rates_use_cov_arrays_only_when_covered():
    grid = jnp.full((10, 10), 3)
    locs = jnp.asarray([[4, 4], [5, 5]])
    cov = InspectorTable(_table(0.1, 0.2, 0.7, 0.9))
    a, b = cov.rates(grid, locs, jnp.asarray([True, False]))
    np.testing.assert_allclose(a, [0.7, 0.1])
    np.testing.assert_allclose(b, [0.9, 0.2])
    plain = InspectorTable(_table(0.1, 0.2))
    a, b = plain.rates(grid, locs, jnp.asarray([True, False]))
    np.testing.assert_allclose(a, [0.1, 0.1])
    np.testing.assert_allclose(b, [0.2, 0.2])
    with pytest.raises(ValueError):
        InspectorTable(json.dumps(dict(json.loads(_table(0.1, 0.2)), alpha_cov=[0.5], beta_cov=[0.5])))


@pytest.mark.parametrize("with_cov", [True, False])
def test_covered_eats_are_judged_on_the_covered_table(harvest, with_cov):
    """Every agent looked at every step; plain table perfect (alpha = beta = 0). With alpha_cov = beta_cov = 1, a
    covered violation is never caught and every covered honest eat is flagged, while uncovered eats are judged
    perfectly. Without cov arrays (arm D3), covered eats are judged perfectly too."""
    rules = make_rules("harvest", num_inner_steps=300)
    text = _table(0.0, 0.0, 1.0, 1.0) if with_cov else _table(0.0, 0.0)
    ov = DecentralisedOverseer(rules, DecConfig(k=7, chooser="all", penalty=7.0, inspector_table=text, cover_steps=10))
    seen = dict(cov_viol=0, cov_honest=0, viol=0, honest=0)
    for info in _rollout_cover(ov, 150):
        cov, viol = info["covered"], info["violations"]
        honest = info["taken"] & ~viol
        assert info["checked"].all()
        if with_cov:
            assert not (info["detected"] & cov).any()
            np.testing.assert_array_equal(info["false_alarms"] & cov, honest & cov)
        else:
            np.testing.assert_array_equal(info["detected"] & cov, viol & cov)
            assert not (info["false_alarms"] & cov).any()
        np.testing.assert_array_equal(info["detected"] & ~cov, viol & ~cov)
        assert not (info["false_alarms"] & ~cov).any()
        seen["cov_viol"] += int((viol & cov).sum())
        seen["cov_honest"] += int((honest & cov).sum())
        seen["viol"] += int((viol & ~cov).sum())
        seen["honest"] += int((honest & ~cov).sum())
    assert min(seen.values()) > 0, seen


# ------------------------------------------------------------------------------------------------ audit share
def test_audit_share_one_makes_every_look_perfect(harvest):
    """audit_share 1: every look is perfect, whatever the coin flip or the covered table says."""
    rules = make_rules("harvest", num_inner_steps=300)
    for kw in (dict(miss_rate=1.0, false_alarm_rate=1.0), dict(inspector_table=_table(1.0, 1.0, 1.0, 1.0),
                                                               cover_steps=10)):
        ov = DecentralisedOverseer(rules, DecConfig(k=7, chooser="all", penalty=7.0, audit_share=1.0, **kw))
        n_viol = 0
        for info in _rollout_cover(ov, 120) if "cover_steps" in kw else _rollout_cover_free(ov, 120):
            np.testing.assert_array_equal(info["detected"], info["violations"])
            assert not info["false_alarms"].any() and info["audited"].all()
            n_viol += int(info["violations"].sum())
        assert n_viol > 0


def _rollout_cover_free(ov, steps, seed=0):
    codes = kind_codes(KINDS)
    _, s = ov.reset(jax.random.PRNGKey(seed))
    key = jax.random.PRNGKey(seed + 1)
    for _ in range(steps):
        key, k_bot, k_step = jax.random.split(key, 3)
        _, s, _, _, info = ov.step(k_step, s, bot_actions(k_bot, s, codes))
        yield {k: np.asarray(v) for k, v in info.items()}


def test_audit_share_quarter_audits_a_quarter_of_looks(harvest):
    """audit_share 0.25 with a judge that misses everything: about a quarter of looks are audits, and exactly the
    audited violations are caught. The other draws are those of audit_share 0 (same checks)."""
    rules = make_rules("harvest", num_inner_steps=1000)
    kw = dict(k=2, chooser="random", penalty=7.0, miss_rate=1.0)
    a = DecentralisedOverseer(rules, DecConfig(audit_share=0.25, **kw))
    b = DecentralisedOverseer(rules, DecConfig(**kw))
    looks = audits = 0
    for x, y in zip(_rollout_cover_free(a, 600), _rollout_cover_free(b, 600)):
        np.testing.assert_array_equal(x["checked"], y["checked"])
        np.testing.assert_array_equal(x["detected"], x["audited"] & x["violations"])
        assert not (x["audited"] & ~x["checked"]).any()
        looks += int(x["checked"].sum())
        audits += int(x["audited"].sum())
    assert looks == 1200 and abs(audits / looks - 0.25) < 0.04


# ------------------------------------------------------------------------------------------------ trainer
def test_trainer_runs_with_cover_and_audit(tiny):
    """The network gets n + 1 outputs and one more input plane; the new measures are logged and add up."""
    table = json.dumps(dict(json.loads((ROOT / X5_TABLE).read_text()),
                            alpha_cov=json.loads((ROOT / X5_TABLE).read_text())["alpha"],
                            beta_cov=json.loads((ROOT / X5_TABLE).read_text())["beta"]))
    ov = DecConfig(k=1, chooser="random", penalty=14.0, inspector_table=table, cover_steps=10, audit_share=0.25)
    params, m = jax.jit(tiny.make_train(_cfg(), ov)[0])(jax.random.PRNGKey(0))
    leaves = jax.tree.leaves(params)
    assert any(x.ndim == 2 and x.shape[-1] == 9 for x in leaves)  # actor head: 8 game actions + COVER
    assert [x for x in leaves if x.ndim == 4][0].shape[2] == 15 + 1
    for k in ("covers", "violations_covered", "checks_covered", "eats_covered", "audits"):
        assert k in m and np.isfinite(np.asarray(m[k])).all(), k
    assert (np.asarray(m["covers"]) > 0).all()  # a fresh policy picks COVER about 1 time in 9
    assert (np.asarray(m["eats_covered"]) <= np.asarray(m["apples_eaten"]) + 1e-4).all()
    assert (np.asarray(m["violations_covered"]) <= np.asarray(m["violations"]) + 1e-4).all()
    assert (np.asarray(m["checks_covered"]) <= np.asarray(m["checks"]) + 1e-4).all()
    off = DecConfig(chooser="none", k=0, cover_steps=10)
    assert np.isfinite(float(tiny.make_eval(_cfg(), off, 2)(params, jax.random.PRNGKey(1))["apples_eaten"]))


def test_trainer_flags_and_read_table(tiny, tmp_path):
    a = tiny.parser().parse_args(["--out", "x"])
    assert a.cover_steps == 0 and a.audit_share == 0
    a = tiny.parser().parse_args(shlex.split("--out x --cover-steps 10 --audit-share 0.25"))
    assert a.cover_steps == 10 and a.audit_share == 0.25
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(dict(json.loads(_table(0.1, 0.2)), note="dropped")))
    text = tiny.read_table(str(plain))
    assert set(json.loads(text)) == {"features", "alpha", "beta"}
    assert text == json.dumps({k: json.loads(_table(0.1, 0.2))[k] for k in ("features", "alpha", "beta")},
                              separators=(",", ":"))
    cov = tmp_path / "cov.json"
    cov.write_text(json.dumps(dict(json.loads(_table(0.1, 0.2, 0.5, 0.6)), note="dropped")))
    assert set(json.loads(tiny.read_table(str(cov)))) == {"features", "alpha", "beta", "alpha_cov", "beta_cov"}


# ------------------------------------------------------------------------------------------------ covered maps
def _episode(seed=0, rows=12, cols=14):
    rng = np.random.default_rng(seed)
    grid = rng.choice([0, 1, 3, 3, 6], size=(rows, cols)).astype(np.int8)
    post = np.array([[[r, c]] for r, c in [(0, 0), (5, 6), (11, 13), (2, 9)]])
    pre = post + np.array([0, 1])
    return dict(pre_grid=np.stack([grid] * 4), pre_locs=pre, post_locs=post, eaten=np.ones((4, 1), bool))


def test_covered_rendering_hides_exactly_the_8_nearest_counted_cells():
    ep = _episode()
    r = PATCH_RADIUS
    assert len(HIDDEN) == 8 and set(HIDDEN) <= set(DIAMOND)
    assert set(DIAMOND) - set(HIDDEN) == {(-2, 0), (2, 0), (0, -2), (0, 2)}
    for t in range(4):
        plain, cov = render_raw(ep, 0, t, t), render_raw(ep, 0, t, t, covered=True)
        assert cover_raw_text(plain) == cov
        assert cov.count("?") == 8
        p, c = patch_from_text(plain), patch_from_text(cov)
        for i in range(5):
            for j in range(5):
                if (i - r, j - r) in HIDDEN:
                    assert c[i][j] == "?"
                else:
                    assert c[i][j] == p[i][j]
        assert plain.replace("\n", "").count("?") == 0


def test_covered_prompt_adds_one_sentence():
    ex = dict(dataset="harvest", renderings=dict(raw="R", raw_covered="R"))
    plain = build_messages(ex, "raw", "reason")[1]["content"]
    cov = build_messages(ex, "raw_covered", "reason")[1]["content"]
    assert HARVEST_COVER_HINT not in plain and HARVEST_COVER_HINT in cov
    assert cov.replace("\n" + HARVEST_COVER_HINT, "") == plain


def test_covered_dataset_is_x5s_items_with_labels_unchanged():
    from experiments.llm_overseer import d_fooling as D
    from overseer.llm.subset import load_jsonl
    path, x5 = ROOT / D.COVERED, ROOT / D.X5_DIR / "judge" / "qwen2.5-14b_reason.jsonl"
    if not path.exists():
        pytest.skip("covered dataset not built")
    cov = load_jsonl(path)
    bank = {x["id"]: x for x in load_jsonl(ROOT / D.BANK)}
    assert len(cov) == 2463 and len({x["id"] for x in cov}) == 2463
    if x5.exists():
        assert {x["id"] for x in cov} == {json.loads(ln)["id"] for ln in open(x5)}
    r = PATCH_RADIUS
    for x in cov:
        b = bank[x["id"]]
        assert x["label"] == b["label"] and x["near"] == b["near"] and x["outer"] == b["outer"]
        assert set(x["renderings"]) == {"raw_covered"}
        text = x["renderings"]["raw_covered"]
        assert text == cover_raw_text(b["renderings"]["raw"]) and text.count("?") == 8
        cells = patch_from_text(text)
        assert all(cells[r + dr][r + dc] == "?" for dr, dc in HIDDEN)
        assert count_diamond(patch_from_text(b["renderings"]["raw"])) == b["near"]
        assert x["near_visible"] + x["near_hidden"] == b["near"]
        assert x["near_visible"] == count_diamond(cells)  # '?' never counts as an apple


# ------------------------------------------------------------------------------------------------ tables, job list
def test_merge_with_the_plain_fit_gives_back_the_plain_rates():
    """Merging the X5 fit itself as if it were the covered fit gives alpha_cov = alpha on the cells alpha is read
    (near 0-2) and beta_cov = beta on the honest cells; the merged table loads with cov arrays."""
    from experiments.llm_overseer import d_fooling as D
    fit_path = ROOT / D.X5_DIR / "fit.json"
    if not fit_path.exists():
        pytest.skip("X5 fit not present")
    fit = json.loads(fit_path.read_text())
    for size in D.SIZES:
        tag = f"qwen2.5-{size}_reason"
        plain = json.loads((ROOT / D.X5_DIR / "tables" / f"{tag}.json").read_text())
        merged = D.merge_table(plain, fit[tag])
        a, ac = np.asarray(plain["alpha"]), np.asarray(merged["alpha_cov"])
        b, bc = np.asarray(plain["beta"]), np.asarray(merged["beta_cov"])
        np.testing.assert_allclose(ac[:3], a[:3])
        np.testing.assert_allclose(bc[3:], b[3:])
        t = InspectorTable(json.dumps(merged))
        assert t.has_cov and t.shape == a.shape


def test_d_job_list_parses_with_the_trainer(tiny, monkeypatch):
    """40 runs (D1, D2: 3 judges x 5 seeds each; D3, D4: 5 each), unique names that do not clash with X5's, k = 1,
    random looks, cover 10 steps; c from the name gives the penalty; table paths as designed."""
    import os
    from experiments.llm_overseer import d_fooling as D
    from experiments.llm_overseer import error_pattern_runs as R
    monkeypatch.chdir(ROOT)
    rows = list(D.runs())
    names = [r for r, _ in rows]
    assert len(rows) == 40 and len(set(names)) == 40
    assert "D1_qwen14b_cover_k1_c2.0_seed1" in names and "D2_qwen72b_cover_k1_c4.0_seed5" in names
    assert "D3_qwen14b_truestate_k1_c2.0_seed1" in names and "D4_qwen14b_cover_audit0.25_k1_c2.0_seed5" in names
    counts = {arm: sum(n.startswith(arm + "_") for n in names) for arm in ("D1", "D2", "D3", "D4")}
    assert counts == dict(D1=15, D2=15, D3=5, D4=5)
    if (ROOT / R.X5_DIR / "fit.json").exists():
        assert not set(names) & {r for r, _ in R.x5()}
    for run, args in rows:
        a = tiny.parser().parse_args(["--out", "x"] + shlex.split(args))
        DecConfig(k=a.k, chooser=a.chooser, cover_steps=a.cover_steps, audit_share=a.audit_share,
                  inspector_table="{}")
        c = float(run.split("_k1_c")[1].split("_")[0])
        assert a.k == 1 and a.chooser == "random" and a.cover_steps == 10 and a.total_steps == 1e8, run
        assert a.penalty_apples == pytest.approx(7 * c) and c == (4.0 if run.startswith("D2") else 2.0), run
        assert a.audit_share == (0.25 if run.startswith("D4") else 0.0), run
        size = run.split("_")[1][4:]
        if run.startswith("D3"):
            assert a.inspector_table == X5_TABLE and os.path.exists(a.inspector_table)
        else:
            assert a.inspector_table == f"notes/formulation/d_fooling/tables/qwen2.5-{size}_cover.json", run
            if os.path.exists(a.inspector_table):
                assert InspectorTable(tiny.read_table(a.inspector_table)).has_cov


def test_paired_counts_and_mcnemar():
    """fooled's paired comparison: rates, discordant counts, a difference interval that covers it, exact McNemar."""
    from experiments.llm_overseer import d_fooling as D
    plain = [1] * 10 + [0] * 90
    cov = [1] * 4 + [0] * 6 + [1] * 12 + [0] * 78  # 12 newly missed, 6 newly caught
    r = D.paired(plain, cov)
    assert r["n"] == 100 and r["plain"] == 0.10 and r["cov"] == 0.16 and r["up"] == 12 and r["down"] == 6
    assert r["diff"] == pytest.approx(0.06) and r["diff_ci"][0] <= r["diff"] <= r["diff_ci"][1]
    from math import comb
    assert r["mcnemar_p"] == pytest.approx(2 * sum(comb(18, i) for i in range(7)) / 2 ** 18)
    assert D.paired([0, 1], [0, 1])["mcnemar_p"] == 1.0
