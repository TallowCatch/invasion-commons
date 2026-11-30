"""Tests for X11 (reveal_state: the full-knowledge adversary) and X12 (the softmax look policy and its cross-entropy
search) in overseer/socialjax/decentralised.py, reveal.py, experiments/socialjax/train_ippo_overseer.py,
formulation_runs.py and cem_overseer.py (notes/formulation/x11_x12/predictions.md; added 30 Nov 2026).
Skipped without JAX and SocialJax; run with .venv-socialjax/bin/python -m pytest -q tests/test_x11_x12.py.
"""
from __future__ import annotations

import importlib
import importlib.util
import itertools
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

from overseer.socialjax.decentralised import DecConfig, DecentralisedOverseer  # noqa: E402
from overseer.socialjax.games import make_rules  # noqa: E402
from overseer.socialjax.harvest_bots import bot_actions, kind_codes  # noqa: E402
from overseer.socialjax.reveal import plackett_luce_inclusion  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "ae9d01a"  # decentralised.py before reveal_state and the softmax chooser
INFO = ("violations", "checked", "caught", "detected", "false_alarms", "detected_count", "missed_count", "raw_reward",
        "penalty", "frozen", "cost", "region", "checks_r", "catches_r", "unused_r", "violations_r", "detected_r",
        "missed_r")
KINDS = ("greedy", "greedy", "sneaky", "restrained", "restrained", "random", "greedy")


@pytest.fixture(scope="module")
def harvest():
    return make_rules("harvest", num_inner_steps=61)


def _base_module():
    try:
        src = subprocess.run(["git", "show", f"{BASE_COMMIT}:overseer/socialjax/decentralised.py"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history not available")
    spec = importlib.util.spec_from_loader("base_decentralised_x11", loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["base_decentralised_x11"] = mod
    exec(compile(src, "base_decentralised_x11.py", "exec"), mod.__dict__)
    return mod


def _rollout(ov, steps, seed, kinds=KINDS):
    """Python loop of bot play: per step (state before, obs after, info)."""
    codes = kind_codes(kinds)
    obs, s = ov.reset(jax.random.PRNGKey(seed))
    key = jax.random.PRNGKey(seed + 100)
    out = []
    for _ in range(steps):
        key, k_bot, k_step = jax.random.split(key, 3)
        before = s
        obs, s, r, dones, info = ov.step(k_step, s, bot_actions(k_bot, s, codes))
        out.append((before, k_step, obs, s, info, bool(dones["__all__"])))
    return out


# ------------------------------------------------------------------------------------------------ defaults unchanged
@pytest.mark.parametrize("cfg", [
    dict(k=2, chooser="random", penalty=24.5),
    dict(k=2, chooser="history", penalty=24.5, freeze_steps=2),
    dict(k=2, chooser="mixed", mixed_eps=0.5, reveal_checks=True, penalty=24.5),
    dict(k=3, chooser="history", regions=2, window=3, share=True, public_catches=True),
    dict(k=2, chooser="round_robin", regions=4, region_alloc="proportional_random"),
])
def test_defaults_match_the_overseer_before_x11_x12(harvest, cfg):
    """With reveal_state off (and any chooser but softmax), every observation, reward, logged field and check_prob is
    the same as decentralised.py at ae9d01a, step for step through an episode reset."""
    base = _base_module()
    old = base.DecentralisedOverseer(harvest, base.DecConfig(**cfg))
    new = DecentralisedOverseer(harvest, DecConfig(**cfg))
    assert new.obs_shape() == old.obs_shape()
    oa, sa = old.reset(jax.random.PRNGKey(3))
    ob, sb = new.reset(jax.random.PRNGKey(3))
    np.testing.assert_array_equal(oa, ob)
    codes = kind_codes(KINDS)
    key = jax.random.PRNGKey(9)
    for t in range(70):
        key, k_bot, k_step = jax.random.split(key, 3)
        np.testing.assert_array_equal(old.check_prob(sa), new.check_prob(sb))
        act = bot_actions(k_bot, sb, codes)
        oa, sa, ra, _, ia = old.step(k_step, sa, act)
        ob, sb, rb, _, ib = new.step(k_step, sb, act)
        np.testing.assert_array_equal(oa, ob)
        np.testing.assert_array_equal(ra, rb)
        for f in INFO:
            np.testing.assert_array_equal(ia[f], ib[f], err_msg=f"{f} at step {t}")


def test_bad_options_rejected():
    with pytest.raises(ValueError):
        DecConfig(reveal_state=True, regions=2)
    with pytest.raises(ValueError):
        DecConfig(chooser="softmax", regions=4)
    with pytest.raises(ValueError):
        DecConfig(chooser="softmax", softmax_tau=0.0)


# ------------------------------------------------------------------------------------------------ X11 reveal_state
@pytest.mark.parametrize("cfg", [dict(chooser="history"), dict(chooser="mixed", mixed_eps=0.5, reveal_checks=True),
                                 dict(chooser="random", reveal_checks=True)])
def test_reveal_state_adds_two_planes_and_changes_nothing_else_for_random(harvest, cfg):
    """reveal_state appends 2 constant planes after every other channel. For the random chooser, which never uses the
    history tie-break, every other channel, check and reward is unchanged step for step. (History and mixed draw their
    tie-break a step ahead with reveal_state, from another key, so their looks differ in ties, in law the same.)"""
    a = DecentralisedOverseer(harvest, DecConfig(k=2, penalty=24.5, **cfg))
    b = DecentralisedOverseer(harvest, DecConfig(k=2, penalty=24.5, reveal_state=True, **cfg))
    assert b.obs_shape()[-1] == a.obs_shape()[-1] + 2
    oa, _ = a.reset(jax.random.PRNGKey(1))
    ob, _ = b.reset(jax.random.PRNGKey(1))
    np.testing.assert_array_equal(oa, ob[..., :-2])
    ra, rb = _rollout(a, 70, 1), _rollout(b, 70, 1)
    for t, (x, y) in enumerate(zip(ra, rb)):
        planes = np.asarray(y[2][..., -2:])
        assert (planes == planes[:, :1, :1, :]).all()  # constant planes
        if cfg["chooser"] == "random":
            np.testing.assert_array_equal(x[2], y[2][..., :-2])
            for f in INFO:
                np.testing.assert_array_equal(x[4][f], y[4][f], err_msg=f"{f} at step {t}")


def test_revealed_target_set_is_exactly_whom_history_looks_at(harvest):
    """History chooser with reveal_state: the target plane shown after step t is exactly the set checked at step t+1
    (k = 2 agents), the suspicion plane is suspicion x (1 - decay) in [0, 1], and check_prob is 0 or 1."""
    ov = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="history", penalty=24.5, reveal_state=True))
    obs, s = ov.reset(jax.random.PRNGKey(5))
    shown = np.asarray(obs[:, 0, 0, -2])
    codes = kind_codes(KINDS)
    key = jax.random.PRNGKey(6)
    caught = 0
    for t in range(80):
        key, k_bot, k_step = jax.random.split(key, 3)
        p = np.asarray(ov.check_prob(s))
        np.testing.assert_array_equal(p, shown)
        obs, s, _, dones, info = ov.step(k_step, s, bot_actions(k_bot, s, codes))
        np.testing.assert_array_equal(np.asarray(info["checked"]).astype(np.float32), shown, err_msg=f"t {t}")
        assert shown.sum() == 2
        shown = np.asarray(obs[:, 0, 0, -2])
        susp = np.asarray(obs[:, 0, 0, -1])
        np.testing.assert_allclose(susp, 0.05 * np.asarray(s.suspicion[0]), rtol=1e-6)
        assert (susp >= 0).all() and (susp <= 1).all()
        caught += int(np.asarray(info["caught"]).sum())
    assert caught > 0


def test_mixed_coin_is_not_revealed(harvest):
    """Mixed chooser with reveal_state: the target plane is the history set whatever the coin (the same for eps 0.1
    and 0.9 from the same state, so it carries nothing about the coin). The checks equal the plane on steps whose
    coin chose history; on random-coin steps they often differ."""
    ovs = {e: DecentralisedOverseer(harvest, DecConfig(k=2, chooser="mixed", mixed_eps=e, penalty=24.5,
                                                       reveal_state=True)) for e in (0.1, 0.5, 0.9)}
    hist = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="history", penalty=24.5, reveal_state=True))
    ov = ovs[0.5]
    rows = _rollout(ov, 120, 2)
    differ = 0
    for t in range(len(rows) - 1):
        _, _, obs, s, _, _ = rows[t]
        shown = np.asarray(obs[:, 0, 0, -2])
        for e, other in ovs.items():
            np.testing.assert_array_equal(np.asarray(other.target_state(s)), shown)
        np.testing.assert_array_equal(np.asarray(hist.target_state(s)), shown)
        _, k_step, _, _, info, _ = rows[t + 1]
        k_choose = jax.random.split(k_step, 4)[1]
        coin = bool(jax.random.uniform(jax.random.fold_in(k_choose, 1), (1,))[0] < 0.5)
        checked = np.asarray(info["checked"]).astype(np.float32)
        if not coin:
            np.testing.assert_array_equal(checked, shown, err_msg=f"t {t}")
        else:
            differ += int((checked != shown).any())
    assert differ > 10


def test_reveal_state_check_prob_matches_frequency_for_mixed(harvest):
    ov = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="mixed", mixed_eps=0.5, penalty=24.5,
                                                  reveal_state=True))
    s = _rollout(ov, 40, 3)[-1][3]
    region = ov.regions_of(s.env_state)
    draw = jax.jit(jax.vmap(lambda k: ov._choose(k, s, region, jnp.zeros(ov.n))[0]))
    freq = np.asarray(draw(jax.random.split(jax.random.PRNGKey(5), 4000))).mean(0)
    np.testing.assert_allclose(freq, ov.check_prob(s), atol=0.035)


# ------------------------------------------------------------------------------------------------ X12 softmax chooser
def test_plackett_luce_inclusion_is_exact():
    rng = np.random.default_rng(0)
    for n, k in ((7, 1), (7, 2), (7, 3), (5, 4)):
        logits = rng.normal(size=n) * 2
        p = np.exp(logits) / np.exp(logits).sum()
        want = np.zeros(n)
        for seq in itertools.permutations(range(n), k):
            pr, rest = 1.0, 1.0
            for j in seq:
                pr *= p[j] / rest
                rest -= p[j]
            want[list(seq)] += pr
        np.testing.assert_allclose(plackett_luce_inclusion(jnp.asarray(logits), k), want, atol=1e-6)
    np.testing.assert_allclose(plackett_luce_inclusion(jnp.array([1e4, 0, 0, 0, 5e3, 0, 0.]), 2),
                               [1, 0, 0, 0, 1, 0, 0], atol=1e-6)


def _draws(ov, s, n_draws=6000, seed=1):
    region = ov.regions_of(s.env_state)
    draw = jax.jit(jax.vmap(lambda k: ov._choose(k, s, region, jnp.zeros(ov.n))[0]))
    return np.asarray(draw(jax.random.split(jax.random.PRNGKey(seed), n_draws)))


def test_softmax_with_zero_weights_is_random(harvest):
    """a = b = 0: every agent is looked at with chance k / N, exactly in check_prob, and in the draws, in a state
    where suspicion and recency differ between agents."""
    hist = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="history", penalty=24.5))
    s = _rollout(hist, 40, 4)[-1][3]
    assert np.asarray(s.suspicion).max() > 0
    ov = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="softmax", softmax_tau=0.7))
    np.testing.assert_allclose(ov.check_prob(s), 2 / 7, atol=1e-6)
    d = _draws(ov, s)
    assert (d.sum(1) == 2).all()
    np.testing.assert_allclose(d.mean(0), 2 / 7, atol=0.02)


def test_softmax_check_prob_matches_frequency(harvest):
    hist = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="history", penalty=24.5))
    s = _rollout(hist, 40, 4)[-1][3]
    ov = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="softmax", softmax_a=3.0, softmax_b=2.0,
                                                  softmax_tau=0.5))
    p = np.asarray(ov.check_prob(s))
    assert p.max() - p.min() > 0.1
    np.testing.assert_allclose(_draws(ov, s).mean(0), p, atol=0.02)


def test_softmax_large_a_tiny_tau_reproduces_history(harvest):
    """a = 1000, b = 1 (the history score's 1e-3 weight on steps since looked at, in scaled units), tau = 1e-3:
    in every state of a history run where no agent has gone unlooked for more than 20 steps and the k-th and
    (k+1)-th history scores are not tied, the softmax chooser picks exactly the history chooser's agents."""
    hist = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="history", penalty=24.5))
    soft = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="softmax", penalty=24.5, softmax_a=1000.0,
                                                    softmax_b=1.0, softmax_tau=1e-3))
    compared = 0
    for before, k_step, _, _, info, _ in _rollout(hist, 120, 7):
        score = np.sort(np.asarray(hist.history_score(before)))[::-1]
        if np.asarray(before.belief_since).max() > 20 or score[1] - score[2] < 1e-5:
            continue
        region = soft.regions_of(before.env_state)
        k_choose = jax.random.split(k_step, 4)[1]
        mine = np.asarray(soft._choose(k_choose, before, region, jnp.zeros(7))[0])
        np.testing.assert_array_equal(mine, np.asarray(info["checked"]))
        np.testing.assert_allclose(soft.check_prob(before), np.asarray(info["checked"]), atol=1e-5)
        compared += 1
    assert compared >= 60


def test_softmax_large_b_tiny_tau_cycles_like_round_robin(harvest):
    """a = 0, b = 1, tau = 1e-3: the longest-unlooked agents first. With N = 7 and k = 2 every agent is looked at
    once every 3 or 4 steps after the first cycle, as under round robin, and never twice in a row."""
    gaps = {}
    for name, cfg in (("softmax", dict(chooser="softmax", softmax_b=1.0, softmax_tau=1e-3)),
                      ("round_robin", dict(chooser="round_robin"))):
        ov = DecentralisedOverseer(harvest, DecConfig(k=2, penalty=24.5, **cfg))
        rows = _rollout(ov, 58, 8)  # within one 61-step episode
        checked = np.stack([np.asarray(r[4]["checked"]) for r in rows])
        assert (checked.sum(1) == 2).all()
        g = set()
        for i in range(7):
            times = np.nonzero(checked[:, i])[0]
            g |= set(np.diff(times[times >= 4]).tolist())
        gaps[name] = g
    assert gaps["softmax"] <= {3, 4} and gaps["round_robin"] <= {3, 4}


def test_softmax_full_knowledge_plane_is_the_look_chance(harvest):
    ov = DecentralisedOverseer(harvest, DecConfig(k=2, chooser="softmax", penalty=24.5, softmax_a=2.0,
                                                  softmax_b=1.0, softmax_tau=0.3, reveal_state=True,
                                                  reveal_checks=True))
    assert ov.obs_shape()[-1] == 15 + 3 + 2
    for before, _, obs, s, _, done in _rollout(ov, 30, 9):
        np.testing.assert_allclose(obs[:, 0, 0, -2], ov.check_prob(s), atol=1e-6)
        np.testing.assert_allclose(np.asarray(obs[:, 0, 0, -2]).sum(), 2.0, atol=1e-5)


# ------------------------------------------------------------------------------------------------ trainer, job lists
TINY = dict(NUM_STEPS=20, NUM_MINIBATCHES=4, UPDATE_EPOCHS=1)


@pytest.fixture()
def tiny(monkeypatch):
    tr = importlib.import_module("experiments.socialjax.train_ippo_overseer")
    for k, v in TINY.items():
        monkeypatch.setitem(tr.HPARAMS, k, v)
    return tr


@pytest.mark.parametrize("extra,channels", [(dict(chooser="mixed", reveal_state=True, reveal_checks=True), 20),
                                            (dict(chooser="softmax", softmax_a=1.0, softmax_b=-1.0,
                                                  softmax_tau=0.5), 15)])
def test_trainer_runs_with_the_new_options(tiny, extra, channels):
    cfg = dict(env="harvest", rules=dict(min_neighbours=3), total_steps=80, num_envs=2, seed=1)
    ov = DecConfig(k=2, penalty=24.5, **extra)
    params, m = jax.jit(tiny.make_train(cfg, ov)[0])(jax.random.PRNGKey(0))
    assert [x for x in jax.tree.leaves(params) if x.ndim == 4][0].shape[2] == channels
    assert all(np.isfinite(np.asarray(v)).all() for v in m.values())
    off = DecConfig(chooser="none", k=0, reveal_checks=ov.reveal_checks, reveal_state=ov.reveal_state)
    assert np.isfinite(float(tiny.make_eval(cfg, off, 2)(params, jax.random.PRNGKey(1))["apples_eaten"]))


def test_trainer_flags(tiny):
    a = tiny.parser().parse_args(["--out", "x"])
    assert not a.reveal_state and a.softmax_a == 0 and a.softmax_b == 0 and a.softmax_tau == 1
    a = tiny.parser().parse_args(shlex.split("--out x --chooser softmax --softmax-a 2 --softmax-b -1 "
                                             "--softmax-tau 0.1 --reveal-state"))
    assert a.reveal_state and (a.softmax_a, a.softmax_b, a.softmax_tau) == (2, -1, 0.1)


def test_x11_job_list(tiny):
    from experiments.socialjax import formulation_runs as f
    rows = list(f.LISTS["x11"]())
    assert len(rows) == 24
    names = [r for r, _ in rows]
    assert len(set(names)) == 24 and "FK_central_mixed0.5_k2_c1.0_seed1" in names
    old = {r for lst in f.LISTS if lst != "x11" for r, _ in f.LISTS[lst]()}
    assert not set(names) & old
    arms = set()
    for run, args in rows:
        a = tiny.parser().parse_args(["--out", "x"] + shlex.split(args))
        DecConfig(k=a.k, chooser=a.chooser, mixed_eps=a.mixed_eps, reveal_state=a.reveal_state)
        c = float(run.split("_k2_c")[1].split("_")[0])
        assert a.k == 2 and a.k / 7 * a.penalty_apples == pytest.approx(c) and a.total_steps == 1e8, run
        assert a.reveal_state and a.reveal_checks and a.regions == 1 and not a.separate_nets, run
        arm = run.split("_")[2]
        if arm.startswith("mixed"):
            assert a.chooser == "mixed" and a.mixed_eps == float(arm[5:])
        else:
            assert a.chooser == arm
        arms.add((arm, c))
    assert arms == {("mixed0.5", 1.0), ("mixed0.7", 1.0), ("mixed0.9", 1.0), ("random", 1.0), ("history", 1.0),
                    ("mixed0.3", 2.0), ("mixed0.5", 2.0), ("mixed0.7", 2.0)}


# ------------------------------------------------------------------------------------------------ X12 search driver
class FakeCluster:
    """Stands in for Slurm: a submitted array 'runs' at once, writing metrics.npz whose apples depend on (a, b, tau);
    one chosen run fails the first time, to test the retry."""

    def __init__(self, out_root, fail_once=()):
        self.out_root, self.fail_once, self.jobs, self.next_id = Path(out_root), set(fail_once), {}, 100

    def submit(self, tsv, indices, name):
        lines = Path(tsv).read_text().splitlines()
        for i in indices:
            run, args = lines[i - 1].split("\t")
            if run in self.fail_once:
                self.fail_once.discard(run)
                continue
            a = _flags(args)
            x = np.array([float(a["--softmax-a"]), float(a["--softmax-b"]), np.log(float(a["--softmax-tau"]))])
            apples = 500 - ((x - np.array([2.0, -1.0, 0.5])) ** 2).sum() * 10
            out = self.out_root / run
            out.mkdir(parents=True, exist_ok=True)
            u = 195 if "5e7" in args else 390
            np.savez(out / "metrics.npz", apples_eaten=np.full(u, apples, np.float32),
                     orchard_alive=np.ones(u, np.float32), violations=np.zeros(u, np.float32),
                     catches=np.zeros(u, np.float32))
        self.next_id += 1
        self.jobs[str(self.next_id)] = list(indices)
        return str(self.next_id)

    def running(self, job_id):
        return False


def _flags(args):
    toks = shlex.split(args)
    return {t: toks[i + 1] for i, t in enumerate(toks) if t.startswith("--") and i + 1 < len(toks)
            and not toks[i + 1].startswith("--")}


def test_cem_driver_runs_resumes_and_writes_the_validation_list(tmp_path, tiny):
    cem = importlib.import_module("experiments.socialjax.cem_overseer")
    fc = FakeCluster(tmp_path / "out", fail_once={"CEM_hidden_g2_c3"})
    state_path = tmp_path / "cem.json"
    d = cem.Driver(state_path, tmp_path / "work", tmp_path / "out", fc, poll_seconds=0)
    d.run(stop_after_generation=2)  # as if the job ended after two generations
    st = json.loads(state_path.read_text())
    assert [g["generation"] for g in st["modes"]["hidden"]["generations"]] == [1, 2]
    g2 = st["modes"]["hidden"]["generations"][1]
    assert all(np.isfinite(c["objective"]) for c in g2["candidates"])  # the failed run was retried
    d2 = cem.Driver(state_path, tmp_path / "work", tmp_path / "out", fc, poll_seconds=0)
    d2.run()
    st = json.loads(state_path.read_text())
    for mode in cem.MODES:
        gens = st["modes"][mode]["generations"]
        assert len(gens) == cem.GENERATIONS and all(len(g["candidates"]) == cem.POPULATION for g in gens)
        for g in gens:
            assert len(g["elites"]) == cem.ELITES
            objs = sorted((c["objective"] for c in g["candidates"]), reverse=True)
            assert sorted((g["candidates"][i]["objective"] for i in g["elites"]), reverse=True) == objs[:3]
        best = st["modes"][mode]["best"]
        assert abs(best["a"] - 2.0) < 1.5 and abs(best["b"] + 1.0) < 1.5  # the toy optimum (2, -1, log tau 0.5)
    rows = [line.split("\t") for line in Path(st["validation"]["tsv"]).read_text().splitlines()]
    assert len(rows) == 27 and len({r for r, _ in rows}) == 27
    for run, args in rows:
        a = tiny.parser().parse_args(["--out", "x"] + shlex.split(args))
        assert a.chooser == "softmax" and a.total_steps == 1e8 and a.k == 2 and a.penalty_apples == 3.5
        trained, evaluated = run.split("_")[1], run.split("_")[3]
        assert a.reveal_checks == (evaluated in ("visible", "full")) and a.reveal_state == (evaluated == "full")
        assert a.softmax_a == pytest.approx(st["modes"][trained]["best"]["a"], rel=1e-5)
    for name, args in cem.candidate_rows(st["modes"]["full"]["generations"][0], "full"):
        a = tiny.parser().parse_args(["--out", "x"] + shlex.split(args))
        assert a.total_steps == 5e7 and a.reveal_state and a.reveal_checks and a.seed == 1
