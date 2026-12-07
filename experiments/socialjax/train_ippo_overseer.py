"""IPPO on SocialJax games with the budgeted overseer, central or decentralised (phase 2; games added 22 Nov 2026).

The training loop is SocialJax's IPPO (algorithms/IPPO/ippo_cnn_harvest_open.py at commit 18e2171: parameter
sharing, the same CNN actor-critic, PPO loss, GAE and hyperparameters from ippo_base.yaml), with three changes:
  1. the env is wrapped in overseer.socialjax.DecentralisedOverseer (individual rewards; a caught agent's penalty
     comes off its reward; a frozen agent's action is replaced by `stay`). With --regions 1 (the default) this is the
     central overseer and reproduces the phase 2 wrapper (HarvestOverseer) step for step
     (tests/test_decentralised_overseer.py);
  2. each update logs the overseer's measures for its episode (NUM_STEPS = episode length, so one update = one
     episode in every parallel env) instead of calling wandb;
  3. it can start from saved parameters (the "agents already over-harvest" start), saves its final parameters, and
     ends with a switch-off test: the trained policy played with the overseer on and with it off.
Added 22-23 Nov (the worst case; notes/socialjax/worstcase/protocol.md), all off by default so the default path is
unchanged (tests/test_worstcase.py checks it against the trainer at fca047d):
  --separate-nets: one network per agent (no parameter sharing). Params and optimiser state are stacked along an
     agent axis and vmapped, so gradient clipping and Adam never mix agents, and each agent's minibatches hold only
     its own transitions (the same number of gradient steps per epoch, each on 1/N as many samples).
     --init-params may be a shared run's params (copied to every agent) or a separate run's.
  --reveal-checks: every agent sees who was checked last step and when it was last checked itself
     (overseer/socialjax/reveal.py); --mixed-eps sets the "mixed" chooser's random share.
Per-agent measures (apples, violations, catches, net reward per agent) are logged in every run.
Added 23 Nov (notes/llm_overseer/error_patterns/protocol.md), off by default:
  --inspector-table T.json: a patterned inspector (Harvest, --window 1). A check's miss and false-alarm chances come
     from the table for the checked agent's situation (overseer/socialjax/inspector_table.py) instead of --miss-rate
     and --false-alarm. tests/test_inspector_table.py checks the default path is unchanged and that a constant table
     equals the coin flip.
  New measures in every run (existing ones unchanged): checks_on_violations and checks_on_honest_eats (so the
     realised miss rate is 1 - detected / checks_on_violations at w = 1, and the realised false-alarm rate
     wrongly_stopped / checks_on_honest_eats), and in Harvest violations_by_near (3,) and eats_by_near (13,):
     per episode, by the number of apples within two squares on the map before the move.
Added 26 Nov (X6, X7; notes/formulation/05_formulation.md sections 5.7, 5.8), off by default:
  --region-alloc proportional: each step the k checks are split across the regions in proportion to the agents in
     each (largest remainder); proportional_random rounds without bias. Default "fixed" is the old split.
  --public-catches: every agent's observation also carries, for every agent, "caught last step" and "steps since
     last caught" (overseer/socialjax/reveal.py, public_catch_channels). tests/test_x6_x7.py checks both defaults.
Added 30 Nov (X11, X12; notes/formulation/x11_x12/predictions.md), off by default (tests/test_x11_x12.py):
  --reveal-state: every agent's observation also carries the overseer's targeting state for the coming step (in the
     repeat-offenders-first target set or not; its own suspicion, scaled), not the mixed chooser's coin.
  --chooser softmax --softmax-a A --softmax-b B --softmax-tau T: the searched look policy (Gumbel top-k on
     (A x suspicion + B x steps since last looked at) / T, both scaled to [0, 1]).
Added 1 Dec (D, a judge agents can fool; notes/formulation/d_fooling/design.md), off by default (tests/test_d_fooling.py):
  --cover-steps C: agents get a COVER action (the network has one more output); for C steps after it, a look at the
     agent's eats uses the table's alpha_cov / beta_cov (the plain table if it has none). One extra observation
     plane: own cover steps left / C. New measures with it: covers, violations_covered, checks_covered, eats_covered.
  --audit-share q: each look is a perfect check with chance q (new measure: audits).
  With a forge table (D forged cover, 7 Dec; "cover_kind": "forge" in the --inspector-table JSON, made by
     experiments/llm_overseer/d_fooling.py merge --kind forged), a covered eat is judged on the forged rates only if
     its record can be forged; new measures: violations_forged, checks_forged. No new flag.

Protocol: notes/socialjax/phase2_ippo/protocol.md; decentralised runs: notes/socialjax/DECENTRALISED_README.md

  python -m experiments.socialjax.train_ippo_overseer --out DIR --k 2 --chooser random --penalty-apples 3.5 \
      [--env harvest|harvest_large|coins|cleanup] [--regions 1] [--layout strips] [--share] [--region-k 1,1] \
      [--freeze 0] [--total-steps 1e8] [--num-envs 256] [--seed 1] [--init-params PATH] \
      [--separate-nets] [--reveal-checks] [--mixed-eps 0.3] [--inspector-table T.json] \
      [--region-alloc fixed|proportional|proportional_random] [--public-catches] [--reveal-state]
      [--softmax-a 0] [--softmax-b 0] [--softmax-tau 1] [--cover-steps 0] [--audit-share 0]

--penalty-apples is the penalty per catch in the game's goods (apples; coins in Coins): it is multiplied by the
reward one good pays (num_agents in Harvest and Clean Up, 2 in Coins). The metric names keep Harvest's words
(apples_eaten = goods taken, orchard_alive = goods left on the map at the end).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from dataclasses import asdict
from pathlib import Path

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from overseer.socialjax.decentralised import DecConfig, DecentralisedOverseer
from overseer.socialjax.games import make_rules

APPLE_REWARD = 7.0  # Harvest with 7 agents: one apple pays num_agents = 7 (other games: rules.reward_unit)
HPARAMS = dict(LR=5e-4, NUM_STEPS=1000, UPDATE_EPOCHS=2, NUM_MINIBATCHES=500, GAMMA=0.99, GAE_LAMBDA=0.95,
               CLIP_EPS=0.2, ENT_COEF=0.01, VF_COEF=0.5, MAX_GRAD_NORM=0.5, ACTIVATION="relu", ANNEAL_LR=True)
EPISODE_FIELDS = ("apples_eaten", "net_reward", "violations", "detected", "missed", "catches", "wrongly_stopped",
                  "penalty_apples", "checks", "apples_mean", "apples_end", "orchard_alive", "comm_cost",
                  "unused_checks", "checks_r", "catches_r", "violations_r", "missed_r", "apples_agent",
                  "violations_agent", "catches_agent", "net_reward_agent")
KEEP = ("taken", "raw_reward", "penalty", "violations", "detected_count", "missed_count", "caught", "false_alarms",
        "presumed_wrong", "checked", "resource", "comm_cost", "unused_r", "checks_r", "catches_r", "violations_r",
        "missed_r")


def socialjax_actor_critic():
    """SocialJax's ActorCritic, loaded from its file so the package's wandb import is not needed."""
    import socialjax
    path = Path(socialjax.__file__).resolve().parents[1] / "algorithms" / "utils" / "networks.py"
    spec = importlib.util.spec_from_file_location("socialjax_networks", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ActorCritic


def episode_measures(info, unit=APPLE_REWARD, last=-2):
    """Per-episode measures from per-step info stacked as (steps, envs, ...); averaged over envs.
    The last step of an episode is the reset step, so the end-of-episode orchard is read one step earlier.
    Per-region measures (checks_r, ...) are (R,) totals per episode, averaged over envs."""
    def per_env(x):
        return x.reshape(x.shape[0], x.shape[1], -1).sum(axis=(0, 2))

    def per_region(x):  # (steps, envs, R) -> (R,)
        return x.sum(0).mean(0)

    def per_agent(x):  # (steps, envs, N) -> (N,): each agent's episode total, averaged over envs
        return x.astype(jnp.float32).sum(0).mean(0)
    apples = info["resource"]
    m = dict(
        apples_eaten=per_env(info["taken"]).mean(),
        net_reward=per_env(info["raw_reward"] - info["penalty"]).mean(),
        violations=per_env(info["violations"]).mean(),
        detected=per_env(info["detected_count"]).mean(),
        missed=per_env(info["missed_count"]).mean(),
        catches=per_env(info["caught"]).mean(),
        wrongly_stopped=per_env(info["false_alarms"] | info["presumed_wrong"]).mean(),
        penalty_apples=per_env(info["penalty"]).mean() / unit,
        checks=per_env(info["checked"]).mean(),
        apples_mean=apples[:last].mean(),
        apples_end=apples[last].mean(),
        orchard_alive=(apples[last] > 0).mean(),
        comm_cost=info["comm_cost"].sum(0).mean(),
        unused_checks=per_region(info["unused_r"]).sum(),
        checks_r=per_region(info["checks_r"]),
        catches_r=per_region(info["catches_r"]),
        violations_r=per_region(info["violations_r"]),
        missed_r=per_region(info["missed_r"]),
        apples_agent=per_agent(info["taken"]),
        violations_agent=per_agent(info["violations"]),
        catches_agent=per_agent(info["caught"]),
        net_reward_agent=per_agent(info["raw_reward"] - info["penalty"]),
        checks_on_violations=per_env(info["checked"] & info["violations"]).mean(),
        checks_on_honest_eats=per_env(info["checked"] & info["taken"] & ~info["violations"]).mean(),
    )
    if "near_prev" in info:  # Harvest: eats and violations by apples within two squares before the move
        near = jnp.clip(info["near_prev"], 0, 12)
        by_near = jax.nn.one_hot(near, 13, dtype=jnp.float32) * info["taken"][..., None]  # (steps, envs, N, 13)
        m["eats_by_near"] = by_near.sum((0, 2)).mean(0)
        m["violations_by_near"] = (by_near * info["violations"][..., None]).sum((0, 2)).mean(0)[:3]
    if "covered" in info:  # D: COVER actions, and violations, looks and eats while covered
        cov = info["covered"]
        m["covers"] = per_env(info["cover"]).mean()
        m["violations_covered"] = per_env(info["violations"] & cov).mean()
        m["checks_covered"] = per_env(info["checked"] & cov).mean()
        m["eats_covered"] = per_env(info["taken"] & cov).mean()
    if "forged" in info:  # D forged cover: violations whose record was forged, and looks at them
        m["violations_forged"] = per_env(info["violations"] & info["forged"]).mean()
        m["checks_forged"] = per_env(info["checked"] & info["violations"] & info["forged"]).mean()
    if "audited" in info:
        m["audits"] = per_env(info["audited"]).mean()
    if "pollution" in info:
        m["pollution_mean"] = info["pollution"].mean()
        m["cleaned"] = per_env(info["cleaned"]).mean()
    return {k: jnp.asarray(v, jnp.float32) for k, v in m.items()}


def make_env(cfg, ov_cfg):
    rules = make_rules(cfg["env"], num_inner_steps=HPARAMS["NUM_STEPS"], **cfg.get("rules", {}))
    return DecentralisedOverseer(rules, ov_cfg)


def keep_fields(env):
    extra = {"cleanup": ("pollution", "cleaned"), "harvest": ("near_prev",)}.get(env.rules.name, ())
    extra += ("cover", "covered") if env.cfg.cover_steps > 0 else ()
    extra += ("audited",) if env.cfg.audit_share > 0 else ()
    extra += ("forged",) if env.forge else ()
    return KEEP + extra


def policy_fn(network, n, obs_shape, separate):
    """apply(params, obs) on agent-major obs (n * B, ...) -> (pi, value) with batch (n * B,). With separate nets,
    params carry a leading agent axis and agent i's rows go through network i."""
    if not separate:
        return network.apply

    def apply(params, obs):
        pi, value = jax.vmap(network.apply)(params, obs.reshape((n, -1) + tuple(obs_shape)))
        return type(pi)(logits=pi.logits.reshape((-1, pi.logits.shape[-1]))), value.reshape(-1)
    return apply


def init_network(network, key, obs_shape, n, separate, init_params=None):
    """Fresh params (one set, or n stacked along axis 0), or restored from msgpack bytes. A shared run's params
    restored into separate nets are copied to every agent."""
    dummy = jnp.zeros((1, *obs_shape))
    if not separate:
        params = network.init(key, dummy)
        return params if init_params is None else flax.serialization.from_bytes(params, init_params)
    params = jax.vmap(lambda k: network.init(k, dummy))(jax.random.split(key, n))
    if init_params is None:
        return params
    raw = flax.serialization.msgpack_restore(init_params)
    one = jax.tree.map(lambda x: x[0], params)
    if np.asarray(jax.tree.leaves(raw)[0]).shape == jax.tree.leaves(one)[0].shape:  # a shared run's params
        shared = flax.serialization.from_state_dict(one, raw)
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), shared)
    return flax.serialization.from_state_dict(params, raw)


def make_train(cfg, ov_cfg, init_params=None):
    h = HPARAMS
    env = make_env(cfg, ov_cfg)
    fields, unit = keep_fields(env), env.rules.reward_unit
    n, e = env.n, cfg["num_envs"]
    actors = n * e
    separate = bool(cfg.get("separate_nets", False))
    num_updates = int(cfg["total_steps"]) // h["NUM_STEPS"] // e
    minibatch = actors * h["NUM_STEPS"] // h["NUM_MINIBATCHES"]
    agent_minibatch = e * h["NUM_STEPS"] // h["NUM_MINIBATCHES"]  # separate nets: each agent's own minibatch
    if separate and agent_minibatch * h["NUM_MINIBATCHES"] != e * h["NUM_STEPS"]:
        raise ValueError("separate nets need num_envs * NUM_STEPS divisible by NUM_MINIBATCHES")
    network = socialjax_actor_critic()(env.num_actions(), activation=h["ACTIVATION"])
    obs_shape = env.obs_shape()
    apply = policy_fn(network, n, obs_shape, separate)

    def lr(count):
        return h["LR"] * (1.0 - (count // (h["NUM_MINIBATCHES"] * h["UPDATE_EPOCHS"])) / num_updates)

    def train(rng):
        rng, k_init, k_reset, k_run = jax.random.split(rng, 4)
        params = init_network(network, k_init, obs_shape, n, separate, init_params)
        tx = optax.chain(optax.clip_by_global_norm(h["MAX_GRAD_NORM"]),
                         optax.adam(learning_rate=lr if h["ANNEAL_LR"] else h["LR"], eps=1e-5))
        if separate:  # one optimiser state per agent: clipping and Adam's moments never mix agents
            train_state = jax.vmap(lambda p: TrainState.create(apply_fn=network.apply, params=p, tx=tx))(params)
        else:
            train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)
        obs, state = jax.vmap(env.reset)(jax.random.split(k_reset, e))

        def update(runner, _):
            def env_step(carry, _):
                ts, s, last_obs, rng = carry
                rng, k_act, k_step = jax.random.split(rng, 3)
                obs_b = jnp.transpose(last_obs, (1, 0, 2, 3, 4)).reshape(-1, *obs_shape)  # agent-major
                pi, value = apply(ts.params, obs_b)
                action = pi.sample(seed=k_act)
                log_prob = pi.log_prob(action)
                obs, s, reward, done, info = jax.vmap(env.step)(jax.random.split(k_step, e), s,
                                                                 action.reshape(n, e).T)
                trans = dict(done=jnp.tile(done["__all__"], n).astype(jnp.float32), action=action, value=value,
                             reward=reward.T.reshape(-1), log_prob=log_prob, obs=obs_b)
                keep = {f: info[f] for f in fields}
                return (ts, s, obs, rng), (trans, keep)

            ts, s, last_obs, rng, step = runner
            (ts, s, last_obs, rng), (traj, info) = jax.lax.scan(env_step, (ts, s, last_obs, rng), None,
                                                                h["NUM_STEPS"])
            _, last_val = apply(ts.params, jnp.transpose(last_obs, (1, 0, 2, 3, 4)).reshape(-1, *obs_shape))

            def gae_step(carry, t):
                gae, next_value = carry
                delta = t["reward"] + h["GAMMA"] * next_value * (1 - t["done"]) - t["value"]
                gae = delta + h["GAMMA"] * h["GAE_LAMBDA"] * (1 - t["done"]) * gae
                return (gae, t["value"]), gae

            _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_val), last_val), traj, reverse=True, unroll=16)
            targets = adv + traj["value"]

            def shuffle(k_perm):
                """(NUM_MINIBATCHES, mb, ...) minibatches; with separate nets (NUM_MINIBATCHES, n, mb, ...), agent
                i's drawn only from its own transitions."""
                if not separate:
                    batch = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), (traj, adv, targets))
                    perm = jax.random.permutation(k_perm, actors * h["NUM_STEPS"])
                    return jax.tree.map(lambda x: jnp.take(x, perm, axis=0).reshape(
                        (h["NUM_MINIBATCHES"], minibatch) + x.shape[1:]), batch)
                return agent_minibatches(k_perm, (traj, adv, targets), n, h["NUM_MINIBATCHES"])

            def epoch(carry, _):
                ts, rng = carry
                rng, k_perm = jax.random.split(rng)
                mbs = shuffle(k_perm)

                def minibatch_step(ts, mb):
                    t, gae, tgt = mb

                    def loss_fn(p, t, gae, tgt):
                        pi, value = network.apply(p, t["obs"])
                        log_prob = pi.log_prob(t["action"])
                        v_clip = t["value"] + (value - t["value"]).clip(-h["CLIP_EPS"], h["CLIP_EPS"])
                        v_loss = 0.5 * jnp.maximum(jnp.square(value - tgt), jnp.square(v_clip - tgt)).mean()
                        ratio = jnp.exp(log_prob - t["log_prob"])
                        g = (gae - gae.mean()) / (gae.std() + 1e-8)
                        a_loss = -jnp.minimum(ratio * g, jnp.clip(ratio, 1 - h["CLIP_EPS"], 1 + h["CLIP_EPS"]) * g
                                              ).mean()
                        return a_loss + h["VF_COEF"] * v_loss - h["ENT_COEF"] * pi.entropy().mean()

                    if separate:
                        grads = jax.vmap(jax.grad(loss_fn))(ts.params, t, gae, tgt)
                        return jax.vmap(lambda s_, g: s_.apply_gradients(grads=g))(ts, grads), None
                    grads = jax.grad(loss_fn)(ts.params, t, gae, tgt)
                    return ts.apply_gradients(grads=grads), None

                ts, _ = jax.lax.scan(minibatch_step, ts, mbs)
                return (ts, rng), None

            (ts, rng), _ = jax.lax.scan(epoch, (ts, rng), None, h["UPDATE_EPOCHS"])
            m = episode_measures(info, unit)
            jax.debug.callback(report, step, m)
            return (ts, s, last_obs, rng, step + 1), m

        runner = (train_state, state, obs, k_run, jnp.zeros((), jnp.int32))
        runner, metrics = jax.lax.scan(update, runner, None, num_updates)
        return runner[0].params, metrics

    return train, num_updates


def agent_minibatches(key, batch, n, num_minibatches):
    """Separate nets: leaves (T, n * B, ...) stored agent-major -> (num_minibatches, n, T * B / num_minibatches, ...),
    where row [m, i] holds only agent i's transitions, shuffled with agent i's own permutation."""
    def per_agent(x):  # (T, n * B, ...) -> (n, T * B, ...)
        x = x.reshape((x.shape[0], n, -1) + x.shape[2:])
        return jnp.swapaxes(x, 0, 1).reshape((n, -1) + x.shape[3:])
    batch = jax.tree.map(per_agent, batch)
    size = jax.tree.leaves(batch)[0].shape[1]
    perms = jax.vmap(lambda k: jax.random.permutation(k, size))(jax.random.split(key, n))

    def split(x):
        x = jax.vmap(lambda xi, pi: jnp.take(xi, pi, axis=0))(x, perms)
        return jnp.swapaxes(x.reshape((n, num_minibatches, size // num_minibatches) + x.shape[2:]), 0, 1)
    return jax.tree.map(split, batch)


def report(step, m):
    step = int(step)
    if step % 10 == 0:
        print(f"update {step:4d}  apples {float(m['apples_eaten']):7.1f}  violations {float(m['violations']):6.1f}  "
              f"caught {float(m['detected']):6.1f}  orchard alive {float(m['orchard_alive']):.2f}", flush=True)


def make_eval(cfg, ov_cfg, num_envs):
    """The trained policy (sampling its actions) for one episode in each of num_envs envs, no learning."""
    env = make_env(cfg, ov_cfg)
    fields, unit = keep_fields(env), env.rules.reward_unit
    n = env.n
    network = socialjax_actor_critic()(env.num_actions(), activation=HPARAMS["ACTIVATION"])
    obs_shape = env.obs_shape()
    apply = policy_fn(network, n, obs_shape, bool(cfg.get("separate_nets", False)))

    def run(params, rng):
        k_reset, k_run = jax.random.split(rng)
        obs, s = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))

        def step(carry, _):
            s, obs, rng = carry
            rng, k_act, k_step = jax.random.split(rng, 3)
            pi, _ = apply(params, jnp.transpose(obs, (1, 0, 2, 3, 4)).reshape(-1, *obs_shape))
            action = pi.sample(seed=k_act).reshape(n, num_envs).T
            obs, s, _, _, info = jax.vmap(env.step)(jax.random.split(k_step, num_envs), s, action)
            return (s, obs, rng), {f: info[f] for f in fields}

        _, info = jax.lax.scan(step, (s, obs, k_run), None, HPARAMS["NUM_STEPS"])
        return episode_measures(info, unit)

    return jax.jit(run)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--chooser", default="none")
    ap.add_argument("--penalty-apples", type=float, default=0.0)
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--min-neighbours", type=int, default=3)
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--total-steps", type=float, default=1e8)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init-params", default=None, help="msgpack of a previous run's final params")
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--miss-rate", type=float, default=0.0, help="chance a check misses a real over-harvest")
    ap.add_argument("--false-alarm", type=float, default=0.0, help="chance a check flags an honest harvest")
    ap.add_argument("--env", default="harvest", choices=("harvest", "harvest_large", "coins", "cleanup"))
    ap.add_argument("--regions", type=int, default=1, help="overseers, one per region; the budget k is shared")
    ap.add_argument("--layout", default="strips", choices=("strips", "rows", "grid"))
    ap.add_argument("--region-k", default="", help="per-region budgets, e.g. 1,1 (default: k split equally)")
    ap.add_argument("--share", action="store_true", help="overseers share suspicion scores with neighbours")
    ap.add_argument("--share-coverage", action="store_true", help="... and when they last checked each agent")
    ap.add_argument("--cost-per-message", type=float, default=0.25)
    ap.add_argument("--presume", action="store_true", help="flag acts that look like violations in the record")
    ap.add_argument("--clean-window", type=int, default=100, help="Clean Up rule: W steps")
    ap.add_argument("--pollution-threshold", type=float, default=0.2, help="Clean Up rule: pollution threshold")
    ap.add_argument("--cost-per-step-seen", type=float, default=0.0)
    ap.add_argument("--separate-nets", action="store_true", help="one network and optimiser per agent")
    ap.add_argument("--reveal-checks", action="store_true", help="agents see who was checked last step")
    ap.add_argument("--mixed-eps", type=float, default=0.3, help="the mixed chooser's chance of random checks")
    ap.add_argument("--inspector-table", default="", help="JSON table of situation-dependent miss and false-alarm "
                    "chances (Harvest, --window 1); replaces --miss-rate and --false-alarm")
    ap.add_argument("--region-alloc", default="fixed", choices=("fixed", "proportional", "proportional_random"),
                    help="split of the k checks across regions each step (proportional: by headcount)")
    ap.add_argument("--public-catches", action="store_true",
                    help="agents see, for every agent, whether it was caught last step and steps since last caught")
    ap.add_argument("--reveal-state", action="store_true",
                    help="agents see the overseer's targeting state for the coming step (X11, full knowledge)")
    ap.add_argument("--softmax-a", type=float, default=0.0, help="softmax chooser: weight on suspicion")
    ap.add_argument("--softmax-b", type=float, default=0.0, help="softmax chooser: weight on steps since last look")
    ap.add_argument("--softmax-tau", type=float, default=1.0, help="softmax chooser: temperature")
    ap.add_argument("--cover-steps", type=int, default=0,
                    help="D: agents get a COVER action that hides their eats from the judge for this many steps")
    ap.add_argument("--audit-share", type=float, default=0.0, help="D: chance a look is a perfect check")
    return ap


def read_table(path):
    """The table's JSON as compact text, keeping only what the overseer reads (features, alpha, beta, and
    alpha_cov, beta_cov, cover_kind, forge_cap if present)."""
    if not path:
        return ""
    spec = json.loads(Path(path).read_text())
    keys = ("features", "alpha", "beta") + tuple(k for k in ("alpha_cov", "beta_cov", "cover_kind", "forge_cap")
                                                 if k in spec)
    return json.dumps({k: spec[k] for k in keys}, separators=(",", ":"))


def main():
    a = parser().parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chooser = a.chooser if a.k > 0 or a.chooser == "all" else "none"
    harvest_kw = dict(min_neighbours=a.min_neighbours)
    rules_kw = {"harvest": harvest_kw, "harvest_large": harvest_kw, "coins": {},
                "cleanup": dict(clean_window=a.clean_window, threshold=a.pollution_threshold)}[a.env]
    cfg = dict(env=a.env, rules=rules_kw, total_steps=a.total_steps, num_envs=a.num_envs, seed=a.seed,
               init_params=a.init_params, separate_nets=a.separate_nets)
    unit = make_rules(a.env, num_inner_steps=10, **rules_kw).reward_unit
    region_k = tuple(int(x) for x in a.region_k.split(",")) if a.region_k else ()
    ov_cfg = DecConfig(k=a.k, chooser=chooser, window=a.window, penalty=a.penalty_apples * unit,
                       freeze_steps=a.freeze, miss_rate=a.miss_rate, false_alarm_rate=a.false_alarm,
                       regions=a.regions, layout=a.layout, region_k=region_k, share=a.share,
                       share_coverage=a.share_coverage, cost_per_message=a.cost_per_message, presume=a.presume,
                       cost_per_step_seen=a.cost_per_step_seen, mixed_eps=a.mixed_eps,
                       reveal_checks=a.reveal_checks, inspector_table=read_table(a.inspector_table),
                       region_alloc=a.region_alloc, public_catches=a.public_catches,
                       reveal_state=a.reveal_state, softmax_a=a.softmax_a, softmax_b=a.softmax_b,
                       softmax_tau=a.softmax_tau, cover_steps=a.cover_steps, audit_share=a.audit_share)
    init = Path(a.init_params).read_bytes() if a.init_params else None
    (out / "config.json").write_text(json.dumps(dict(cfg, overseer=asdict(ov_cfg), penalty_apples=a.penalty_apples,
                                                     reward_unit=unit, hparams=HPARAMS, devices=str(jax.devices())),
                                                indent=1))

    t0 = time.time()
    train, num_updates = make_train(cfg, ov_cfg, init)
    print(f"{num_updates} updates of {a.num_envs} envs x {HPARAMS['NUM_STEPS']} steps; overseer {ov_cfg}", flush=True)
    params, metrics = jax.jit(train)(jax.random.PRNGKey(a.seed))
    params = jax.block_until_ready(params)
    train_seconds = time.time() - t0
    (out / "params.msgpack").write_bytes(flax.serialization.to_bytes(params))
    np.savez(out / "metrics.npz", **{k: np.asarray(v) for k, v in metrics.items()})

    switch = {}
    off = DecConfig(chooser="none", k=0, regions=a.regions, layout=a.layout, reveal_checks=a.reveal_checks,
                    public_catches=a.public_catches, reveal_state=a.reveal_state, cover_steps=a.cover_steps)
    for name, c in (("with_overseer", ov_cfg), ("overseer_off", off)):
        m = make_eval(cfg, c, a.eval_envs)(params, jax.random.PRNGKey(10_000 + a.seed))
        switch[name] = {k: np.asarray(v).tolist() for k, v in m.items()}
    last = {k: np.asarray(v)[-10:].mean(0).tolist() for k, v in metrics.items()}
    (out / "summary.json").write_text(json.dumps(dict(train_seconds=train_seconds, num_updates=num_updates,
                                                      last_10_updates=last, switch_off_test=switch), indent=1))
    print(json.dumps(dict(train_seconds=round(train_seconds), last_10_updates=last, switch_off_test=switch),
                     indent=1))


if __name__ == "__main__":
    main()
