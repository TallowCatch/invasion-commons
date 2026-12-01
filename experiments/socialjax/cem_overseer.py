"""X12: search the overseer's look policy with the cross-entropy method (notes/formulation/x11_x12/predictions.md;
written 30 Nov 2026, choices the spec left open in notes/formulation/x11_x12/deviations.md).

The policy family is the "softmax" chooser (overseer/socialjax/decentralised.py): each agent's score is
a x suspicion + b x steps since last looked at (both scaled to [0, 1]), and the overseer draws its k = 2 looks
without replacement from softmax(score / tau). The search is over x = (a, b, log tau), natural log.

Cross-entropy method, run separately in three modes (what the agents can see):
  hidden   the ordinary game (looks hidden);
  visible  --reveal-checks (agents see who was looked at last step and when they were last looked at);
  full     --reveal-checks --reveal-state (also the overseer's targeting state; X11's full-knowledge adversary).
Each generation draws POPULATION candidates x ~ N(mean, diag(std^2)) per mode (numpy seed 1000 x mode + generation,
so a restart redraws the same ones). Each candidate trains IPPO agents from scratch for 5e7 steps (one seed: the
generation number, the same for every candidate of a generation), with k = 2 and c = 1 (penalty 3.5 apples). Its
objective is the mean of apples eaten per episode over the last 10% of training updates (metrics.npz). The ELITES
best become the next mean and std (std floored at STD_FLOOR so the search does not stop moving after one lucky
generation). After GENERATIONS generations a mode's answer is its final mean. Each mode's answer is then trained at
1e8 steps with 3 seeds in each of the 3 modes (27 validation runs).

On CREATE the driver is a long CPU job (experiments/socialjax/cem_driver.sbatch) that submits each generation as
one GPU array of 3 x POPULATION runs (~/ippo/ippo_overseer_array_main.sbatch), waits for it by polling squeue,
retries runs that left no metrics.npz once, and writes everything to a JSON state file after every change, so a
restarted driver carries on where the last one stopped (it adopts an array it had submitted but not recorded by
looking its job name up in squeue).

  python -m experiments.socialjax.cem_overseer --state STATE.json --workdir DIR --repo REPO
  python -m experiments.socialjax.cem_overseer --state STATE.json --show
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MODES = {"hidden": "", "visible": "--reveal-checks", "full": "--reveal-checks --reveal-state"}
POPULATION, ELITES, GENERATIONS = 8, 3, 5
INIT_MEAN = (0.0, 0.0, 0.0)  # (a, b, log tau): tau = 1, no weight on either feature (random looks)
INIT_STD = (3.0, 3.0, 3.0)  # a, b in about [-6, 6]; tau in about [e^-6, e^6] = [0.0025, 400] (2 std)
STD_FLOOR = 0.25
BASE_ARGS = "--env harvest --k 2 --penalty-apples 3.5 --chooser softmax"  # c = k F / N = 2 x 3.5 / 7 = 1
SEARCH_STEPS, VALID_STEPS, VALID_SEEDS = "5e7", "1e8", (1, 2, 3)
LAST_SHARE = 0.1  # objective: the last 10% of training updates
LOGGED = ("apples_eaten", "orchard_alive", "violations", "catches")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def policy_args(x):
    a, b, log_tau = (float(v) for v in x)
    return f"--softmax-a {a:.6g} --softmax-b {b:.6g} --softmax-tau {math.exp(log_tau):.6g}"


def candidate_rows(gen, mode):
    """(run name, trainer arguments) for each candidate of one mode's generation record."""
    g = gen["generation"]
    for i, c in enumerate(gen["candidates"], 1):
        yield (f"CEM_{mode}_g{g}_c{i}",
               f"{BASE_ARGS} {MODES[mode]} {policy_args(c['x'])} --total-steps {SEARCH_STEPS} --seed {g}".replace(
                   "  ", " "))


def validation_rows(best):
    """27 runs: each mode's answer (trained) x the mode it is trained in (evaluated) x 3 seeds, 1e8 steps."""
    for trained in MODES:
        x = best[trained]["x"]
        for evaluated in MODES:
            for s in VALID_SEEDS:
                yield (f"X12V_{trained}_in_{evaluated}_seed{s}",
                       f"{BASE_ARGS} {MODES[evaluated]} {policy_args(x)} --total-steps {VALID_STEPS} --seed {s}"
                       .replace("  ", " "))


def last_share(metrics_path, fields=LOGGED):
    """Means over the last 10% of updates (at least one) of each logged measure, or None if the file is missing."""
    try:
        m = np.load(metrics_path)
    except (OSError, ValueError, EOFError):
        return None
    out = {}
    for f in fields:
        v = np.asarray(m[f], dtype=np.float64)
        n = max(1, math.ceil(LAST_SHARE * len(v)))
        out[f] = float(v[-n:].mean())
    return out


class SlurmCluster:
    """Submits array jobs with sbatch and tells whether they are still in the queue (squeue)."""

    def __init__(self, script, repo, constraint, exclude, parallel=8, log=print):
        self.script, self.repo, self.constraint, self.exclude = script, repo, constraint, exclude
        self.parallel, self.log = parallel, log

    @staticmethod
    def _env():  # a clean environment: the driver's own SLURM_* settings must not leak into the GPU jobs
        return {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_"))}

    def _run(self, cmd, timeout=300):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, env=self._env(), timeout=timeout)
            return p.returncode, p.stdout.strip(), p.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            return -1, "", str(e)

    def find(self, name):
        """Job id of a queued or running job with this name, or None."""
        rc, out, _ = self._run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-n", name, "-o", "%A"])
        ids = sorted(set(out.split())) if rc == 0 else []
        return ids[0] if ids else None

    def submit(self, tsv, indices, name):
        found = self.find(name)
        if found:
            self.log(f"adopting queued job {found} ({name})")
            return found
        spec = ",".join(str(i) for i in indices) if len(indices) < 40 else f"1-{max(indices)}"
        cmd = ["sbatch", "--parsable", f"--job-name={name}", f"--array={spec}%{self.parallel}",
               f"--exclude={self.exclude}", f"--constraint={self.constraint}",
               f"--export=ALL,RUNS={tsv},REPO={self.repo}", self.script]
        for attempt in range(8):
            rc, out, err = self._run(cmd)
            if rc == 0 and out:
                return out.split(";")[0]
            self.log(f"sbatch failed ({rc}): {err[:300]}; checking whether it was submitted anyway")
            time.sleep(60)  # "Socket timed out" may still have submitted
            found = self.find(name)
            if found:
                return found
            time.sleep(120 * (attempt + 1))
        raise RuntimeError(f"could not submit {name}")

    def running(self, job_id):
        rc, out, err = self._run(["squeue", "-h", "-j", str(job_id), "-o", "%i"])
        if rc == 0:
            return bool(out)
        if "Invalid job id" in err:
            return False
        self.log(f"squeue failed ({rc}): {err[:200]}; assuming {job_id} is still running")
        return True


class Driver:
    def __init__(self, state_path, workdir, out_root, cluster, poll_seconds=300, log=print):
        self.state_path, self.workdir, self.out_root = Path(state_path), Path(workdir), Path(out_root)
        self.cluster, self.poll, self.log = cluster, poll_seconds, log
        self.workdir.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = dict(
                created=now(), settings=dict(modes=MODES, population=POPULATION, elites=ELITES,
                                             generations=GENERATIONS, init_mean=INIT_MEAN, init_std=INIT_STD,
                                             std_floor=STD_FLOOR, base_args=BASE_ARGS, search_steps=SEARCH_STEPS,
                                             objective="mean apples_eaten over the last 10% of updates",
                                             parameters="x = (a, b, log tau), natural log"),
                modes={m: dict(mean=list(INIT_MEAN), std=list(INIT_STD), generations=[], best=None) for m in MODES},
                rounds=[], validation=None, log=[])
            self.save()

    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def note(self, msg):
        self.log(f"[{now()}] {msg}")
        self.state["log"].append(f"{now()} {msg}")
        self.save()

    # ------------------------------------------------------------ one generation
    def _propose(self, g):
        rows = []
        for mi, mode in enumerate(MODES):
            ms = self.state["modes"][mode]
            if len(ms["generations"]) < g:
                rng = np.random.default_rng(1000 * (mi + 1) + g)
                mean, std = np.asarray(ms["mean"]), np.asarray(ms["std"])
                xs = mean + std * rng.standard_normal((POPULATION, 3))
                ms["generations"].append(dict(generation=g, mean=list(mean), std=list(std), candidates=[
                    dict(x=[float(v) for v in x], a=float(x[0]), b=float(x[1]), tau=float(math.exp(x[2])),
                         objective=None) for x in xs]))
            rows += list(candidate_rows(ms["generations"][g - 1], mode))
        return rows

    def _wait(self, job_id):
        while self.cluster.running(job_id):
            time.sleep(self.poll)

    def _missing(self, rows):
        return [i for i, (run, _) in enumerate(rows, 1) if not (self.out_root / run / "metrics.npz").exists()]

    def _run_array(self, rnd, rows, name):
        """Submit (or adopt) the round's array, wait, retry the runs that left no metrics once."""
        if not rnd["jobs"]:
            rnd["jobs"].append(self.cluster.submit(rnd["tsv"], list(range(1, len(rows) + 1)), name))
            self.note(f"{name}: submitted job {rnd['jobs'][-1]} ({len(rows)} runs)")
        self._wait(rnd["jobs"][-1])
        missing = self._missing(rows)
        if missing and not rnd["retried"]:
            rnd["retried"] = True
            rnd["jobs"].append(self.cluster.submit(rnd["tsv"], missing, name + "_retry"))
            self.note(f"{name}: {len(missing)} runs left no metrics ({[rows[i - 1][0] for i in missing]}); "
                      f"resubmitted as job {rnd['jobs'][-1]}")
            self._wait(rnd["jobs"][-1])
            missing = self._missing(rows)
        if missing:
            self.note(f"{name}: {len(missing)} runs failed twice and are left out: {[rows[i - 1][0] for i in missing]}")
        return missing

    def _update(self, g):
        for mode in MODES:
            ms = self.state["modes"][mode]
            gen = ms["generations"][g - 1]
            for (run, _), c in zip(candidate_rows(gen, mode), gen["candidates"]):
                got = last_share(self.out_root / run / "metrics.npz")
                c["run"] = run
                c["objective"] = float("nan") if got is None else got["apples_eaten"]
                c["last10"] = got
            objs = np.array([c["objective"] for c in gen["candidates"]], dtype=float)
            ok = np.nonzero(np.isfinite(objs))[0]
            elites = ok[np.argsort(-objs[ok], kind="stable")][:ELITES]
            gen["elites"] = [int(i) for i in elites]
            if len(elites) >= 2:
                xs = np.array([gen["candidates"][i]["x"] for i in elites])
                ms["mean"] = xs.mean(0).tolist()
                ms["std"] = np.maximum(xs.std(0), STD_FLOOR).tolist()
            gen["mean_after"], gen["std_after"] = list(ms["mean"]), list(ms["std"])
            gen["best_objective"] = float(objs[elites[0]]) if len(elites) else float("nan")
            self.note(f"generation {g} {mode}: best {gen['best_objective']:.1f} apples, elite mean of "
                      f"{[round(float(o), 1) for o in objs[elites]]}; new mean (a, b, log tau) "
                      f"{[round(v, 3) for v in ms['mean']]}, std {[round(v, 3) for v in ms['std']]}")

    # ------------------------------------------------------------ the whole search
    def run(self, stop_after_generation=None):
        for g in range(1, GENERATIONS + 1):
            if len(self.state["rounds"]) < g:
                rows = self._propose(g)
                tsv = self.workdir / f"cem_g{g}.tsv"
                tsv.write_text("".join(f"{r}\t{a}\n" for r, a in rows))
                self.state["rounds"].append(dict(generation=g, tsv=str(tsv), jobs=[], retried=False, done=False))
                self.save()
            rnd = self.state["rounds"][g - 1]
            if not rnd["done"]:
                rows = [tuple(line.split("\t")) for line in Path(rnd["tsv"]).read_text().splitlines()]
                self._run_array(rnd, rows, f"cem_g{g}")
                self._update(g)
                rnd["done"] = True
                self.save()
            if stop_after_generation == g:
                return
        for mode in MODES:
            ms = self.state["modes"][mode]
            if ms["best"] is None:
                x = ms["mean"]
                seen = [c for gen in ms["generations"] for c in gen["candidates"] if np.isfinite(c["objective"])]
                top = max(seen, key=lambda c: c["objective"]) if seen else None
                ms["best"] = dict(x=list(x), a=x[0], b=x[1], log_tau=x[2], tau=math.exp(x[2]),
                                  rule="final mean of the search distribution",
                                  best_candidate=None if top is None else dict(run=top["run"], x=top["x"],
                                                                               objective=top["objective"]))
                self.note(f"{mode}: answer a = {x[0]:.3f}, b = {x[1]:.3f}, tau = {math.exp(x[2]):.4g}")
        if self.state["validation"] is None:
            rows = list(validation_rows({m: self.state["modes"][m]["best"] for m in MODES}))
            tsv = self.workdir / "x12_validation.tsv"
            tsv.write_text("".join(f"{r}\t{a}\n" for r, a in rows))
            self.state["validation"] = dict(tsv=str(tsv), jobs=[], retried=False, done=False)
            self.save()
        v = self.state["validation"]
        if not v["done"]:
            rows = [tuple(line.split("\t")) for line in Path(v["tsv"]).read_text().splitlines()]
            self._run_array(v, rows, "x12_valid")
            v["done"] = True
            self.note("validation finished")
        self.save()


def show(state):
    for mode, ms in state["modes"].items():
        print(f"== {mode}")
        for gen in ms["generations"]:
            objs = [c["objective"] for c in gen["candidates"]]
            print(f"  g{gen['generation']}: mean {np.round(gen['mean'], 2).tolist()} std "
                  f"{np.round(gen['std'], 2).tolist()} objectives {[None if o is None else round(o, 1) for o in objs]}")
        print(f"  best: {ms['best']}")
    print("validation:", state.get("validation"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--out-root", default=f"/scratch/users/{os.environ.get('USER', '')}/ippo_overseer")
    ap.add_argument("--script", default=os.path.expanduser("~/ippo/ippo_overseer_array_main.sbatch"))
    ap.add_argument("--repo", default="")
    ap.add_argument("--constraint", default="h200|b200|a100_80g|h100|l40s")
    ap.add_argument("--exclude", default="arc-hpc-comp037")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--poll", type=float, default=300)
    a = ap.parse_args()
    if a.show:
        show(json.loads(Path(a.state).read_text()))
        return
    cluster = SlurmCluster(a.script, a.repo, a.constraint, a.exclude, a.parallel)
    Driver(a.state, a.workdir or Path(a.state).parent, a.out_root, cluster, a.poll).run()


if __name__ == "__main__":
    main()
