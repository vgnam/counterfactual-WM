"""Stage 4: planning with the frozen counterfactual world model (fig:oneshot, fig:closed-loop-*, tab:retry,
tab:closed-loop, tab:oneshot). Designs: experiments/configs/planning/{replan,oneshot}.json.

    python experiments/4_evaluate/planning.py replan [--list | --index I]    # replanning and same-event retries
    python experiments/4_evaluate/planning.py oneshot [--list | --index I]   # one-shot hindsight planning

Every decision encodes the current frame and picks the command by the cross-entropy method on the decoded one-frame
prediction. The two learned arms share predictor, readout, planner, random draws, goals and disturbances:
``trained_predictor`` plans with pi(mu(z_t, a')), ``counterfactual`` adds the residual of the outcome just observed,
pi(z_t) - pi(mu(z_{t-1}, a_{t-1})) (readout transport). The one-shot references plan with the true simulator:
``oracle_no_outcome`` minimizes the expected cost over the disturbance law (Gauss-Hermite) and
``oracle_true_disturbance`` the cost under the realized disturbance. The simulator runs in its own Python
environment (``CWM_SIM_<SIMULATOR>``, default: this interpreter) through cwm.sims.worker.
Writes planning/<design>/design.json and one directory per run with episodes.jsonl and run.json.
"""
import json
import os

import numpy as np
import torch

from cwm import io, registry
from cwm.model import WorldModel
from cwm.sims.worker import Remote


def sim_command(name):
    return os.environ.get("CWM_SIM_" + registry.dataset(name)["simulator"].upper())


def sigma_of(name):
    """Standard deviation of each scored coordinate's observed outcome on the evaluation population."""
    d = registry.dataset(name)
    truth = np.load(registry.data(d["population"], "population", "branches.npz"))["truth"]
    return truth[:, :, 0][..., d["coordinates"]].reshape(-1, len(d["coordinates"])).std(0)


def cem(m, z, residual, goal, sigma, limit, generator, population, elites, iterations):
    best_cost, best, mean, std = float("inf"), None, None, None
    for it in range(iterations):
        if it == 0:
            cand = (torch.rand(population, m.a, generator=generator, device=z.device) * 2 - 1) * limit
        else:
            cand = (mean + std * torch.randn(population, m.a, generator=generator, device=z.device)).clamp(-limit, limit)
        cost = ((((m.decode(m.predict(z, cand)) + residual) - goal) / sigma) ** 2).sum(-1)
        order = cost.argsort()
        if cost[order[0]] < best_cost:
            best_cost, best = float(cost[order[0]]), cand[order[0]].clone()
        top = cand[order[:elites]]
        mean, std = top.mean(0), top.std(0).clamp_min(0.01 * limit)
    return best


def cem_numpy(cost, dim, limit, rng, population, elites, iterations):
    best_cost, best, mean, std = float("inf"), None, None, None
    for it in range(iterations):
        cand = (rng.uniform(-limit, limit, (population, dim)) if it == 0 else
                np.clip(mean + std * rng.standard_normal((population, dim)), -limit, limit))
        c = cost(cand)
        order = np.argsort(c)
        if c[order[0]] < best_cost:
            best_cost, best = float(c[order[0]]), cand[order[0]].copy()
        top = cand[order[:elites]]
        mean, std = top.mean(0), np.maximum(top.std(0, ddof=1), 0.01 * limit)
    return best


class Planner:
    def __init__(self, sim, m, design, idx, sigma):
        self.sim, self.m, self.design, self.idx = sim, m, design, idx
        self.sigma, self.limit = sigma, sim.info["action_limit"]
        self.t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=m.device)

    def plan(self, z, residual, goal, seed):
        d = self.design
        generator = torch.Generator(device=self.m.device).manual_seed(int(seed))
        a = cem(self.m, z, residual, self.t(goal), self.t(self.sigma), self.limit, generator, d["cem_population"],
                d["cem_elites"], d["cem_iterations"])
        return a, a.cpu().numpy().astype(np.float64)

    def distance(self, y, goal):
        return float(np.sqrt(np.mean(((y - goal) / self.sigma) ** 2)))

    def record(self, **r):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()}

    def replan(self, episode, condition, arm, goal_command):
        """Closed loop from the warmed-up state: one decision per step under the condition's drivers."""
        sim, m, base, steps = self.sim, self.m, self.design["seed_base"], self.design["planning_steps"]
        if condition == "none":
            drivers, goal_driver = np.zeros(steps + 2), 0.
        elif condition == "persistent":
            g = np.random.default_rng(np.random.SeedSequence([base, episode, 11])).standard_normal()
            drivers, goal_driver = np.full(steps + 2, g), g
        else:
            drivers, goal_driver = np.random.default_rng(np.random.SeedSequence([base, episode, 12])).standard_normal(
                steps + 2), 0.
        seed = base + episode
        sim("reset", seed)
        sim("behavior_rng", [base, episode, 13])
        warm = []
        for t in range(2):
            warm.append(sim("behavior", t))
            sim("step", warm[-1], drivers[t])
        goal = np.asarray(sim("step", goal_command, goal_driver))[self.idx]
        sim("reset", seed)
        sim("step", warm[0], drivers[0])
        frame_prev = sim("render")
        state = sim("step", warm[1], drivers[1])
        z_prev, a_prev = m.encode(frame_prev), self.t(warm[1])
        start, log = np.asarray(state)[self.idx], {k: [] for k in ("distances", "commands", "residuals",
                                                                    "observed_residuals", "trained_predictions",
                                                                    "outcomes")}
        for t in range(steps):
            z = m.encode(sim("render"))
            last = m.decode(z) - m.decode(m.predict(z_prev, a_prev[None]))[0]
            residual = last if arm == "counterfactual" else torch.zeros_like(last)
            a, command = self.plan(z, residual, goal, base + 7919 * episode + t)
            log["trained_predictions"].append(m.decode(m.predict(z, a[None]))[0].cpu().numpy().tolist())
            y = np.asarray(sim("step", command, drivers[t + 2]))[self.idx]
            log["distances"].append(self.distance(y, goal))
            log["commands"].append(command.tolist())
            log["residuals"].append(residual.cpu().numpy().tolist())
            log["observed_residuals"].append(last.cpu().numpy().tolist())
            log["outcomes"].append(y.tolist())
            z_prev, a_prev = z, a
        return self.record(task="replan", episode=episode, condition=condition, arm=arm, goal=goal, start=start,
                           final_distance=log["distances"][-1], **log,
                           fault_driver=float(goal_driver) if condition == "persistent" else None)

    def retry(self, episode, condition, arm, goal_command):
        """Attempt, observe and retry the same event (same start, same disturbance); the counterfactual arm adds the
        residual of its previous attempt, the trained arm searches again."""
        sim, m, base = self.sim, self.m, self.design["seed_base"]
        drivers = (np.zeros(3) if condition == "none" else
                   np.random.default_rng(np.random.SeedSequence([base, episode, 15])).standard_normal(3))
        seed = base + episode
        sim("reset", seed)
        sim("behavior_rng", [base, episode, 16])
        warm = []
        for t in range(2):
            warm.append(sim("behavior", t))
            sim("step", warm[-1], drivers[t])
        goal = np.asarray(sim("step", goal_command, drivers[2]))[self.idx]

        def replay():
            sim("reset", seed)
            for t in range(2):
                out = sim("step", warm[t], drivers[t])
            return np.asarray(out)[self.idx]
        start = replay()
        z = m.encode(sim("render"))
        residual = torch.zeros(len(self.idx), device=m.device)
        log = {k: [] for k in ("distances", "commands", "residuals", "observed_residuals", "trained_predictions",
                               "outcomes")}
        for k in range(self.design["retry_attempts"]):
            if k:
                np.testing.assert_allclose(replay(), start, rtol=0, atol=1e-8)
            used = residual if arm == "counterfactual" else torch.zeros_like(residual)
            a, command = self.plan(z, used, goal, base + 7919 * episode + 104729 * (k + 1))
            prediction = m.decode(m.predict(z, a[None]))[0]
            y = np.asarray(sim("step", command, drivers[2]))[self.idx]
            z_out = m.encode(sim("render"))
            log["distances"].append(self.distance(y, goal))
            log["commands"].append(command.tolist())
            log["residuals"].append(used.cpu().numpy().tolist())
            log["observed_residuals"].append(residual.cpu().numpy().tolist())
            log["trained_predictions"].append(prediction.cpu().numpy().tolist())
            log["outcomes"].append(y.tolist())
            residual = m.decode(z_out) - prediction
        return self.record(task="retry", episode=episode, condition=condition, arm=arm, goal=goal, start=start,
                           final_distance=log["distances"][-1], **log, event_driver=float(drivers[2]))

    def event(self, episode):
        """One-shot event: reset, two behavior-policy transitions, then one event transition (IID drivers)."""
        sim, base = self.sim, self.design["seed_base"]
        drivers = np.random.default_rng(np.random.SeedSequence([base, episode, 21])).standard_normal(3)
        r = np.random.default_rng(np.random.SeedSequence([base, episode, 22]))
        limit, dim = sim.info["action_limit"], sim.info["action_dim"]
        factual, goal_command = (np.asarray(sim("fix", r.uniform(-limit, limit, dim))) for _ in range(2))
        seed = base + episode
        sim("reset", seed)
        sim("behavior_rng", [base, episode, 23])
        warm = []
        for t in range(2):
            warm.append(np.asarray(sim("behavior", t)))
            sim("step", warm[-1], drivers[t])
        return dict(seed=seed, warm=warm, drivers=drivers, factual=factual, goal_command=goal_command)

    def outcomes(self, ev, pairs):
        return np.asarray(self.sim("outcomes", ev["seed"], [w.tolist() for w in ev["warm"]],
                                   ev["drivers"][:2].tolist(), [(np.asarray(c).tolist(), float(d)) for c, d in pairs]))

    def oneshot(self, episode):
        """Observe one factual transition of the event; choose the command that would have reached the goal."""
        sim, m = self.sim, self.m
        ev = self.event(episode)
        d = ev["drivers"][2]
        goal = self.outcomes(ev, [(ev["goal_command"], d)])[0][self.idx]
        sim("reset", ev["seed"])
        for t in range(2):
            state = sim("step", ev["warm"][t], ev["drivers"][t])
        z = m.encode(sim("render"))
        factual = np.asarray(sim("step", ev["factual"], d))[self.idx]
        residual = m.decode(m.encode(sim("render"))) - m.decode(m.predict(z, self.t(ev["factual"])[None]))[0]
        records = []
        for arm in self.design["arms"]:
            used = residual if arm == "counterfactual" else torch.zeros_like(residual)
            a, command = self.plan(z, used, goal, self.design["seed_base"] + 7919 * episode + 1)
            y = self.outcomes(ev, [(command, d)])[0][self.idx]
            distance = self.distance(y, goal)
            records.append(self.record(task="oneshot", episode=episode, condition="fresh", arm=arm, goal=goal,
                                       start=np.asarray(state)[self.idx], factual_outcome=factual,
                                       distances=[distance], final_distance=distance, commands=[command.tolist()],
                                       residuals=[used.cpu().numpy().tolist()],
                                       trained_predictions=[m.decode(m.predict(z, a[None]))[0].cpu().numpy().tolist()],
                                       outcomes=[y.tolist()], event_driver=float(d)))
        return records


def recorded(path):
    """The records of an interrupted run, its file truncated to the last complete line so that appending resumes it."""
    if not path.exists():
        return []
    text = path.read_text()
    text = text[:text.rfind("\n") + 1]
    path.write_text(text)
    return [json.loads(line) for line in text.splitlines()]


def learned(design_name, name, encoder, seed, device):
    """The learned arms of one dataset, encoder and predictor seed, on episodes [100 seed, 100 seed + 100)."""
    design = io.read_json(registry.CONFIGS / "planning" / f"{design_name}.json")
    cell = design["cells"][name]
    d = registry.dataset(name)
    out = registry.OUT / "planning" / design_name / f"{name}_{encoder}_s{seed}"
    if (out / "run.json").exists():   # written last
        return
    fit = registry.OUT / "fits" / registry.fit_key(dict(dataset=cell["fit"], encoder=encoder, history=1, seed=seed,
                                                        recipe="final")) / "fit.pt"
    m = WorldModel(encoder, fit, registry.readout(d["readouts"], encoder, "state"), device)
    sim = Remote(registry.simulator(name, "population"), sim_command(name))
    p = Planner(sim, m, design, d["coordinates"], sigma_of(name))
    out.mkdir(parents=True, exist_ok=True)
    io.write_json(design, out.parent / "design.json")
    path = out / "episodes.jsonl"
    done = {(r["task"], r["episode"], r["condition"], r["arm"]) for r in recorded(path)}
    tasks = cell.get("tasks", ["oneshot"] if design_name == "oneshot" else ["replan", "retry"])
    first = design["episodes_per_predictor_seed"] * seed
    with path.open("a") as f:
        for episode in range(first, first + design["episodes_per_predictor_seed"]):
            goal_command = sim("fix", np.random.default_rng(np.random.SeedSequence([design["seed_base"], episode, 14]))
                               .uniform(-p.limit, p.limit, sim.info["action_dim"]))
            if "oneshot" in tasks and not all(("oneshot", episode, "fresh", a) in done for a in design["arms"]):
                f.writelines(json.dumps(r) + "\n" for r in p.oneshot(episode)
                             if ("oneshot", episode, "fresh", r["arm"]) not in done)
            for task, conditions in (("replan", design["conditions"]), ("retry", design["retry_conditions"])):
                for condition in conditions if task in tasks else []:
                    for arm in design["arms"]:
                        if (task, episode, condition, arm) not in done:
                            f.write(json.dumps(getattr(p, task)(episode, condition, arm, goal_command)) + "\n")
            f.flush()
    sim.close()
    io.write_json(dict(fit=str(fit), sigma=p.sigma.tolist(), coordinates=[sim.info["names"][i] for i in p.idx]),
                  out / "run.json")


def privileged(name, first, count):
    """The two simulator-based references of the one-shot task on episodes [first, first + count)."""
    design = io.read_json(registry.CONFIGS / "planning" / "oneshot.json")
    d = registry.dataset(name)
    sim = Remote(registry.simulator(name, "population"), sim_command(name))
    p = Planner(sim, None, design, d["coordinates"], sigma_of(name))
    search = design["privileged_search"].get(name, design["privileged_search"]["default"])
    nodes, weights = np.polynomial.hermite.hermgauss(design["quadrature_nodes"])
    drivers_q, weights_q = np.sqrt(2) * nodes, weights / np.sqrt(np.pi)
    out = registry.OUT / "planning" / "oneshot" / f"{name}_privileged_e{first}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.jsonl"
    done = {(r["episode"], r["arm"]) for r in recorded(path)}
    with path.open("a") as f:
        for episode in range(first, first + count):
            ev = p.event(episode)
            g = ev["drivers"][2]
            goal = p.outcomes(ev, [(ev["goal_command"], g)])[0][p.idx]
            dist = lambda y: np.sqrt(np.mean(((np.asarray(y)[..., p.idx] - goal) / p.sigma) ** 2, -1))
            costs = dict(oracle_true_disturbance=(lambda c: dist(p.outcomes(ev, [(x, g) for x in c])) ** 2, 31),
                         oracle_no_outcome=(lambda c: (dist(p.outcomes(ev, [(x, q) for x in c for q in drivers_q])
                                                            .reshape(len(c), len(drivers_q), -1)) ** 2 * weights_q).sum(-1), 32))
            for arm, (cost, tag) in costs.items():
                if (episode, arm) in done:
                    continue
                rng = np.random.default_rng(np.random.SeedSequence([design["seed_base"], episode, tag]))
                command = cem_numpy(cost, sim.info["action_dim"], p.limit, rng, **search)
                y = p.outcomes(ev, [(command, g)])[0]
                f.write(json.dumps(p.record(task="oneshot", episode=episode, condition="fresh", arm=arm, goal=goal,
                                            distances=[float(dist(y))], final_distance=float(dist(y)),
                                            commands=[command.tolist()], outcomes=[np.asarray(y)[p.idx].tolist()],
                                            event_driver=float(g))) + "\n")
                f.flush()
    sim.close()


def items(design_name):
    design = io.read_json(registry.CONFIGS / "planning" / f"{design_name}.json")
    out = [(f"{c} {e} s{s}", ("learned", c, e, s)) for c in design["cells"] for e in ("mae_cls", "dinov2s_cls")
           for s in design["predictor_seeds"]]
    if design_name == "oneshot":
        for c in design["cells"]:
            n = design["privileged_episodes"].get(c, design["privileged_episodes"]["default"])
            chunk = 5 if c == "passwater" else 10
            out += [(f"{c} privileged {i}", ("privileged", c, i, min(chunk, n - i))) for i in range(0, n, chunk)]
    return out


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("design", choices=["replan", "oneshot"])
    a = p.parse_args()
    registry.run(a, items(a.design), lambda it: learned(a.design, *it[1:], a.device) if it[0] == "learned"
                 else privileged(*it[1:]))
