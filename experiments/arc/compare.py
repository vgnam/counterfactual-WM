"""World models on the gain-fault dial, each alone, with the paper's residual transport and with ARC on top.

    python experiments/arc/gain_dial.py simulate --gain 1 && python experiments/arc/gain_dial.py render --gain 1
    python experiments/arc/compare.py fit --model paper --gain 1 --history 1  # g100/worlds/paper_h1/fit.pt
    python experiments/arc/compare.py score                                   # arc/gain_dial/compare.json, a table

A world model mu (experiments/arc/models) is fitted on the factual ``corpus`` set and read out to the wrist angles.
Every arm answers, in those coordinates, what the scored transition would have given under three other actions:

    predictor        mu(a'): the world model alone, without the observed outcome
    cwm              y + mu(a') - mu(a): the paper's residual transport, y the wrist angles read from the outcome
    shuffled         the same with the outcome of another draw of the disturbance (the paper's control)
    arc/P/K          y + mu(a') - mu(a) + h(a', eps) - h(a, eps): h = g(., eps) - g(., 0) is what the program P adds
                     to its own nominal dynamics, and eps is abduced (cwm.arc) from the residuals that mu leaves on
                     the scored transition and on K prefix transitions; its prior and noise are calibrated on the
                     residuals of the ``factual`` set. P is ``hand`` (gain_dial.py) or ``llm`` (the program selected
                     by llm.py).

The references need no world model: ``copy`` (y for every action), ``oracle`` (the mean outcome over draws, the best
answer without the outcome), ``ideal`` (residual transport with exact means) and ``arc_states/K`` (ARC with the
hand-written program on the true wrist states, as in gain_dial.py). ``one_transition`` scores every draw, a fresh
disturbance that no prefix carries; ``episode`` scores draw 0, the disturbance of the prefix.
"""
import argparse
import importlib

import numpy as np

import gain_dial
import llm
from cwm import arc, io, metrics
from gain_dial import OUT, PREFIX, WRIST
from models import Set, chunked

# name: module of experiments/arc/models, its settings, the history it is fitted with unless --history is given
MODELS = dict(state=("paper", dict(encoder=None), 1), paper=("paper", dict(encoder="dinov2s_cls"), 1),
              dinowm=("dinowm", {}, 3), adapt=("adapt", {}, PREFIX + 1), picr=("picr", {}, PREFIX + 1))
CONTEXTS = (0, 1, 2, 4)                 # prefix transitions that ARC abduces from, besides the scored one


def programs(root, factual):
    """The programs that ARC can add to a world model: name -> (g(s, a, eps), latents), constants already fitted."""
    declared, _, _ = gain_dial.models(factual)
    found = dict(hand=(declared.g, declared.latents))
    scores = OUT / "llm_scores.json"
    record = next((r for r in io.read_json(scores) if f"g{round(100 * r['gain_fraction']):03d}" == root.name),
                  None) if scores.exists() else None
    if record and record["selected"]:
        chosen = next(c for c in record["candidates"] if c["name"] == record["selected"])
        candidate = llm.Candidate((root / "llm" / f"{chosen['name']}.py").read_text(encoding="utf-8"), 2, 2)
        theta = np.concatenate([np.ravel(chosen["fitted"][k]) for k in candidate.shapes] or [np.zeros(0)])
        found["llm"] = (candidate.g(theta), candidate.latents)
    return found


def traces(world, data, draws):
    """What a world model says on a set: S (N, PREFIX + 1, 2), the wrist angles it reads along the prefix; M (N,
    PREFIX, 2), those it predicted for each next prefix state; P (N, queries, 2), those it predicts after the
    scored transition for each query; Y (N, draws, 2), those it reads from the outcome of the executed action."""
    rows, h = np.arange(len(data)), min(world.history, PREFIX + 1)
    obs = data.observations(world.inputs, rows)
    s, m = world.trace(obs, data.actions[:, :PREFIX])
    p = chunked(world.predict, world.batch, obs[:, -h:], data.actions[:, :PREFIX][:, obs.shape[1] - h:],
                data.actions[:, PREFIX:])
    y = np.stack([chunked(world.read, world.batch, data.observations(world.inputs, rows, e)[:, -h:],
                          data.actions[:, :PREFIX + 1][:, -(h - 1):] if h > 1 else data.actions[:, :0])
                  for e in range(draws)], 1)
    return s, m, p, y


def added(program, s, m, p, y, actions, context, calibration):
    """h(a', eps) - h(a, eps) (N, draws, queries, 2) for the program's latents abduced from the residuals of the
    world model on the scored transition and on ``context`` prefix transitions; ``calibration`` holds (states,
    actions, residuals) of factual episodes, which set the prior of the latents and the noise."""
    g, latents = program
    zero = np.zeros(len(latents))
    model = arc.calibrate(arc.Model(lambda x, a, eps: g(x, a, eps) - g(x, a, zero), latents), *calibration)
    out, first = np.zeros((*y.shape[:2], p.shape[1], y.shape[-1])), PREFIX - context
    for i, e in np.ndindex(*y.shape[:2]):
        residual = np.r_[s[i, first + 1:] - m[i, first:], y[i, e:e + 1] - p[i, :1]]
        eps, _ = arc.abduce(model, s[i, first:], actions[i, first:PREFIX + 1], residual)
        out[i, e] = model.g(s[i, PREFIX], actions[i, PREFIX:], eps) - model.g(s[i, PREFIX], actions[i, PREFIX], eps)
    return out


def arms(world, population, factual, found):
    """The scored arms of one world model: column -> arm -> counterfactual R^2 with its interval."""
    truth, w = population.truth, population.weights
    draws, wrist = truth.shape[1], population.actions[..., WRIST].astype(np.float64)
    s, m, p, y = traces(world, population, draws)
    fs, fm, fp, fy = traces(world, factual, 1)
    states, predicted = np.concatenate((fs, fy), 1), np.concatenate((fm, fp), 1)   # the factual episodes, as read
    calibration = (states[:, :-1], factual.actions[:, :PREFIX + 1, WRIST].astype(np.float64),
                   states[:, 1:] - predicted)
    transport = y[:, :, None] + p[:, None] - p[:, None, :1]
    other = np.roll(y, 1, axis=1)[:, :, None] + p[:, None] - p[:, None, :1]
    one = dict(predictor=gain_dial.r2(np.broadcast_to(p[:, None], truth.shape), truth, w),
               cwm=gain_dial.r2(transport, truth, w), shuffled=gain_dial.r2(other, truth, w))
    episode = dict(predictor=gain_dial.r2(np.broadcast_to(p[:, None], truth.shape), truth, w, True),
                   cwm=gain_dial.r2(transport, truth, w, True))
    for name, program in found.items():
        one[f"arc/{name}/0"] = gain_dial.r2(transport + added(program, s, m, p, y, wrist, 0, calibration), truth, w)
        for k in CONTEXTS:
            extra = added(program, s, m, p, y[:, :1], wrist, k, calibration)
            episode[f"arc/{name}/{k}"] = gain_dial.r2(transport[:, :1] + extra, truth[:, :1], w, True)
    read = float(np.square(s - population.states).sum(-1).mean() / population.states.var(0).sum(-1).mean())
    return dict(one_transition=one, episode=episode, readout_error=read)


def references(root, population):
    """The arms that need no world model, and ARC on the true wrist states."""
    data = dict(np.load(root / "population.npz"))
    y, w = population.truth, population.weights
    screen, draws = metrics.simulator_only(y, w), y.shape[1]
    _, calibrated, _ = gain_dial.models(dict(np.load(root / "factual.npz")))
    copy = np.broadcast_to(y[:, :, :1], y.shape)
    fresh = np.broadcast_to(y[:, 1:].mean(1, keepdims=True), y.shape)
    one = dict(copy=dict(r2=screen["copy_r2"], ci95=screen["copy_ci95"]),
               oracle=dict(r2=screen["oracle_r2"], ci95=screen["oracle_ci95"]),
               ideal=dict(r2=screen["ideal_r2"], ci95=screen["ideal_ci95"]))
    one["arc_states/0"] = gain_dial.r2(gain_dial.predict(calibrated, data, draws, 0), y, w)
    episode = dict(copy=gain_dial.r2(copy, y, w, True), ideal=gain_dial.r2(copy + fresh - fresh[:, :, :1], y, w, True))
    for k in CONTEXTS:
        episode[f"arc_states/{k}"] = gain_dial.r2(gain_dial.predict(calibrated, data, 1, k), y, w, True)
    return dict(rho=screen["rho"], one_transition=one, episode=episode)


def score(device):
    records = []
    for root in sorted(OUT.glob("g*")):
        population, factual = Set(root, "population"), Set(root, "factual")
        record = dict(gain_fraction=int(root.name[1:]) / 100, references=references(root, population), worlds={})
        found = programs(root, dict(np.load(root / "factual.npz")))
        for folder in sorted((root / "worlds").glob("*")) if (root / "worlds").exists() else []:
            if not (folder / "fit.pt").exists():
                continue
            meta = io.read_json(folder / "fit.json")
            world = importlib.import_module(f"models.{MODELS[folder.name.rsplit('_h', 1)[0]][0]}").load(folder, device)
            record["worlds"][folder.name] = dict(arms(world, population, factual, found), fit=meta)
            print("scored", root.name, folder.name, flush=True)
        records.append(record)
    io.write_json(records, OUT / "compare.json")
    show = lambda v: f"{100 * v['r2']:7.1f} [{100 * v['ci95'][0]:6.1f}, {100 * v['ci95'][1]:6.1f}]"
    for r in records:
        print(f"\ngain fraction {r['gain_fraction']:g}   rho {r['references']['rho']:.3f}")
        for name, block in (("references", r["references"]), *r["worlds"].items()):
            extra = "" if name == "references" else (f"   held mse {block['fit']['held_mse']:.2e}"
                                                    f"   readout error {100 * block['readout_error']:.1f}%")
            print(f"  {name}{extra}")
            for part in ("one_transition", "episode"):
                print(f"    {part}")
                for arm, v in block[part].items():
                    print(f"      {arm:18s} {show(v)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["fit", "score"])
    p.add_argument("--model", choices=sorted(MODELS))
    p.add_argument("--gain", type=float, default=1.)
    p.add_argument("--history", type=int, help="observations of context; the model's own setting if omitted")
    p.add_argument("--steps", type=int, help="training steps; the model's own setting if omitted")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.stage == "score":
        score(a.device)
    else:
        module, settings, history = MODELS[a.model]
        history = a.history or history
        root = OUT / f"g{round(100 * a.gain):03d}"
        out = root / "worlds" / f"{a.model}_h{history}"
        if not (out / "fit.pt").exists():
            settings = dict(settings, **({} if a.steps is None else dict(steps=a.steps)))
            meta = importlib.import_module(f"models.{module}").fit(out, root, history=history, seed=a.seed,
                                                                  device=a.device, **settings)
            print("done", out, "held mse", meta["held_mse"], flush=True)
