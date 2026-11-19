"""Counterfactual evaluation of fitted predictors on a population of counterfactual queries.

A population (``cwm.sims.population``) holds, for N parents, three observed frames (two past transitions), the
executed and k-1 alternative actions, E disturbance draws, and the simulated outcome of every action under every
draw: ``truth`` (N, E, k, coordinates), plus the frames of all of them. ``features`` are the frozen embeddings of
those frames, (N, E, 3 + k, d): the three observed frames, then the outcome of each action.

``score`` decodes, for every seed of one predictor configuration, the arms of the paper: the predictor alone
(``deterministic``), residual transport in feature space (``residual``), the observed outcome (``factual``), and
the seed ensemble. ``qualify`` checks the four gates of a (benchmark, encoder) pair. ``summarize`` turns a scored
group into the paper's numbers.
"""
from pathlib import Path

import numpy as np
import torch

from cwm import io, metrics, predictor, readout
from cwm.counterfactual import residual_transport


def load_population(root):
    root = Path(root)
    return dict(np.load(root / "branches.npz")), io.read_json(root / "results.json")


def _features(path, branches):
    z = io.load(path)["z"].float()
    n, k = branches["actions"].shape[:2]
    return z.reshape(n, -1, 3 + k, z.shape[-1])


def score(out, fits, population, features, readouts, device="cuda"):
    """Decode every arm for each fit of ``fits`` (seeds of one configuration) with each readout of ``readouts``,
    {name: (readout path, kept readout outputs, the matching population coordinates)}; write ``out/decoded.npz``
    and ``out/fits.json``."""
    out = Path(out)
    branches, _ = load_population(population)
    z = _features(features, branches)
    n, e, _, d = z.shape
    k = branches["actions"].shape[1]
    commands = np.concatenate((branches["past_actions"], branches["actions"][:, :1]), 1)
    expand = lambda a: torch.from_numpy(a)[:, None].expand(n, e, *a.shape[1:]).reshape(n * e, *a.shape[1:])
    observed = z[:, :, 3]
    heads = {name: (io.load(path), outputs) for name, (path, outputs, _) in readouts.items()}
    decode = lambda head, x: readout.predict(head[0], x)[..., head[1]]
    arrays, total, records = {}, 0, []
    for fit_path in fits:
        fit = io.load(fit_path)
        predicted = predictor.predict(fit, z[:, :, :3].reshape(n * e, 3, d), expand(commands),
                                      expand(branches["actions"]), device).reshape(n, e, k, d)
        total = total + predicted
        for name, head in heads.items():
            arrays.setdefault(f"{name}/deterministic", []).append(decode(head, predicted))
            arrays.setdefault(f"{name}/residual", []).append(decode(head, residual_transport(observed, predicted)))
        records.append(dict(fit=str(fit_path), **fit["meta"]))
    ensemble = total / len(fits)
    for name, head in heads.items():
        arrays[f"{name}/factual"] = decode(head, observed)
        arrays[f"{name}/ensemble"] = decode(head, ensemble)
        arrays[f"{name}/ensemble_residual"] = decode(head, residual_transport(observed, ensemble))
    out.mkdir(parents=True, exist_ok=True)
    io.savez(out / "decoded.npz", **{k: np.stack(v) if isinstance(v, list) else v for k, v in arrays.items()})
    io.write_json(dict(readouts={k: [str(p), list(o), list(c)] for k, (p, o, c) in readouts.items()},
                       fits=records), out / "fits.json")


def qualify(out, population, features, coordinates, state_readout, epsilon_readout):
    """The four gates (``cwm.metrics.gates``) for each benchmark coordinate, on the population itself."""
    branches, description = load_population(population)
    z = _features(features, branches)
    n, e = z.shape[:2]
    w, truth = branches["parent_bootstrap_weights"], branches["truth"][..., coordinates]
    state, epsilon = io.load(state_readout), io.load(epsilon_readout)
    decoded = readout.predict(state, z[:, :, 3])
    action = torch.from_numpy(branches["actions"][:, 0]).float()[:, None].expand(n, e, -1)
    inferred = readout.predict(epsilon, torch.cat((z[:, :, 2], action, z[:, :, 3]), -1))
    eps_r2, eps_ci = metrics.factual_r2(inferred, branches["epsilon"][..., None], w)
    report = dict(epsilon=dict(held_r2=epsilon["result"]["held_r2"], population_r2=eps_r2, population_ci95=eps_ci),
                  coordinates=[])
    for j, c in enumerate(coordinates):
        y = truth[..., j:j + 1]
        copy = np.broadcast_to(y[:, :, :1], y.shape)
        decoded_copy = np.broadcast_to(decoded[:, :, None, j:j + 1], y.shape)
        true_copy, image_copy = metrics.scores(copy, y, y[:, :, 0], w), metrics.scores(decoded_copy, y, y[:, :, 0], w)
        r2, ci = metrics.factual_r2(decoded[..., j:j + 1], y[:, :, 0], w)
        held = state["result"]["held_r2"][j]
        report["coordinates"].append(dict(
            index=c, name=description["coordinates"][c], held_r2=held, population_r2=r2, population_ci95=ci,
            oracle_r2=true_copy["oracle_r2"], oracle_ci95=true_copy["oracle_ci95"],
            true_copy_ci95=true_copy["ci95"], image_copy_ci95=image_copy["ci95"],
            **metrics.gates([held, r2], [*epsilon["result"]["held_r2"], eps_r2], [true_copy["oracle_ci95"][1]],
                            [true_copy["ci95"][1], image_copy["ci95"][1]])))
    report["qualified"] = all(c["qualified"] for c in report["coordinates"])
    io.write_json(report, out)
    return report


def summarize(scored, population, qualification=None):
    """The paper's numbers for one scored group, R^2 with seed x whole-parent intervals of every arm:
    ``readout`` and ``feature`` (the counterfactual world model with readout or feature-space transport),
    ``predictor`` (the trained predictor alone), ``copy`` (the observed outcome for every query), ``shuffled`` (the
    outcome of another disturbance draw), their seed ensembles, ``oracle`` (the oracle predictor without the outcome)
    and ``ideal`` (readout transport with exact within-parent means) with the interaction ratio ``rho``."""
    scored = Path(scored)
    info, arrays = io.read_json(scored / "fits.json"), dict(np.load(scored / "decoded.npz"))
    branches, _ = load_population(population)
    w = branches["parent_bootstrap_weights"]
    record = dict(seeds=[f["seed"] for f in info["fits"]], held_mse=[f["held_mse"] for f in info["fits"]],
                  selected_steps=[f["selected_step"] for f in info["fits"]],
                  fit_episodes=info["fits"][0]["fit_episodes"], groups={})
    for name in sorted({k.split("/")[0] for k in arrays}):
        a = {k.split("/")[1]: v for k, v in arrays.items() if k.startswith(name + "/")}
        y = branches["truth"][..., info["readouts"][name][2]]
        factual = a["factual"][:, :, None]
        arms = dict(readout=[residual_transport(a["factual"], p) for p in a["deterministic"]],
                    feature=list(a["residual"]), predictor=list(a["deterministic"]),
                    copy=[np.broadcast_to(factual, a["deterministic"][0].shape)],
                    shuffled=[np.roll(p, 1, axis=1) for p in a["residual"]],
                    readout_ensemble=[residual_transport(a["factual"], a["ensemble"])],
                    feature_ensemble=[a["ensemble_residual"]], predictor_ensemble=[a["ensemble"]])
        result = {k: metrics.seed_parent(v, y, w) for k, v in arms.items()}
        gain = result["feature"]["bootstrap"] - result["predictor"]["bootstrap"]
        group = {k: {f: v[f] for f in ("r2", "ci95", "per_seed_r2")} for k, v in result.items()}
        group["feature"]["gain_vs_predictor_95"] = np.quantile(gain, [.025, .975]).tolist()
        yq = y[:, :, 1:]
        group["oracle"] = dict(r2=float(1 - np.mean(yq.var(1, ddof=1).sum(-1)) /
                                        np.mean(np.sum((yq - yq.mean((0, 1, 2))) ** 2, -1))))
        rho = metrics.interaction(y, w)
        group["ideal"] = dict(r2=rho["ideal_r2"], ci95=rho["ideal_ci95"], rho=rho["rho"])
        group["action_effect_r2"] = float(np.mean([metrics.scores(p, y, y[:, :, 0], w)["action_effect_r2"]
                                                   for p in a["residual"]]))
        record["groups"][name] = group
    if qualification is not None:
        q = io.read_json(qualification)
        record["qualified"], record["epsilon_recovery"] = q["qualified"], q["epsilon"]["population_r2"]
    return record
