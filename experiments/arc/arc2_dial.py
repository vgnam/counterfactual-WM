"""ARC 2.0 on the HandReach gain dial. See experiments/arc/README.md."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from cwm import arc, arc2, io, metrics, registry

OUT = registry.OUT / "arc" / "gain_dial"
LIMIT = .45  # randomized wrist commands, before actuator gain


def read_factual(root):
    """Reject branched data and read only the logged wrist episode."""
    with np.load(root / "factual.npz") as data:
        y = data["truth"]
        if y.shape[1:3] != (1, 1):
            raise ValueError("factual.npz must contain one draw and one action")
        s = np.concatenate((data["states"][..., :2], y[:, 0, :, :2]), 1)
        a = data["actions"][..., :2]
    if s.shape != (len(a), a.shape[1] + 1, 2) or np.max(np.abs(a)) > LIMIT + 1e-6:
        raise ValueError("expected the gain-dial wrist protocol")
    return s, a


def program_effect(model, states, actions, observed, alternatives):
    """Match the one-transition ARC protocol. The context belongs to the proxy."""
    predictions = []
    for s, a, y, other in zip(states, actions, observed, alternatives):
        eps, _ = arc.abduce(model, s[None], a[None], y[None])
        predictions.append(model.g(s, other, eps) - model.g(s, a, eps))
    return np.stack(predictions)


def select(root, *, fit=512, queries=16, seed=0, penalty=2.5, method="iv", rank=1, programs=False):
    """Fit and rank from factual.npz alone. The split preserves the prompt examples in training."""
    states, actions = read_factual(root)
    if not 1 <= fit <= len(states) - 2 or queries < 1:
        raise ValueError("need a training split, two validation episodes and at least one query")
    train_s, train_a = states[:fit], actions[:fit]
    s, a = states[fit:], actions[fit:]
    model = arc2.RandomResponse.fit(train_s, train_a, LIMIT, method)
    rng = np.random.default_rng(seed)
    other = rng.uniform(-LIMIT, LIMIT, (len(s), queries, 2))
    proxy = model.proxy(s, a, other)
    covariance = arc2.positive_part(model.second)
    values, vectors = np.linalg.eigh(covariance)
    priors = dict(nominal=None, diagonal=np.diag(model.second.diagonal().clip(0)), full=covariance,
                  rank_one=values[-1] * np.outer(vectors[:, -1], vectors[:, -1]))
    failures = {}
    try:
        bridge = arc2.temporal_coupling(model.lag_one, model.lag_two, rank)
        priors["temporal"] = arc2.positive_part(bridge)
    except ValueError as error:
        failures["temporal"] = str(error)
    predictors = {key: partial(model.effect, prior=p) for key, p in priors.items()}
    held = {}
    if programs:
        if __package__:
            from . import llm
        else:
            import llm
        if fit < llm.SHOWN:
            raise ValueError("training must include every episode shown in the prompt")
        files = sorted(f for pattern in ("candidate_*.py", "repair_*.py") for f in (root / "llm").glob(pattern))
        if not files:
            raise FileNotFoundError(f"no written programs in {root / 'llm'}")
        for file in files:
            try:
                candidate = llm.Candidate(file.read_text(encoding="utf-8"), 2, 2)
                _, fitted, _ = llm.fit(candidate, train_s[:, :-1], train_a, train_s[:, 1:])
                error = llm.held_error(fitted, s, a)
                if not np.isfinite(error):
                    raise ValueError("nonfinite factual validation loss")
                held[file.stem] = error
                predictors[file.stem] = partial(program_effect, fitted)
            except Exception as error:  # A failed program is an experimental outcome.
                failures[file.stem] = f"{type(error).__name__}: {error}"[:300]

    effects = {}
    for name, predict in predictors.items():
        try:
            predicted = predict(s[:, -2], a[:, -1], s[:, -1], other)
            if predicted.shape != proxy.shape or not np.isfinite(predicted).all():
                raise ValueError("invalid validation effects")
            effects[name] = predicted
        except Exception as error:
            if name in priors:
                raise
            failures[name] = f"{type(error).__name__}: {error}"[:300]
            held.pop(name, None)
    report = arc2.rank_effects(effects, proxy, "nominal", penalty)
    report.update(cell=root.name, fit=fit, method=method, rank=rank, seed=seed,
                  lag_two_singular_values=np.linalg.svd(model.lag_two, compute_uv=False).tolist(),
                  failures=failures)
    if held:
        # Also compare programs to the original factual-MSE winner in their own pool.
        initial = {k: v for k, v in held.items() if k.startswith("candidate_")}
        incumbent = min(initial or held, key=held.get)
        report["programs"] = arc2.rank_effects({k: effects[k] for k in held}, proxy, incumbent, penalty)
        report["programs"].update(held_mse=held, factual_winner=min(held, key=held.get))
    return report, {k: predictors[k] for k in effects}


def evaluate(root, predictors):
    """Retrospective diagnostics on all alternative outcomes, after selection is written."""
    with np.load(root / "population.npz") as data:
        y = data["truth"][..., :2]
        start, queries = data["states"][:, -1, :2], data["actions"][:, -y.shape[2]:, :2]
        weights = data["parent_bootstrap_weights"]
    repeat = lambda x: np.repeat(x, y.shape[1], axis=0)
    observed = y[:, :, 0].reshape(-1, 2)
    inputs = repeat(start), repeat(queries[:, 0]), observed, repeat(queries[:, 1:])
    results = {}
    for name, predict in predictors.items():
        try:
            effects = predict(*inputs)
            pred = y[:, :, :1].repeat(y.shape[2], axis=2)
            pred[:, :, 1:] += effects.reshape(y[:, :, 1:].shape)
            if not np.isfinite(pred).all():
                raise ValueError("nonfinite counterfactual prediction")
            score = metrics.scores(pred, y, y[:, :, 0], weights)
            results[name] = {key: score[key] for key in ("r2", "ci95", "action_effect_r2")}
        except Exception as error:
            if not name.startswith(("candidate_", "repair_")):
                raise
            results[name] = dict(error=f"{type(error).__name__}: {error}"[:300])
    return results


def run(root, out, score=False, **options):
    report, predictors = select(root, **options)
    io.write_json(report, out / "selection.json")
    print(root.name, "selected", report["selected"], "failures", report["failures"], flush=True)
    if score:
        results = evaluate(root, predictors)
        io.write_json(dict(selection=report, results=results), out / "evaluation.json")
        print("  ", {k: round(v["r2"], 4) if "r2" in v else "failed" for k, v in results.items()}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "score"])
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--cell", nargs="+", default=["g000", "g050", "g100"])
    parser.add_argument("--fit", type=int, default=512)
    parser.add_argument("--queries", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0, help="validation action seed")
    parser.add_argument("--penalty", type=float, default=2.5)
    parser.add_argument("--method", choices=["iv", "ols"], default="iv")
    parser.add_argument("--rank", type=int, default=1, choices=range(1, 7))
    parser.add_argument("--programs", action="store_true", help="also fit trusted gain-dial programs in llm/")
    args = parser.parse_args()
    for cell in args.cell:
        root = args.root / cell
        label = f"{args.method}_r{args.rank}_n{args.fit}_q{args.queries}_s{args.seed}_p{args.penalty:g}"
        run(root, root / "arc2" / (label + ("_programs" if args.programs else "")), score=args.stage == "score",
            fit=args.fit, queries=args.queries, seed=args.seed, penalty=args.penalty,
            method=args.method, rank=args.rank, programs=args.programs)
