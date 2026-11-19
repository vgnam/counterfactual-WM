"""The paper's datasets and predictor runs, and where every stage writes its outputs.

``experiments/configs/datasets.yaml`` lists each dataset: a simulator configuration whose factual collection trains
the predictors and readouts, and whose counterfactual evaluation population scores them.
``experiments/configs/runs.yaml`` lists the predictor fits of every paper tag. Outputs go under ``$CWM_OUTPUTS``
(default ``outputs/``):

    data/<dataset>/{rollouts.npz, frames.npy}             factual collection           (stage 2)
    data/<dataset>/features/<encoder>.pt                  its frozen features          (stage 2)
    data/<dataset>/population/{branches.npz, frames.npy}  evaluation population        (stage 2)
    data/<dataset>/population/features/<encoder>.pt
    readouts/<dataset>/<encoder>/<role>/readout.pt        physical readouts            (stage 3)
    fits/<fit>/fit.pt                                     predictors                   (stage 3)
    qualification/<dataset>/<encoder>.json                the four gates               (stage 4)
    scores/<group>/{decoded.npz, fits.json}               counterfactual decoding      (stage 4)
    summaries/<tag>.json                                  the paper's numbers          (stage 4)
    screens/<cohort>/{branches.npz, results.json}         simulator-only cohorts       (stage 2)
    screens/{physical,dial,pendulum}.json                 simulator-only statistics    (stage 4)
    planning/<design>/{design.json, <run>/episodes.jsonl} closed-loop planning         (stage 4)
    boat/...                                              boat teaser and field study  (stages 2-4)
    corpora/..., appendix/conditional_mean/              App. I corpora and checks    (stages 2-4)
    paper/{tables,numbers}/                               generated tables and numbers (stage 5)
"""
import copy
import functools
import itertools
import json
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "experiments" / "configs"
OUT = Path(os.environ.get("CWM_OUTPUTS", REPO / "outputs"))


@functools.lru_cache(maxsize=None)
def _parse(name):
    return yaml.safe_load((CONFIGS / name).read_text())


def config(name):
    """A parsed YAML file of experiments/configs (a fresh copy: the files are parsed once per process)."""
    return copy.deepcopy(_parse(name))


def datasets():
    return config("datasets.yaml")


def dataset(name):
    d = dict(datasets()[name], name=name)
    d.setdefault("population", name)      # evaluated on its own population unless it names another dataset's
    d.setdefault("readouts", name)        # decoded with its own readouts unless it names another dataset's
    return d


def simulator(name, part="collection"):
    """The simulator configuration of a dataset's ``collection`` or ``population`` (the shared design of
    experiments/configs/sims/<name>.json plus that part's seed, parents and draws), or of a screen cohort
    (sims/screens/<name>.json)."""
    path = CONFIGS / "sims" / f"{name}.json"
    if part == "screen":
        return json.loads((CONFIGS / "sims" / "screens" / f"{name}.json").read_text())
    spec = json.loads(path.read_text())
    sampling = spec.pop(part)
    spec.pop("collection", None), spec.pop("population", None)
    return dict(spec, name=f"{name}_{part}", **sampling)


def data(name, *parts):
    return OUT / "data" / name / Path(*parts)


def features(name, encoder, population=False):
    return data(name, *(["population"] if population else []), "features", f"{encoder}.pt")


def readout(name, encoder, role):
    return OUT / "readouts" / name / encoder / role / "readout.pt"


def fit_key(fit):
    """``<dataset>_<encoder>_h<history>_s<seed>[_n<limit>][_<recipe>]``; the final recipe has no suffix."""
    key = f"{fit['dataset']}_{fit['encoder']}_h{fit['history']}_s{fit['seed']}"
    key += f"_n{fit['limit']}" if fit.get("limit") else ""
    return key + (f"_{fit['recipe']}" if fit["recipe"] != "final" else "")


def group_key(fit):
    """Fits that differ only by seed form a group, scored together as one seed ensemble."""
    return fit_key(dict(fit, seed="X")).replace("_sX", "")


def fits(tag):
    """Every fit of a tag: dicts with dataset, encoder, seed, history, limit, recipe and its hyperparameters."""
    spec = config("runs.yaml")
    recipes = dict(spec["recipes"])
    grid = spec["sweep_grid"]
    for anchor_only, wd, width in itertools.product(grid["anchor_only"], grid["weight_decay"], grid["width"]):
        recipes[f"{'anchor' if anchor_only else 'all'}_wd{wd:g}_w{width}"] = dict(
            hidden=[width, width], weight_decay=wd, anchor_only=anchor_only, validation_interval=100)
    out = []
    for block in spec["tags"][tag]:
        b = dict(spec["defaults"], **block)
        names = ([r for r in recipes if r not in spec["recipes"]] if b["recipe"] == "sweep" else
                 b["recipe"] if isinstance(b["recipe"], list) else [b["recipe"]])
        for name, encoder, seed, history, limit, recipe in itertools.product(
                b["datasets"], b["encoders"], b["seeds"], b["histories"], b["limits"], names):
            out.append(dict(dataset=name, encoder=encoder, seed=seed, history=history, limit=limit, recipe=recipe,
                            **recipes[recipe]))
    return [dict(f, key=fit_key(f), group=group_key(f)) for f in out]


def groups(tag):
    """The fit groups of a tag: (group key, its fits sorted by seed)."""
    out = {}
    for f in fits(tag):
        out.setdefault(f["group"], {})[f["key"]] = f
    return [(g, sorted(v.values(), key=lambda f: f["seed"])) for g, v in out.items()]


def best_fit(tag, name):
    """The fit of ``name`` in ``tag`` with the lowest held-out factual loss (the boat fits two weight decays)."""
    keys = [f["key"] for f in fits(tag) if f["dataset"] == name]
    return min(keys, key=lambda k: json.loads((OUT / "fits" / k / "fit.json").read_text())["selected_validation_loss"])


def tags():
    return list(config("runs.yaml")["tags"])


def parser(doc):
    """Argument parser shared by the stage scripts: ``--list`` prints the work items, ``--index I`` runs one."""
    import argparse
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="print the work items, one per line")
    p.add_argument("--index", type=int, help="run only item INDEX (e.g. one SLURM array task)")
    p.add_argument("--device", default="cuda")
    return p


def run(args, items, work):
    """Run ``work(item)`` for the selected items; items are (name, value) pairs."""
    if args.list:
        print("\n".join(name for name, _ in items))
        return
    if args.index is not None and not 0 <= args.index < len(items):
        raise SystemExit(f"--index must be in 0..{len(items) - 1}")
    for name, item in items if args.index is None else [items[args.index]]:
        work(item)
        print("done", name, flush=True)
