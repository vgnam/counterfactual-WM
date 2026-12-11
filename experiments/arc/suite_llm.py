"""ARC programs written by a language model for the ten tasks of experiments/arc/suite.py, from one prompt.

    python experiments/arc/suite_llm.py prompt                        # arc/suite/<task>/g100/llm/prompt.txt
    python experiments/arc/suite_llm.py generate --model gpt-6-luna   # .../llm/candidate_<k>.{txt,py,json}
    python experiments/arc/suite_llm.py score                         # arc/suite/llm_scores.json, and a table

The prompt text is the same for every task and was fixed before any task but HandReach was run. What it must not
give away, and how:

    the task          no name, no simulator, no units. The numbers are shown in a ``View``: state coordinates
                      centred and scaled, action coordinates scaled, both in a random order (the scored ones first),
                      constant coordinates dropped. A reset pose or a joint range cannot be recognised.
    the fault         nothing says what is hidden, how many quantities, how they act or which actions they touch.
    the evaluation    the numbers are 16 of the FIT factual episodes that fit the program. No hidden value, no
                      counterfactual outcome and no episode of the population is shown or used before the final
                      score: a candidate is fitted on the FIT episodes and selected on the other factual ones.
    the repository    a call is one completion (experiments/arc/llm.py): no tool, no file, an empty directory.

A candidate predicts y, the next values of the scored coordinates, from the state and the action of the view; it is
fitted, calibrated and scored there (the score is the same in any such coordinates).
"""
import argparse
import concurrent.futures

import numpy as np

import llm
import suite
import tasks
from cwm import arc, io
from gain_dial import PREFIX, r2

FIT, SHOWN, MOST = 614, 16, 6           # fitting episodes; episodes in the prompt; latents a candidate may declare
PROMPT = '''We need a small world model of a controlled system, written as a Python program.

The system. Its state s has {ds} coordinates and its action a has {da}. The data below are logged episodes: in
each transition the action a is applied in the state s and the system moves to its next state. We record y, the
next values of the first {d} coordinates of the state: y[i] is what s[i] becomes. In every episode, quantities
that we do not observe also affect y. They stay the same during an episode and differ from one episode to the
next. We do not know what they are, how many there are or how they act. The coordinates of s (and y with them)
have been shifted and rescaled, those of a rescaled, and their order is arbitrary. Nothing else is known about
the system.

What the model is for. After watching a transition (s, a, y) of an episode, we ask what y would have been under
another action a' from the same state, in the same episode. We answer y + g(s, a', eps) - g(s, a, eps), where
eps holds the hidden quantities of that episode, estimated from the transitions seen in it.

What to write. One Python code block that defines exactly three names:

    LATENTS = [(name, std), ...]
        The hidden quantities of an episode, at most {most}. eps = 0 is the typical episode; std is your guess of
        the standard deviation of the quantity across episodes.
    PARAMS = {{name: initial value, ...}}
        Constants shared by all episodes; we fit them to the data by least squares, starting from your values.
        A value is a float or a list of floats.
    def g(s, a, eps, p):
        The prediction of y. s has shape (..., {ds}), a has shape (..., {da}), eps has shape (..., len(LATENTS))
        and p is PARAMS with numpy values; return shape (..., {d}). Index coordinates as s[..., i], a[..., i] and
        eps[..., i] so that leading axes broadcast.

Only numpy as np is available; no imports, no other names, no file or network access. Do not multiply a latent by
a fitted constant that only rescales it. Reply with the code block and nothing else; put what you concluded from
the data in comments.

Data. {shown} episodes of {length} transitions each, as  {header}  (the state, the action, y; consecutive rows
of an episode are consecutive transitions).

{table}
'''


class View:
    """The coordinates in which a task is shown and its programs run: see the module docstring. ``data`` maps a set
    of suite.py into them (the scored coordinates become the first d of the state)."""

    def __init__(self, factual, seed):
        s, a, _ = suite.episodes(factual)
        s, a, rng, scored = s[:FIT], a[:FIT], np.random.default_rng(seed), factual["scored"]
        moving = lambda x: np.where(x.std((0, 1)) > 1e-6 * (1 + np.abs(x).mean((0, 1))))[0]
        self.states = np.r_[rng.permutation(scored), rng.permutation(np.setdiff1d(moving(s), scored))]
        self.actions, self.d = rng.permutation(moving(a)), len(scored)
        self.centre, self.spread = s[..., self.states].mean((0, 1)), s[..., self.states].std((0, 1))
        self.unit = a[..., self.actions].std((0, 1))
        shown = [list(scored).index(c) for c in self.states[:self.d]]
        self.scale = suite.scale(factual)[shown] / self.spread[:self.d]   # the spread of a scored change, here

    def data(self, raw):
        state = lambda x: (x[..., self.states] - self.centre) / self.spread
        return dict(states=state(raw["states"]), actions=raw["actions"][..., self.actions] / self.unit,
                    truth=state(raw["truth"])[..., :self.d], scored=np.arange(self.d),
                    parent_bootstrap_weights=raw["parent_bootstrap_weights"])


def view(task, factual):
    return View(factual, np.random.SeedSequence([20261211, sorted(tasks.TASKS).index(task)]))


def prompt(s, a, y):
    """PROMPT for episodes ``s`` (E, T, ds), ``a`` (E, T, da), ``y`` (E, T, d) of any system: nothing but the
    numbers differs."""
    row = lambda x: " ".join(f"{v: .3f}" for v in x)
    names = lambda letter, n: " ".join(f"{letter}{i}" for i in range(n))
    shown, length, da = a[:SHOWN].shape
    table = "\n\n".join(f"episode {e}\n" + "\n".join(
        f"{row(s[e, t])} | {row(a[e, t])} | {row(y[e, t])}" for t in range(length)) for e in range(shown))
    return PROMPT.format(ds=s.shape[-1], da=da, d=y.shape[-1], most=MOST, shown=shown, length=length, table=table,
                         header=f"{names('s', s.shape[-1])} | {names('a', da)} | {names('y', y.shape[-1])}")


def episodes(data):
    """Of a set in the view: states (E, PREFIX + 1, ds), actions (E, PREFIX + 1, da) and y (E, PREFIX + 1, d) of
    its factual episodes."""
    y = np.concatenate((data["states"][:, 1:, :data["truth"].shape[-1]], data["truth"][:, 0, :1]), 1)
    return data["states"], data["actions"][:, :PREFIX + 1], y


def held_error(model, s, a, y, scale):
    """Mean squared error on the last transition of held-out episodes, the latents abduced from those before."""
    errors = []
    for e in range(len(s)):
        eps, _ = arc.abduce(model, s[e, :PREFIX], a[e, :PREFIX], y[e, :PREFIX])
        errors.append(np.square((model.g(s[e, PREFIX], a[e, PREFIX], eps) - y[e, PREFIX]) / scale).sum())
    return float(np.mean(errors))


def evaluate(name, source, factual, population, scale):
    record = dict(name=name)
    try:
        s, a, y = episodes(factual)
        candidate = llm.Candidate(source, s.shape[-1], a.shape[-1], d=y.shape[-1])
        with np.errstate(all="ignore"):
            _, model, fitted = llm.fit(candidate, s[:FIT], a[:FIT], y[:FIT])
            record.update(latents=[[x.name, x.std] for x in candidate.latents], fitted=fitted,
                          broadcasts=bool(candidate.broadcasts), imports_numpy=candidate.imports_numpy,
                          held_mse=held_error(model, s[FIT:], a[FIT:], y[FIT:], scale))
            if not np.isfinite(record["held_mse"]):
                raise FloatingPointError("the held-out error is not finite")
            change = lambda x: (x - population["states"][:, PREFIX, :len(scale)][:, None, None]) / scale
            truth, w = change(population["truth"]), population["parent_bootstrap_weights"]
            record["one_transition"] = r2(change(suite.predict(model, population, truth.shape[1], 0)), truth, w)
            for k in (0, PREFIX):
                record[f"episode/{k}"] = r2(change(suite.predict(model, population, 1, k)), truth, w, True)
    except Exception as error:      # a candidate is text from a language model: one that fails is a result
        record["error"] = f"{type(error).__name__}: {error}"[:300]
    return record


def score(roots):
    records = []
    for root in roots:
        files = sorted((root / "llm").glob("candidate_*.py"))
        if not files or not (root / "population.npz").exists():
            continue
        factual = dict(np.load(root / "factual.npz"))
        shown = view(root.parent.name, factual)
        factual, population = shown.data(factual), shown.data(dict(np.load(root / "population.npz")))
        rows = [evaluate(f.stem, f.read_text(encoding="utf-8"), factual, population, shown.scale) for f in files]
        valid = [r for r in rows if "error" not in r]
        records.append(dict(task=root.parent.name, cell=root.name, candidates=rows,
                            selected=min(valid, key=lambda r: r["held_mse"])["name"] if valid else None))
        print("scored", root.parent.name, root.name, flush=True)
    io.write_json(records, suite.OUT / "llm_scores.json")
    show = lambda v: f"{100 * v['r2']:6.1f} [{100 * v['ci95'][0]:6.1f}, {100 * v['ci95'][1]:6.1f}]"
    for r in records:
        print(f"\n{r['task']} {r['cell']}   selected {r['selected']}")
        for c in r["candidates"]:
            if "error" in c:
                print(f"  {c['name']:12s} failed: {c['error'][:100]}")
                continue
            print(f"  {c['name']:12s} latents {len(c['latents'])}  held mse {c['held_mse']:.2e}  one transition "
                  f"{show(c['one_transition'])}  episode/0 {show(c['episode/0'])}  "
                  f"episode/{PREFIX} {show(c[f'episode/{PREFIX}'])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prompt", "generate", "score"])
    p.add_argument("--task", nargs="+", choices=sorted(tasks.TASKS), default=sorted(tasks.TASKS))
    p.add_argument("--cell", default="g100", help="the cells of each task, as a pattern (g* for every gain)")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--effort", default="high")
    p.add_argument("-k", type=int, default=4, help="candidates per cell, one call each")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    roots = [root for task in args.task for root in sorted((suite.OUT / task).glob(args.cell))]
    if args.stage == "score":
        score(roots)
    elif args.stage == "prompt":
        for root in roots:
            factual = dict(np.load(root / "factual.npz"))
            s, a, y = episodes(view(root.parent.name, factual).data(factual))
            (root / "llm").mkdir(exist_ok=True)
            (root / "llm" / "prompt.txt").write_text(prompt(s, a, y), encoding="utf-8")
            print("wrote", root / "llm" / "prompt.txt", flush=True)
    else:
        jobs = [(root / "llm" / "prompt.txt", root / "llm" / f"candidate_{k}") for root in roots
                for k in range(args.k) if (root / "llm" / "prompt.txt").exists()]
        jobs = [(text, out) for text, out in jobs if not out.with_suffix(".py").exists()]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(llm.call, text.read_text(encoding="utf-8"), out, args.model, args.effort): out
                       for text, out in jobs}
            for future in concurrent.futures.as_completed(futures):
                print(futures[future], future.result(), flush=True)
