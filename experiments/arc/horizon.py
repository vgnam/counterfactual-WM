"""ARC over several transitions on the tasks of experiments/arc/tasks.py: programs that are step functions.

    python experiments/arc/horizon.py simulate --task reacher --set population   # arc/horizon/reacher/g100/
    python experiments/arc/horizon.py simulate --task hopper --fault friction    # arc/horizon/hopper/friction/
    python experiments/arc/horizon.py score --cell "*"                           # arc/horizon/scores.json
    python experiments/arc/horizon.py prompt                                     # g*/llm/<arm>/prompt.txt
    python experiments/arc/horizon.py generate --arm described                   # .../candidate_<k>.py (codex)
    python experiments/arc/horizon.py programs                                   # arc/horizon/llm_scores.json
    python experiments/arc/horizon.py repair                                     # .../repair_prompt.txt
    python experiments/arc/horizon.py generate --round repair                    # .../repair_<k>.py, then programs

The programs of another language model go to a folder of their own, with the same prompts: ``--writer llm_sol
--model gpt-6.2-sol`` on these stages (arc/horizon/llm_sol_scores.json). ``--budget`` is the time a program gets
for the fit of its constants, which the prompt does not state: a program that needs more is a failed one.

An episode is two windows of H transitions under one fault: the context, then the segment that is queried. A
counterfactual asks how the segment would have gone under another sequence of H actions. ``factual`` holds episodes
and ``population`` holds, per parent, the segment under 4 action sequences and under several draws of the fault
(draw 0 is the fault of the context); ``corpus`` is a larger factual set for the learned world models of
horizon_worlds.py.

A program is a step function, the state after one transition, with latents that are fixed in an episode. Its
constants are fitted on single transitions of the first FIT factual episodes, alternated with the abduction of
every episode's latents; the round that predicts the segments of the other episodes best, from their contexts,
is kept. For cwm.arc a window is one transition: the program is rolled out over it on its own output, and
its outcome is the change of the scored coordinates after every step, each divided by the spread of its
one-transition change. Three kinds of program:

    linear       no mechanics: s' = s + W [1, s, u], u = a (1 + gain) + offset on each faulty axis, which it is told
    described    written by a language model from the description of the environment (tasks.describe)
    anonymous    written by a language model from numbers alone: coordinates shifted, rescaled and shuffled

Neither prompt says anything about the fault, and both show the same 8 factual episodes. ``repair`` is the Correct
step: the program that predicts held-out factual segments best gets its own record back (its fitted constants, its
errors, and whether what it leaves out is constant in an episode or follows the actions of the episode, the
question of cwm.arc.gate), computed on factual episodes only, and is written again. Arms, as counterfactual
R^2 after 1, 2, 4 and 8 transitions and over the whole segment: ``copy``, ``ideal`` (residual transport with exact
means over the draws), and per program ``cwm`` (residual transport with the program at zero latents), ``arc``
(latents abduced from the executed segment) and, on draw 0, ``arc_context`` (from the context as well).
"""
import argparse
import concurrent.futures
import time

import numpy as np

import llm
import tasks
from cwm import arc, io, metrics, registry

H = 8                                     # transitions in a window
OUT = registry.OUT / "arc" / "horizon"
SEEDS = dict(factual=3201000000, population=3202000000, corpus=3203000000)
STEPS = dict(cup=8, fetch_reach=2, fetch_push=2, fetch_pick=2, hand_block=2)   # control steps in a transition
HORIZONS = (1, 2, 4, 8)
FIT, SHOWN, MOST = 614, 8, 6              # fitting episodes; episodes in a prompt; latents a program may declare
ARMS = ("described", "anonymous")
BOUND = 1e6                               # a rolled-out state is kept within it
BUDGET = 300                              # seconds a written program gets for the fit of its constants, in all
PROMPT = '''We need a world model of a controlled system, written as a Python program.

The system. {system}

In every episode, quantities that we do not observe also affect how the system moves. They stay the same during
an episode and differ from one episode to the next. We do not know what they are, how many there are or how they
act.

What the model is for. An episode is a sequence of transitions: the action a is applied in the state s and the
system moves to its next state. After watching an episode, we ask how its last {h} transitions would have gone
under other actions from the same state, in the same episode. We run the program over those transitions twice,
with the executed and with the other actions, each time on its own output and with the hidden quantities eps
estimated from the episode, and add the difference of the two runs to the states we observed. The answer is scored
in the coordinates {scored}.

What to write. One Python code block that defines exactly three names:

    LATENTS = [(name, std), ...]
        The hidden quantities of an episode, at most {most}. eps = 0 is the typical episode; std is your guess of
        the standard deviation of the quantity across episodes.
    PARAMS = {{name: initial value, ...}}
        Constants shared by all episodes; we fit them to single transitions of the data by least squares, starting
        from your values. A value is a float or a list of floats.
    def step(s, a, eps, p):
        The state after one transition. s has shape (..., {ds}), a has shape (..., {da}), eps has shape
        (..., len(LATENTS)) and p is PARAMS with numpy values; return shape (..., {ds}). Index coordinates as
        s[..., i], a[..., i] and eps[..., i] so that leading axes broadcast.

Write the mechanics of the system as far as you know them, and leave to PARAMS the constants you are not sure of.
A coordinate you do not model can be returned unchanged. The program runs for {h} transitions on its own output:
it must stay finite. Only numpy as np is available; no imports, no other names, no file or network access. Do not
multiply a latent by a fitted constant that only rescales it. Reply with the code block and nothing else; put what
you concluded in comments.

Data. {shown} episodes of {length} transitions each, as  {header}  (a row is a state and the action applied in
it, the next row is the state that follows; the last row of an episode has no action).

{table}
'''
REPAIR = '''{prompt}
Your program. You answered with the program below. We fitted its constants and estimated eps in every episode, as
described. All the figures that follow come from logged episodes like those above, none from the questions.

```python
{source}
```

{report}

Write the program again, in the same format, so that it does better: use the record to find what the program
leaves out, in particular what differs from one episode to the next. Reply with the code block and nothing else.
'''
ANONYMOUS = ("Its state s has {ds} coordinates and its action a has {da}. The coordinates of s have been shifted "
             "and rescaled, those of a rescaled, and their order is arbitrary. Nothing else is known about the system.")


def rollouts(spec, first, last, draws, actions):
    """The arrays of ``simulate`` for the parents first to last - 1."""
    env = tasks.simulator(spec)
    try:
        width, parents = len(env.reset(spec["seed"])), last - first
        states, truth = np.empty((parents, H + 1, width)), np.empty((parents, draws, actions, H, width))
        context, queries = np.empty((parents, H, env.action_dim)), np.empty((parents, actions, H, env.action_dim))
        eps = np.empty((parents, draws))
        for k, i in enumerate(range(first, last)):
            rng = np.random.default_rng(np.random.SeedSequence([spec["seed"], i]))
            eps[k] = env.epsilon(rng.standard_normal(draws))
            context[k] = env.fix_actions(rng.uniform(-env.action_limit, env.action_limit, context[k].shape))
            queries[k] = env.fix_actions(rng.uniform(-env.action_limit, env.action_limit, queries[k].shape))
            for e in range(draws):
                for j in range(actions):
                    replay = [env.reset(spec["seed"] + i, eps[k, 0])] + [env.step(c, eps[k, 0]) for c in context[k]]
                    truth[k, e, j] = [env.step(c, eps[k, e]) for c in queries[k, j]]
            states[k] = replay
            if (k + 1) % 32 == 0:
                print(spec["name"], "parents", i + 1, "/", last, flush=True)
        return states, context, queries, eps, truth
    finally:
        env.close()


def simulate(spec, parents, draws, actions, workers=1):
    """States (N, H + 1, D) of the context, its commands (N, H, A), the queried sequences (N, actions, H, A) and
    the states (N, draws, actions, H, D) of the segment under each of them and each draw of eps (N, draws). A parent
    depends on the seed and on its number only, so that several processes can share the parents."""
    bounds = np.linspace(0, parents, min(workers, parents) + 1).astype(int)
    jobs = [(spec, int(a), int(b), draws, actions) for a, b in zip(bounds[:-1], bounds[1:])]
    if len(jobs) == 1:
        parts = [rollouts(*jobs[0])]
    else:
        with concurrent.futures.ProcessPoolExecutor(len(jobs)) as pool:
            parts = list(pool.map(rollouts, *zip(*jobs)))
    states, context, queries, eps, truth = (np.concatenate(part) for part in zip(*parts))
    return dict(states=states, context=context, queries=queries, epsilon=eps, truth=truth,
                scored=np.array(spec["scored"]), axes=np.array(spec["axes"], dtype=int),
                gain_fraction=spec["gain_fraction"], mechanism=spec["mechanism"],
                parent_bootstrap_weights=np.random.default_rng(spec["seed"] + 317).multinomial(
                    parents, np.full(parents, 1 / parents), size=512))


def run(task, gain, name, sizes, folder=None, fault=None):
    """A set of a cell: g<gain> for the gain fault, the name of a fault of tasks.FAULTS, or the hidden quantity of
    a task that has its own."""
    cell = folder or tasks.TASKS[task].get("cell") or fault or f"g{round(100 * gain):03d}"
    out = OUT / task / cell / f"{name}.npz"
    if not out.exists():
        size = dict(factual=(sizes["episodes"], 1, 1), population=(sizes["parents"], sizes["draws"], 4),
                    corpus=(sizes["corpus"], 1, 1))[name]
        io.savez(out, **simulate(tasks.spec(task, gain, SEEDS[name], STEPS.get(task), fault), *size,
                                 sizes["processes"]))
        print("done", out, flush=True)


def episodes(data):
    """States (E, 2 H + 1, D) and commands (E, 2 H, A) of the executed episodes of a set."""
    return (np.concatenate((data["states"], data["truth"][:, 0, 0]), 1),
            np.concatenate((data["context"], data["queries"][:, 0]), 1))


def spread(states):
    """The spread of the one-transition change of every state coordinate."""
    return np.diff(states, axis=1).std((0, 1))


def window(step, scored, unit):
    """The program of cwm.arc for a window: from its first state (..., D) and its commands (..., H A), the change of
    the scored coordinates after every transition, (..., H d), in units of ``unit``."""
    def g(s, a, eps):
        a = a.reshape(a.shape[:-1] + (H, -1))
        lead = np.broadcast_shapes(s.shape[:-1], a.shape[:-2])
        a, start = np.broadcast_to(a, lead + a.shape[-2:]), np.array(np.broadcast_to(s, lead + s.shape[-1:]))
        x = start
        out = []
        with np.errstate(all="ignore"):
            for h in range(H):
                x = np.nan_to_num(np.clip(step(x, a[..., h, :], eps), -BOUND, BOUND), nan=BOUND)
                out.append((x[..., scored] - start[..., scored]) / unit)
        return np.concatenate(out, -1)
    return g


def split(states, commands, scored, unit):
    """Episodes as two windows: first states (E, 2, D), commands (E, 2, H A) and outcomes (E, 2, H d)."""
    y = [(states[:, k + 1:k + H + 1, scored] - states[:, k:k + 1, scored]) / unit for k in (0, H)]
    return states[:, [0, H]], commands.reshape(len(commands), 2, -1), np.stack(y, 1).reshape(len(states), 2, -1)


class Linear:
    """The program without mechanics: the change of the state is linear in the state and in the commands. Each
    faulty axis (it is told which they are) has a gain and an offset latent on its command; where the fault is
    not on the commands, each scored coordinate has a latent drift instead, constant in an episode and in units of
    the spread of the coordinate's change."""

    def __init__(self, states, axes, scored=()):
        self.centre, deviation = states.mean((0, 1)), states.std((0, 1))
        self.deviation, self.axes, self.initial = np.where(deviation > 1e-9, deviation, 1.), list(axes), None
        self.drift, self.unit = ([] if self.axes else list(scored)), spread(states)
        self.latents = tuple(arc.Latent(f"{kind}_{i}", coupling, std) for kind, coupling, std in (
            ("gain", "multiplicative_gain", 1.), ("offset", "additive_force", .5)) for i in axes) + tuple(
            arc.Latent(f"drift_{i}", "additive_force", 1.) for i in self.drift)

    def drifted(self, eps):
        """The drift of the state in one transition, (..., D)."""
        out = np.zeros(eps.shape[:-1] + self.unit.shape)
        out[..., self.drift] = eps[..., 2 * len(self.axes):] * self.unit[self.drift]
        return out

    def features(self, s, a, eps):
        u, n = np.array(a, dtype=float), len(self.axes)
        u[..., self.axes] = u[..., self.axes] * (1 + eps[..., :n]) + eps[..., n:2 * n]
        return np.concatenate((np.ones(u.shape[:-1] + (1,)), (s - self.centre) / self.deviation, u), -1)

    def step(self, constants):
        return lambda s, a, eps: s + self.features(s, a, eps) @ constants.T + self.drifted(eps)

    def solve(self, states, commands, eps, constants, unit):
        x = self.features(states[:, :-1], commands, eps)
        x = x.reshape(-1, x.shape[-1])
        change = np.diff(states, axis=1) - self.drifted(eps)
        return np.linalg.lstsq(x, change.reshape(len(x), -1), rcond=None)[0].T


class Written:
    """A program written by a language model: llm.Candidate with the entry ``step``."""

    def __init__(self, source, ds, da):
        self.candidate = llm.Candidate(source, ds, da, d=ds, entry="step")
        self.latents, self.initial, self.spent = self.candidate.latents, self.candidate.initial, 0.

    def step(self, constants):
        """The program on arrays of one leading shape: its latents are repeated along the leading axes."""
        p, program = self.candidate.params(constants), self.candidate.program
        return lambda s, a, eps: program(s, a, np.array(np.broadcast_to(eps, s.shape[:-1] + eps.shape[-1:])), p)

    def params(self, constants):
        return self.candidate.params(constants)

    def solve(self, states, commands, eps, constants, unit):
        from scipy.optimize import least_squares
        keep, start = unit > 0, time.monotonic() - self.spent

        def residual(theta):
            self.spent = time.monotonic() - start
            if self.spent > BUDGET:
                raise TimeoutError(f"the fit of {len(theta)} constants took more than {BUDGET} s")
            with np.errstate(all="ignore"):
                r = self.step(theta)(states[:, :-1], commands, eps) - states[:, 1:]
            return np.nan_to_num(np.clip(r[..., keep] / unit[keep], -1e3, 1e3), nan=1e3).ravel()
        return least_squares(residual, constants, x_scale="jac", max_nfev=40).x if len(constants) else constants


def abduce(model, s, a, y):
    """arc.abduce, or the typical episode where it fails: a singular system, or latents that are not finite."""
    try:
        eps = arc.abduce(model, s, a, y)[0]
    except np.linalg.LinAlgError:
        return np.zeros(len(model.latents))
    return eps if np.isfinite(eps).all() else np.zeros(len(model.latents))


def held_error(model, s, a, y):
    """Mean squared error on the segment of held-out episodes, their latents abduced from the context."""
    errors = []
    for e in range(len(s)):
        eps = abduce(model, s[e, :1], a[e, :1], y[e, :1])
        errors.append(np.square(model.g(s[e, 1], a[e, 1], eps) - y[e, 1]).mean())
    return float(np.mean(errors))


def fit(program, states, commands, scored, unit, rounds=5):
    """The calibrated model of a program and its constants: see the module docstring."""
    moving = spread(states[:FIT])
    moving = np.where(moving > 1e-9 * (1 + np.abs(states).mean((0, 1))), moving, 0.)
    train, held = (split(states[k], commands[k], scored, unit) for k in (slice(FIT), slice(FIT, None)))
    zero, constants, best = np.zeros(len(program.latents)), program.initial, None
    eps = np.zeros((FIT, 1, len(zero)))
    for _ in range(rounds):
        constants = program.solve(states[:FIT], commands[:FIT], eps, constants, moving)
        g = window(program.step(constants), scored, unit)
        noise = np.square(train[2] - g(train[0], train[1], zero)).mean((0, 1))
        model = arc.Model(g, program.latents, noise=np.diag(noise.clip(1e-12)))
        if len(zero):
            model = arc.calibrate(model, *train)
        error = held_error(model, *held)
        if best is None or error < best[0]:
            best = (error, model, constants)
        if not len(zero):
            break
        eps = np.array([abduce(model, *(x[e] for x in train)) for e in range(FIT)])
        eps = (eps - eps.mean(0))[:, None]      # zero is the typical episode: a mean latent belongs to the constants
    return best


def targets(population, scored, unit):
    """Of a population: the first state of the segment (N, D), the queried commands (N, actions, H A) and the
    outcomes (N, draws, actions, H d)."""
    start, queries = population["states"][:, H], population["queries"]
    y = (population["truth"][..., scored] - start[:, None, None, None, scored]) / unit
    return start, queries.reshape(*queries.shape[:2], -1), y.reshape(*y.shape[:3], -1)


def counterfactuals(model, population, scored, unit, draws, context=False):
    """ARC outcomes (N, draws, actions, H d) of every queried sequence, the latents abduced from the executed
    segment and, with ``context`` (it carries the fault of draw 0 only), from the context window as well."""
    start, a, y = targets(population, scored, unit)
    states = population["states"]
    before = ((states[:, 1:, scored] - states[:, :1, scored]) / unit).reshape(len(states), -1)
    commands = population["context"].reshape(len(states), -1)
    out = y[:, :draws, :1].repeat(y.shape[2], 2)
    for i, e in np.ndindex(*out.shape[:2]):
        s, u, v = start[i][None], a[i, :1], y[i, e, :1]
        if context:
            s, u, v = np.stack((states[i, 0], start[i])), np.stack((commands[i], a[i, 0])), np.stack(
                (before[i], y[i, e, 0]))
        eps = abduce(model, s, u, v)
        out[i, e, 1:] = arc.reuse(model, start[i], a[i, 0], y[i, e, 0], a[i, 1:], eps)
    return out


def r2(prediction, truth, weights, draw0=False):
    """Counterfactual R^2 with its whole-parent interval, over every draw or over draw 0 (repeated: the scores need
    two draws per parent)."""
    if draw0:
        prediction, truth = (x[:, :1].repeat(2, 1) for x in (prediction, truth))
    s = metrics.scores(prediction, truth, truth[:, :, 0], weights)
    return dict(r2=s["r2"], ci95=s["ci95"])


def table(prediction, y, w, draw0=False):
    """R^2 after each of HORIZONS transitions and over the whole segment."""
    p, t = (x.reshape(x.shape[:3] + (H, -1)) for x in (prediction, y[:, :prediction.shape[1]]))
    out = {f"h{h}": r2(p[..., h - 1, :], t[..., h - 1, :], w, draw0) for h in HORIZONS}
    return dict(out, segment=r2(prediction, y[:, :prediction.shape[1]], w, draw0))


def evaluate(program, factual, population, scored):
    """The scores of a program in the coordinates of ``factual`` and ``population``, and its fitted constants."""
    states, commands = episodes(factual)
    unit = spread(states[:FIT])[scored]
    error, model, constants = fit(program, states, commands, scored, unit)
    if not np.isfinite(error):
        raise FloatingPointError("the held-out error is not finite")
    zero, w = np.zeros(len(program.latents)), population["parent_bootstrap_weights"]
    nominal = arc.Model(lambda s, a, eps: model.g(s, a, zero))          # nothing to abduce: the factual model
    y, draws = targets(population, scored, unit)[2], population["truth"].shape[1]
    cwm, full = (counterfactuals(m, population, scored, unit, draws) for m in (nominal, model))
    return dict(held=error, latents=[[x.name, x.std] for x in program.latents], cwm=table(cwm, y, w),
                arc=table(full, y, w), episode=dict(
                    cwm=table(cwm, y, w, True), arc=table(full, y, w, True),
                    arc_context=table(counterfactuals(model, population, scored, unit, 1, True), y, w, True))
                ), constants


def score_cell(root):
    """What needs no written program: the simulator's own statistics and the linear program."""
    factual, population = dict(np.load(root / "factual.npz")), dict(np.load(root / "population.npz"))
    states, scored, w = episodes(factual)[0], factual["scored"], population["parent_bootstrap_weights"]
    y = targets(population, scored, spread(states[:FIT])[scored])[2]
    t, simulator = y.reshape(y.shape[:3] + (H, -1)), {}
    for name, part in [(f"h{h}", t[..., h - 1, :]) for h in HORIZONS] + [("segment", y)]:
        s = metrics.simulator_only(part, w)
        simulator[name] = dict(copy=dict(r2=s["copy_r2"], ci95=s["copy_ci95"]), rho=s["rho"],
                               ideal=dict(r2=s["ideal_r2"], ci95=s["ideal_ci95"]), oracle=s["oracle_r2"])
    linear, _ = evaluate(Linear(states[:FIT], factual["axes"], scored), factual, population, scored)
    print("scored", root.parent.name, root.name, flush=True)
    return dict(task=root.parent.name, cell=root.name, gain_fraction=float(factual["gain_fraction"]),
                population=list(population["truth"].shape[:3]), state=int(states.shape[-1]),
                simulator=simulator, linear=linear)


class View:
    """The anonymous coordinates of a task: the state coordinates that move, the scored ones first, each centred
    and scaled, and the commands that vary, scaled, both in an order drawn at random."""

    def __init__(self, factual, seed):
        states, commands = (x[:FIT] for x in episodes(factual))
        rng, scored = np.random.default_rng(seed), factual["scored"]
        moving = lambda x: np.where(x.std((0, 1)) > 1e-6 * (1 + np.abs(x).mean((0, 1))))[0]
        self.states = np.r_[rng.permutation(scored), rng.permutation(np.setdiff1d(moving(states), scored))]
        self.commands, self.scored = rng.permutation(moving(commands)), np.arange(len(scored))
        self.centre, self.deviation = states[..., self.states].mean((0, 1)), states[..., self.states].std((0, 1))
        self.unit = commands[..., self.commands].std((0, 1))

    def data(self, raw):
        state = lambda x: (x[..., self.states] - self.centre) / self.deviation
        command = lambda x: x[..., self.commands] / self.unit
        return dict(raw, states=state(raw["states"]), truth=state(raw["truth"]), context=command(raw["context"]),
                    queries=command(raw["queries"]), scored=self.scored)


def shown(root, arm):
    """The factual set, the population (if simulated) and the scored coordinates as a program of ``arm`` sees them."""
    factual = dict(np.load(root / "factual.npz"))
    population = dict(np.load(root / "population.npz")) if (root / "population.npz").exists() else None
    if arm == "anonymous":
        view = View(factual, np.random.SeedSequence([20261211, tasks.NUMBER[root.parent.name]]))
        factual, population = view.data(factual), population and view.data(population)
    return factual, population, factual["scored"]


def prompt(root, arm):
    """PROMPT for a cell: only the description of the system and the numbers differ between tasks."""
    factual, _, scored = shown(root, arm)
    states, commands = episodes(factual)
    (ds, da), task = (states.shape[-1], commands.shape[-1]), root.parent.name
    if arm == "described":
        d = tasks.describe(task, STEPS.get(task))
        system = "\n".join([d["title"], "", f"The state s has {ds} coordinates:"] + [
            f"    s[{i}]  {text}" for i, text in enumerate(d["state"])] + [
            "", f"The action a has {da} coordinates, one for each actuator:"] + [
            f"    a[{i}]  {text}" for i, text in enumerate(d["actions"])] + [""] + d["notes"])
    else:
        system = ANONYMOUS.format(ds=ds, da=da)
    row = lambda x: " ".join(f"{v:.4g}" for v in x)
    names = lambda letter, n: " ".join(f"{letter}{i}" for i in range(n))
    table = "\n\n".join(f"episode {e}\n" + "\n".join(
        f"{row(states[e, t])} | {row(commands[e, t])}" for t in range(2 * H)) + "\n" + row(states[e, 2 * H])
        for e in range(SHOWN))
    return PROMPT.format(system=system, ds=ds, da=da, h=H, most=MOST, shown=SHOWN, length=2 * H, table=table,
                         scored=", ".join(f"s[{i}]" for i in scored), header=f"{names('s', ds)} | {names('a', da)}")


def numbers(values, form="{:.3g}"):
    return " ".join(form.format(v) for v in np.ravel(values))


def report(program, factual, scored):
    """The record of a program on the factual set, for REPAIR: its fitted constants, the error of its rollouts on
    held-out segments, and what its one-transition residuals on the scored coordinates depend on."""
    states, commands = episodes(factual)
    unit = spread(states[:FIT])[scored]
    _, model, constants = fit(program, states, commands, scored, unit)
    train, held = (split(states[k], commands[k], scored, unit) for k in (slice(FIT), slice(FIT, None)))
    zero, name = np.zeros(len(program.latents)), lambda i: f"s[{scored[i]}]"
    lines = ["Fitted constants: " + "; ".join(f"{k} = {numbers(v)}" for k, v in program.params(constants).items())]
    eps = [abduce(model, s[:1], a[:1], y[:1]) for s, a, y in zip(*held)]
    for label, latents in (("eps estimated from the first 8 transitions", eps), ("eps = 0", [zero] * len(eps))):
        error = np.array([model.g(s[1], a[1], e) - y[1] for (s, a, y), e in zip(zip(*held), latents)])
        rms = np.sqrt(np.square(error.reshape(len(error), H, -1)).mean(0))
        lines += ["", f"Error of the program run over the last 8 transitions of episodes it was not fitted on, with "
                      f"{label}: root mean square, in units of the spread of the coordinate's change in one "
                      f"transition, after 1, 2, 4 and 8 transitions"] + [
            f"    {name(i)}  " + numbers([rms[h - 1, i] for h in HORIZONS], "{:.2f}") for i in range(len(scored))]
    eps = np.array([abduce(model, *(x[e] for x in train)) for e in range(FIT)])
    with np.errstate(all="ignore"):
        after = program.step(constants)(states[:FIT, :-1], commands[:FIT], eps[:, None])
    r = np.nan_to_num(np.clip((states[:FIT, 1:, scored] - after[..., scored]) / unit, -1e3, 1e3), nan=1e3)
    count, length = r.shape[:2]
    total = r.reshape(-1, r.shape[-1]).var(0, ddof=1).clip(1e-12)
    constant = 1 - np.square(r - r.mean(1, keepdims=True)).sum((0, 1)) / (count * (length - 1)) / total
    lines += ["", "What the program leaves out in one transition, with eps estimated from the whole episode: the "
                  "observed next value minus the predicted one, in the same units. For each scored coordinate, its "
                  "root mean square, the share of its variance that a constant per episode would remove, and for the "
                  "action coordinates that matter most the share that a straight line in a[i] would remove, as one "
                  "line for all episodes / as a line of its own for every episode."]
    varying = [i for i in range(commands.shape[-1]) if commands[:FIT, :, i].std() > 1e-9]
    for j in range(r.shape[-1]):
        shares = []
        for i in varying:
            x = commands[:FIT, :, i]
            line = lambda x, y, axis: (((x - x.mean(axis, keepdims=True)) * (y - y.mean(axis, keepdims=True))).sum(
                axis, keepdims=True) / np.square(x - x.mean(axis, keepdims=True)).sum(axis, keepdims=True).clip(1e-12)
                ) * (x - x.mean(axis, keepdims=True)) + y.mean(axis, keepdims=True)
            shared = 1 - np.square(r[..., j] - line(x, r[..., j], (0, 1))).sum() / (count * length - 2) / total[j]
            own = 1 - np.square(r[..., j] - line(x, r[..., j], 1)).sum() / (count * (length - 2)) / total[j]
            shares.append((own, shared, i))
        lines.append(f"    {name(j)}  rms {np.sqrt(np.square(r[..., j]).mean()):.2f}; constant per episode "
                     f"{100 * constant[j]:.0f}%; " + ", ".join(
                         f"a[{i}] {100 * shared:.0f}% / {100 * own:.0f}%" for own, shared, i in sorted(shares)[:-7:-1]))
    lines += ["", f"The same residuals in the {SHOWN} episodes shown above, row by row (one row per transition), as  "
                  + " ".join(f"r{scored[i]}" for i in range(len(scored))) + "  with the eps estimated in the episode:"]
    for e in range(SHOWN):
        lines += ["", f"episode {e}   eps = {numbers(eps[e])}"] + [numbers(row, "{:.2f}") for row in r[e]]
    return "\n".join(lines)


def repair_prompt(job):
    """REPAIR for the program of a cell and arm that its first scores select (the smallest held-out error)."""
    folder, name = job                                      # <cell>/<writer>/<arm>
    factual, _, scored = shown(folder.parent.parent, folder.name)
    source = (folder / f"{name}.py").read_text(encoding="utf-8")
    program = Written(source, factual["states"].shape[-1], factual["context"].shape[-1])
    text = REPAIR.format(prompt=(folder / "prompt.txt").read_text(encoding="utf-8"), source=source.strip(),
                         report=report(program, factual, scored))
    (folder / "repair_prompt.txt").write_text(text, encoding="utf-8")
    print("wrote", folder / "repair_prompt.txt", "for", name, flush=True)


def allow(seconds):
    """The budget of a fit, in a worker."""
    global BUDGET
    BUDGET = seconds


def selected(programs, task, cell, arm, prefix=("candidate",)):
    """The scored program of a cell and arm with the smallest held-out error, among those named ``prefix``_k."""
    rows = [r for r in programs if (r["task"], r["cell"], r["arm"]) == (task, cell, arm) and "error" not in r
            and r["name"].split("_")[0] in prefix]
    return min(rows, key=lambda r: r["held"]) if rows else None


def program_scores(job):
    """One written program on its cell: a program is text from a language model, so one that fails is a result."""
    root, arm, file = job
    record, kept = dict(task=root.parent.name, cell=root.name, arm=arm, name=file.stem), file.with_suffix(".score.json")
    if kept.exists():
        return io.read_json(kept)
    try:
        factual, population, scored = shown(root, arm)
        program = Written(file.read_text(encoding="utf-8"), factual["states"].shape[-1], factual["context"].shape[-1])
        scores, constants = evaluate(program, factual, population, scored)
        record.update(scores, broadcasts=bool(program.candidate.broadcasts), budget=BUDGET,
                      fitted={k: v.tolist() for k, v in program.candidate.params(constants).items()})
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"[:300]
    io.write_json(record, kept)
    print("scored", root.parent.name, root.name, arm, file.stem, record.get("error", ""), flush=True)
    return record


def summary(scores, programs):
    """R^2 (%) over the segment, per cell: the arms without a written program, then the selected ones."""
    show = lambda v: f"{100 * v['r2']:6.1f}"
    for cell in scores:
        s, linear = cell["simulator"]["segment"], cell["linear"]
        print(f"\n{cell['task']} {cell['cell']}  copy {show(s['copy'])}  ideal {show(s['ideal'])}  linear: cwm "
              f"{show(linear['cwm']['segment'])} arc {show(linear['arc']['segment'])} by horizon "
              + " ".join(show(linear["arc"][f"h{h}"]) for h in HORIZONS))
        for arm in ARMS:
            for label, prefix in (("first", ("candidate",)), ("repaired", ("candidate", "repair"))):
                r = selected(programs, cell["task"], cell["cell"], arm, prefix)
                if r:
                    print(f"  {arm:10s} {label:8s} {r['name']:12s} cwm {show(r['cwm']['segment'])} arc "
                          f"{show(r['arc']['segment'])} by horizon "
                          + " ".join(show(r["arc"][f"h{h}"]) for h in HORIZONS))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["simulate", "score", "prompt", "generate", "programs", "repair", "table"])
    p.add_argument("--task", nargs="+", choices=sorted(tasks.TASKS), default=sorted(tasks.TASKS))
    p.add_argument("--set", nargs="+", choices=sorted(SEEDS), default=["factual", "population"])
    p.add_argument("--corpus", type=int, default=4096, help="episodes of the set the learned world models fit")
    p.add_argument("--gain", type=float, nargs="+", default=[1.], help="gain fractions to simulate")
    p.add_argument("--episodes", type=int, default=768)
    p.add_argument("--parents", type=int, default=256)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--fault", nargs="+", choices=sorted(tasks.FAULTS), help="simulate these faults of the plant "
                   "(each a cell of its name) instead of the gain fault")
    p.add_argument("--processes", type=int, default=1, help="processes that share the parents of a simulated set")
    p.add_argument("--folder", help="simulate into this folder of the task instead of g<gain> or <fault>")
    p.add_argument("--cell", default="g*", help="the cells of each task, as a pattern")
    p.add_argument("--arm", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--writer", default="llm", help="the folder of a cell for the programs of this language model")
    p.add_argument("--effort", default="high")
    p.add_argument("-k", type=int, default=4, help="programs per cell and arm, one call each")
    p.add_argument("--round", choices=["candidate", "repair"], default="candidate", help="what generate writes")
    p.add_argument("--budget", type=float, default=BUDGET, help="seconds for the fit of a written program")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    roots = [root for task in args.task for root in sorted((OUT / task).glob(args.cell))]
    files = lambda: [(root, arm, f) for root in roots for arm in args.arm
                     for f in sorted((root / args.writer / arm).glob("*_[0-9]*.py"))]
    kept = OUT / f"{args.writer}_scores.json"
    if args.stage == "simulate":
        for task in args.task:
            for gain, fault in [(1., f) for f in args.fault] if args.fault else [(g, None) for g in args.gain]:
                for name in args.set:
                    run(task, gain, name, vars(args), args.folder, fault)
    elif args.stage == "score":
        with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
            scores = list(pool.map(score_cell, [r for r in roots if (r / "population.npz").exists()]))
        done = {(r["task"], r["cell"]) for r in scores}       # the cells that were not scored now keep their record
        old = io.read_json(OUT / "scores.json") if (OUT / "scores.json").exists() else []
        io.write_json([r for r in old if (r["task"], r["cell"]) not in done] + scores, OUT / "scores.json")
    elif args.stage == "prompt":
        for root in roots:
            for arm in args.arm:
                out = root / args.writer / arm / "prompt.txt"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(prompt(root, arm), encoding="utf-8")
                print("wrote", out, flush=True)
    elif args.stage == "generate":
        text = "prompt.txt" if args.round == "candidate" else "repair_prompt.txt"
        jobs = [(root / args.writer / arm / text, root / args.writer / arm / f"{args.round}_{k}")
                for root in roots for arm in args.arm for k in range(args.k)]
        jobs = [(text, out) for text, out in jobs if text.exists() and not out.with_suffix(".py").exists()]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(llm.call, text.read_text(encoding="utf-8"), out, args.model, args.effort): out
                       for text, out in jobs}
            for future in concurrent.futures.as_completed(futures):
                print(futures[future], future.result(), flush=True)
    elif args.stage == "repair":
        programs = io.read_json(kept)
        jobs = [(root, arm, selected(programs, root.parent.name, root.name, arm)) for root in roots for arm in args.arm]
        with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=allow, initargs=(args.budget,)) as pool:
            list(pool.map(repair_prompt, [(root / args.writer / arm, r["name"]) for root, arm, r in jobs if r]))
    elif args.stage == "programs":
        with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=allow, initargs=(args.budget,)) as pool:
            io.write_json(list(pool.map(program_scores, files())), kept)
    if args.stage in ("score", "programs", "table"):
        summary(io.read_json(OUT / "scores.json"), io.read_json(kept) if kept.exists() else [])
