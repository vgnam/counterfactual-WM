"""ARC with a world model written by a language model, on the gain-fault dial of experiments/arc/gain_dial.py.

    python experiments/arc/llm.py prompt                        # arc/gain_dial/g*/llm/prompt.txt
    python experiments/arc/llm.py generate --model gpt-6-luna   # g*/llm/candidate_<k>.{txt,py,json}: one call each
    python experiments/arc/llm.py score                         # arc/gain_dial/llm_scores.json, and a table

The prompt is the same for every task: the dimensions of the state and of the action, what a counterfactual query
is, the interface of a program and 16 factual episodes as numbers. It does not say what the system is, how it is
driven or how anything unobserved acts, and it gives no constants. Each call returns one candidate: a manifest of
latents, constants to fit and a program g. ``generate`` calls the model through ``codex exec`` as one completion:
no shell, no web search, no plugins, no user configuration, an empty directory, the base instructions replaced by
one line; a call whose event stream holds anything but the reply is rejected.

A candidate is fitted on the first FIT factual episodes (its constants by least squares, alternated with the
abduction of every episode's latents and the calibration of their prior) and selected, without any counterfactual
outcome, on the other episodes: the error on the last transition after abducing from the four before it. Every
candidate is then scored on the population as in gain_dial.py; ``hand`` is the hand-written program of that script
through the same path, the only one that is given the constants of the actuators.
"""
import argparse
import ast
import concurrent.futures
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from cwm import arc, io

if __package__:
    from . import gain_dial
else:
    import gain_dial

OUT, PREFIX, WRIST = gain_dial.OUT, gain_dial.PREFIX, gain_dial.WRIST

FIT, SHOWN, MOST = 614, 16, 6           # fitting episodes; episodes in the prompt; latents a candidate may declare
SYSTEM = "You are a helpful assistant. Answer the user's message directly."
BINARY = os.environ.get("CODEX_BINARY", "codex")       # a model may need a newer codex than the one on the PATH
CODEX = ["--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check", "-s", "read-only",
         "-c", 'web_search="disabled"', "-c", "include_permissions_instructions=false",
         "-c", "include_environment_context=false", "-c", "include_apps_instructions=false",
         "-c", "include_collaboration_mode_instructions=false"]
TOOLS = ["shell_tool", "unified_exec", "apps", "plugins", "multi_agent", "browser_use", "browser_use_external",
         "computer_use", "image_generation", "view_image", "skill_search", "sleep_tool", "tool_suggest", "hooks",
         "goals", "personality", "remote_plugin", "in_app_browser", "workspace_dependencies"]
TOOLS += os.environ.get("CODEX_DISABLE", "").split()    # features of a newer codex that give the model a tool
CLAUDE_BINARY = os.environ.get("CLAUDE_BINARY", "claude")
CLAUDE = ["-p", "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
          "--no-session-persistence", "--system-prompt", SYSTEM, "--output-format", "stream-json", "--verbose"]
BUILTINS = dict(abs=abs, bool=bool, dict=dict, enumerate=enumerate, float=float, int=int, len=len, list=list,
                max=max, min=min, range=range, sum=sum, tuple=tuple, zip=zip)
FORBIDDEN = {"open", "exec", "eval", "compile", "globals", "locals", "getattr", "setattr", "input", "breakpoint"}
# What reaches a file through numpy, refused as an attribute only: a program may call a variable ``load``.
FILES = {"load", "save", "savez", "savez_compressed", "dump", "fromfile", "tofile", "loadtxt", "savetxt",
         "genfromtxt", "memmap", "DataSource", "lib", "ctypeslib", "f2py", "testing"}
HAND = '''
LATENTS = [("gain_0", 1.0), ("offset_0", 0.5), ("gain_1", 1.0), ("offset_1", 0.5)]
PARAMS = {"keep": [0.0, 0.0], "rate": [1.0, 1.0], "bias": [0.0, 0.0]}
def g(s, a, eps, p):
    command = C * a * (1 + eps[..., 0::2]) + eps[..., 1::2]
    return p["keep"] * s + p["rate"] * (CENTRE + HALF * command) + p["bias"]
'''
PROMPT = '''We need a small world model of a controlled system, written as a Python program.

The system. Its state s has {ds} coordinates and its action a has {da}. The data below are logged episodes: in
each transition the action a is applied in the state s and the system moves to the next state s'. In every
episode, quantities that we do not observe also affect s'. They stay the same during an episode and differ from
one episode to the next. We do not know what they are, how many there are or how they act. Nothing else is known
about the system.

What the model is for. After watching a transition (s, a, s') of an episode, we ask what s' would have been under
another action a' from the same state, in the same episode. We answer s' + g(s, a', eps) - g(s, a, eps), where
eps holds the hidden quantities of that episode, estimated from the transitions seen in it.

What to write. One Python code block that defines exactly three names:

    LATENTS = [(name, std), ...]
        The hidden quantities of an episode, at most {most}. eps = 0 is the typical episode; std is your guess of
        the standard deviation of the quantity across episodes.
    PARAMS = {{name: initial value, ...}}
        Constants shared by all episodes; we fit them to the data by least squares, starting from your values.
        A value is a float or a list of floats.
    def g(s, a, eps, p):
        The next state. s has shape (..., {ds}), a has shape (..., {da}), eps has shape (..., len(LATENTS)) and p
        is PARAMS with numpy values; return shape (..., {ds}). Index coordinates as s[..., i], a[..., i] and
        eps[..., i] so that leading axes broadcast.

Only numpy as np is available; no imports, no other names, no file or network access. Do not multiply a latent by
a fitted constant that only rescales it. Reply with the code block and nothing else; put what you concluded from
the data in comments.

Data. {shown} episodes of {length} transitions each, as  {header}  (the state before, the action, the state
after; consecutive rows of an episode are consecutive transitions).

{table}
'''


def constants(data):
    low, high = data["control_range"].T
    return dict(CENTRE=(low + high) / 2, HALF=(high - low) / 2, C=float(data["command_gain"]))


def prompt(s, a):
    """PROMPT for episodes ``s`` (E, T + 1, ds), ``a`` (E, T, da) of any system: nothing but the numbers differs."""
    row = lambda x: " ".join(f"{v: .4f}" for v in x)
    names = lambda letter, n, mark="": " ".join(f"{letter}{i}{mark}" for i in range(n))
    (shown, length, da), ds = a[:SHOWN].shape, s.shape[-1]
    table = "\n\n".join(f"episode {e}\n" + "\n".join(
        f"{row(s[e, t])} | {row(a[e, t])} | {row(s[e, t + 1])}" for t in range(length)) for e in range(shown))
    return PROMPT.format(ds=ds, da=da, most=MOST, shown=shown, length=length, table=table,
                         header=f"{names('s', ds)} | {names('a', da)} | {names('s', ds, chr(39))}")


def keep(out, reply, usage, **record):
    """A reply as ``out``.txt, its last code block as .py and the record of the call as .json."""
    out.with_suffix(".txt").write_text(reply, encoding="utf-8")
    blocks = re.findall(r"```(?:python)?\n(.*?)```", reply, re.S)
    out.with_suffix(".py").write_text(blocks[-1] if blocks else reply, encoding="utf-8")
    io.write_json(dict(record, usage=usage), out.with_suffix(".json"))
    return usage


def claude(text, out, model, effort):
    """One completion of a Claude model through Claude Code's print mode: no tools, MCP servers, skills or settings,
    SYSTEM in place of its system prompt, an empty directory (so no project instructions or memory), and none of the
    variables of a session it may be started from. A call that was offered a tool or took a second turn is refused."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}
    with tempfile.TemporaryDirectory() as empty:
        run = subprocess.run([CLAUDE_BINARY, *CLAUDE, "--model", model, "--effort", effort], input=text, cwd=empty,
                             capture_output=True, text=True, encoding="utf-8", env=env)
    events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    start = next((e for e in events if (e["type"], e.get("subtype")) == ("system", "init")), {})
    result = next((e for e in events if e["type"] == "result"), {})
    kinds = sorted({b["type"] for e in events if e["type"] == "assistant" for b in e["message"]["content"]})
    offered = start.get("tools", ["?"]) + start.get("mcp_servers", ["?"]) + start.get("skills", ["?"])
    if offered or result.get("is_error", True) or result.get("num_turns") != 1 or set(kinds) - {"text", "thinking"}:
        raise RuntimeError(f"{out.name}: not a plain completion: {kinds} {offered} {run.stdout[-500:]} "
                           f"{run.stderr[-500:]}")
    return keep(out, result["result"], result["usage"], model=start["model"], reasoning_effort=effort, items=kinds,
                cost_usd=result.get("total_cost_usd"))


def call(text, out, model, effort):
    """One completion through codex, written to ``out``.txt (reply), .py (its program) and .json (usage); a Claude
    model goes through ``claude``. A codex that keeps a code tool on for its model is run with the tool's host
    disabled (CODEX_DISABLE=code_mode_host): the tool then fails closed, nothing is executed, and the calls the
    model still made are counted."""
    if model.startswith("claude"):
        return claude(text, out, model, effort)
    with tempfile.TemporaryDirectory() as empty:
        system = Path(empty) / "system.txt"
        system.write_text(SYSTEM)
        flags = CODEX + ["-m", model, "-c", f'model_reasoning_effort="{effort}"',
                         "-c", f'model_instructions_file="{system.as_posix()}"']
        for tool in TOOLS:
            flags += ["--disable", tool]
        work = Path(empty) / "work"
        work.mkdir()
        run = subprocess.run([BINARY, "exec", *flags, "--json", "-"], input=text, capture_output=True, cwd=work,
                             text=True, encoding="utf-8")
    events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    closed = [i for i in items if i["type"] == "error" and "code-mode host is disabled" in i.get("message", "")]
    kinds = sorted({i["type"] for i in items if i not in closed})
    replies = [i["text"] for i in items if i["type"] == "agent_message"]
    if set(kinds) - {"agent_message", "reasoning"} or len(replies) != 1:
        raise RuntimeError(f"{out.name}: not a plain completion: {kinds} {run.stdout[-500:]} {run.stderr[-500:]}")
    usage = next(e["usage"] for e in events if e["type"] == "turn.completed")
    refused = run.stderr.count("error=code-mode host is disabled")
    return keep(out, replies[0], usage, model=model, reasoning_effort=effort, items=kinds, refused_tool_calls=refused)


class Candidate:
    """A program in the format of PROMPT: checked (no import, no private or file access), then run with numpy.
    ``entry`` is the name of its function and ``d`` the width of what it returns (the state's, by default)."""

    def __init__(self, source, ds, da, known=(), d=None, entry="g"):
        tree = ast.parse(source)
        numpy = lambda n: isinstance(n, ast.Import) and [(x.name, x.asname) for x in n.names] == [("numpy", "np")]
        self.imports_numpy = any(numpy(n) for n in tree.body)       # against the prompt, harmless: np is given
        tree.body = [n for n in tree.body if not numpy(n)]
        for node in ast.walk(tree):
            name = getattr(node, "id", getattr(node, "attr", ""))
            private = name.startswith("_") and name != "_"           # a bare _ is a loop variable
            file = isinstance(node, ast.Attribute) and name in FILES
            if isinstance(node, (ast.Import, ast.ImportFrom)) or private or file or name in FORBIDDEN:
                raise ValueError(f"not allowed in a candidate: {ast.dump(node)[:80]}")
        space = dict(known, np=np, __builtins__=BUILTINS)
        exec(compile(tree, "candidate", "exec"), space)
        if len(space["LATENTS"]) > MOST:
            raise ValueError(f"{len(space['LATENTS'])} latents, more than {MOST}")
        # A candidate does not declare couplings (the arithmetic only uses g); "parameter" is the neutral label.
        self.latents = tuple(arc.Latent(str(n), "parameter", float(std)) for n, std in space["LATENTS"])
        self.shapes = {k: np.shape(v) for k, v in space["PARAMS"].items()}
        self.initial = np.concatenate([np.ravel(v).astype(float) for v in space["PARAMS"].values()] or [np.zeros(0)])
        self.program, self.source = space[entry], source
        # Does g broadcast latents with leading axes, as asked? If not, episodes are evaluated one at a time.
        rng, p = np.random.default_rng(0), self.params(self.initial)
        s, a = rng.normal(size=(3, 5, ds)), rng.normal(size=(3, 5, da))
        eps = rng.normal(size=(3, 1, len(self.latents)))
        try:
            together = np.broadcast_to(self.program(s, a, eps, p), (3, 5, ds if d is None else d))
            self.broadcasts = np.allclose(together, [self.program(s[e], a[e], eps[e, 0], p) for e in range(3)],
                                          equal_nan=True)
        except Exception:
            self.broadcasts = False

    def params(self, theta):
        sizes = np.cumsum([int(np.prod(s)) for s in self.shapes.values()])[:-1]
        return {k: x.reshape(s) for (k, s), x in zip(self.shapes.items(), np.split(np.asarray(theta, float), sizes))}

    def g(self, theta):
        p = self.params(theta)
        if self.broadcasts:
            return lambda s, a, eps: self.program(s, a, eps, p)
        return lambda s, a, eps: self.program(s, a, eps, p) if np.ndim(eps) == 1 else np.stack(
            [self.program(s[e], a[e], eps[e, 0], p) for e in range(len(s))])


def fit(candidate, before, a, after, rounds=20):
    """The constants of a candidate on episodes ``before`` (E, T, ds), ``a`` (E, T, da), ``after`` (E, T, d), and
    its declared and calibrated models. Least squares given every episode's latents (zero at first) alternates with
    the calibration of the prior and the abduction of the latents, which are centred: a mean latent belongs to the
    constants."""
    from scipy.optimize import least_squares
    theta, eps = candidate.initial, np.zeros((len(a), 1, len(candidate.latents)))
    for i in range(rounds):
        last = theta
        if len(theta):
            theta = least_squares(lambda t: (candidate.g(t)(before, a, eps) - after).ravel(), theta).x
        settled = np.abs(theta - last).max(initial=0.) < 1e-3 * (1 + np.abs(last).max(initial=0.))
        if not candidate.latents or (i and settled):
            break
        model = arc.calibrate(arc.Model(candidate.g(theta), candidate.latents), before, a, after)
        eps = np.array([arc.abduce(model, before[e], a[e], after[e])[0] for e in range(len(a))])
        eps = (eps - eps.mean(0))[:, None]
    g = candidate.g(theta)
    nominal = np.square(after - g(before, a, np.zeros(len(candidate.latents)))).mean((0, 1))
    declared = arc.Model(g, candidate.latents, noise=np.diag(nominal))
    calibrated = arc.calibrate(declared, before, a, after) if candidate.latents else declared
    return declared, calibrated, {k: v.tolist() for k, v in candidate.params(theta).items()}


def held_error(model, s, a):
    """Mean squared error on the last transition of held-out episodes, the latents abduced from those before."""
    errors = []
    for e in range(len(s)):
        eps, _ = arc.abduce(model, s[e, :PREFIX], a[e, :PREFIX], s[e, 1:PREFIX + 1])
        errors.append(np.square(model.g(s[e, PREFIX], a[e, PREFIX], eps) - s[e, PREFIX + 1]).sum())
    return float(np.mean(errors))


def evaluate(name, source, factual, population):
    record = dict(name=name)
    try:
        s, a = gain_dial.episodes(factual)
        candidate = Candidate(source, s.shape[-1], a.shape[-1], constants(factual) if name == "hand" else ())
        with np.errstate(all="ignore"):
            declared, calibrated, fitted = fit(candidate, s[:FIT, :-1], a[:FIT], s[:FIT, 1:])
            record.update(latents=[[x.name, x.std] for x in candidate.latents], fitted=fitted,
                          broadcasts=bool(candidate.broadcasts), imports_numpy=candidate.imports_numpy,
                          held_mse=held_error(calibrated, s[FIT:], a[FIT:]))
            if not np.isfinite(record["held_mse"]):
                raise FloatingPointError("the held-out error is not finite")
            y, w = population["truth"][..., WRIST], population["parent_bootstrap_weights"]
            for kind, model in (("declared", declared), ("calibrated", calibrated)):
                record[f"one_transition/{kind}"] = gain_dial.r2(
                    gain_dial.predict(model, population, y.shape[1], 0), y, w)
                for k in (0, PREFIX):
                    record[f"episode/{kind}/{k}"] = gain_dial.r2(gain_dial.predict(model, population, 1, k), y, w, True)
    except Exception as error:      # a candidate is text from a language model: one that fails is a result
        record["error"] = f"{type(error).__name__}: {error}"[:300]
    return record


def score():
    records = []
    for root in sorted(OUT.glob("g*")):
        factual, population = dict(np.load(root / "factual.npz")), dict(np.load(root / "population.npz"))
        sources = {"hand": HAND, **{f.stem: f.read_text(encoding="utf-8")
                                    for f in sorted((root / "llm").glob("candidate_*.py"))}}
        rows = [evaluate(name, source, factual, population) for name, source in sources.items()]
        valid = [r for r in rows if "error" not in r and r["name"] != "hand"]
        records.append(dict(gain_fraction=int(root.name[1:]) / 100, candidates=rows,
                            selected=min(valid, key=lambda r: r["held_mse"])["name"] if valid else None))
        print("scored", root.name, flush=True)
    io.write_json(records, OUT / "llm_scores.json")
    show = lambda v: f"{100 * v['r2']:6.1f} [{100 * v['ci95'][0]:6.1f}, {100 * v['ci95'][1]:6.1f}]"
    for r in records:
        print(f"\ngain fraction {r['gain_fraction']:g}   selected {r['selected']}")
        for c in r["candidates"]:
            if "error" in c:
                print(f"  {c['name']:12s} failed: {c['error'][:100]}")
                continue
            print(f"  {c['name']:12s} latents {len(c['latents'])}  held mse {c['held_mse']:.2e}  one transition "
                  f"{show(c['one_transition/calibrated'])}  declared {show(c['one_transition/declared'])}  "
                  f"episode/4 declared {show(c[f'episode/declared/{PREFIX}'])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prompt", "generate", "score"])
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--effort", default="high")
    p.add_argument("-k", type=int, default=4, help="candidates per gain fraction, one call each")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.stage == "score":
        score()
    for root in sorted(OUT.glob("g*")) if args.stage != "score" else []:
        (root / "llm").mkdir(exist_ok=True)
        text = prompt(*gain_dial.episodes(dict(np.load(root / "factual.npz"))))
        (root / "llm" / "prompt.txt").write_text(text, encoding="utf-8")
    if args.stage == "generate":
        jobs = [(root / "llm" / "prompt.txt", root / "llm" / f"candidate_{k}")
                for root in sorted(OUT.glob("g*")) for k in range(args.k)]
        jobs = [(text, out) for text, out in jobs if not out.with_suffix(".py").exists()]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(call, text.read_text(encoding="utf-8"), out, args.model, args.effort): out
                       for text, out in jobs}
            for future in concurrent.futures.as_completed(futures):
                print(futures[future], future.result(), flush=True)
