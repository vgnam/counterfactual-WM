"""Print, in order, every command that regenerates one stage-5 script's figures and tables from scratch.

    python experiments/reproduce.py                   # the stage-5 scripts and the paper items each one makes
    python experiments/reproduce.py results           # the commands of one of them, one per line
    python experiments/reproduce.py results | bash    # run them here, one after the other

The commands follow the datasets and runs of experiments/configs. Each one skips the work already done, so a rerun
resumes. Commands that run PassWater or Racetrack start with ``${CWM_SIM_<SIMULATOR>:-python}`` (README,
"Simulators"). The long ones accept ``--list`` and ``--index I`` to run as a job array (README, "Reproduce").
"""
import sys

from cwm import registry

BENCHMARKS = ["hand", "cup", "fetch", "passwater", "pusht", "racetrack", "bluerov"]
OWN_PYTHON = ("passwater", "racetrack")     # simulators that may run with another Python (README, "Simulators")
FIELD = ["boat_L1.25", "boat_L2.5", "boat_L5", "boat", "boat_L20", "boat_L1000", "boat_D0", "boat_D1", "boat_D3"]
# evaluation populations used without a fit: frames (environments), outcomes (screens), goal scales (planning)
POPULATIONS = dict(screens=BENCHMARKS, environments=BENCHMARKS,
                   planning=["hand", "cup", "fetch", "passwater", "bluerov"])
# stage-5 script: (paper items, tags, what each fit needs: "scores" | "readouts" | "fit", other stage-4 commands)
SCRIPTS = {
    "results": ("Figs. 6, 7, 9; Tabs. 5-8, 10, 11", ["final", "dinob", "limits", "blue32k", "blue128k", "dial",
                                                       "load", "enc4", "original"], "scores", []),
    "history": ("Figs. 8, 12, 13; Tabs. 12-14", ["hist"], "scores", []),
    "planning": ("Figs. 11, 14-17; Tabs. 15-17", ["planning"], "readouts",
                 ["planning.py replan", "planning.py oneshot"]),
    "screens": ("Figs. 3, 4; Tabs. 3, 4, 9, 18", [], None,
                ["screens.py physical", "screens.py dial", "screens.py pendulum"]),
    "environments": ("Fig. 5", [], None, []),
    "boat": ("Figs. 1, 10; Tab. 20; App. D (pixel transport)", ["boat"], "readouts",
             ["boat.py teaser", "pixel_transport.py"] + [f"boat.py field {d}" for d in FIELD]),
    "conditional_mean": ("Fig. 18; Tab. 19 (App. I)", ["conditional"], "fit",
                         ["conditional_mean.py", "conditional_mean.py --controls"]),
    "sweep": ("App. D, recipe selection (summaries/sweep.json; no figure)", ["sweep"], "fit",
              ["summarize.py sweep"]),
}


def commands(script):
    _, tags, needs, extra = SCRIPTS[script]
    stages = {1: ["python experiments/1_checkpoints/download.py"], 2: [], 3: [], 4: [], 5: []}

    def add(stage, line, simulator=None):
        python = f"${{CWM_SIM_{simulator.upper()}:-python}}" if simulator in OWN_PYTHON else "python"
        if f"{python} experiments/{line}" not in stages[stage]:
            stages[stage].append(f"{python} experiments/{line}")

    def data(name, encoder=None, population=False):
        simulator = registry.dataset(name)["simulator"]
        add(2, f"2_data/collect.py {name}", simulator)
        if population:
            add(2, f"2_data/population.py {name}", simulator)
        for flag in ([""] + ([" --population"] if population else [])) if encoder else []:
            add(2, f"2_data/encode.py {name} {encoder}{flag}")

    def readouts(name, encoder, qualify):
        epsilon = registry.dataset(name).get("epsilon_readout", name)
        data(name, encoder, population=qualify)
        add(3, f"3_train/readouts.py {name} {encoder}")
        if qualify:
            data(epsilon, encoder)
            add(3, f"3_train/readouts.py {epsilon} {encoder}")
            add(4, f"4_evaluate/qualify.py {name} {encoder}")

    for name in POPULATIONS.get(script, []):
        add(2, f"2_data/population.py {name}", registry.dataset(name)["simulator"])
    if script == "screens":
        add(2, "2_data/population.py --screens")
    for tag in tags:
        for f in registry.fits(tag):
            d = registry.dataset(f["dataset"])
            if d["simulator"] == "corpus":
                add(2, "2_data/corpora.py download")
                for name in (f["dataset"], f"{f['dataset']}_val"):
                    add(2, f"2_data/corpora.py encode {name} {f['encoder']}")
                continue
            data(f["dataset"], f["encoder"])
            if needs == "scores":
                data(d["population"], f["encoder"], population=True)
            if needs in ("scores", "readouts"):
                readouts(d["readouts"], f["encoder"], qualify=needs == "scores")
        add(3, f"3_train/predictors.py {tag}")
        if needs == "scores":
            add(4, f"4_evaluate/score.py {tag}")
            add(4, f"4_evaluate/summarize.py {tag}")
    for line in extra:
        add(4, f"4_evaluate/{line}")
    if script != "sweep":
        add(5, f"5_paper/{script}.py")
    return [line for stage in sorted(stages) for line in stages[stage]]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("\n".join(f"{s:17} {v[0]}" for s, v in SCRIPTS.items()))
    elif sys.argv[1] not in SCRIPTS:
        sys.exit(f"unknown {sys.argv[1]!r}; choose from {', '.join(SCRIPTS)}")
    else:
        print("\n".join(commands(sys.argv[1])))
