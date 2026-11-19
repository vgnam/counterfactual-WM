"""Stage 2: the counterfactual evaluation population of a dataset, or a simulator-only screen cohort
(cwm.sims.population).

    python experiments/2_data/population.py DATASET            # data/DATASET/population/
    python experiments/2_data/population.py --screen NAME      # screens/NAME/ (experiments/configs/sims/screens)
    python experiments/2_data/population.py --screens --list   # every screen cohort of the paper

For N parents it replays two behavior-policy transitions, draws E disturbance realizations and simulates the outcome
of the executed and of each alternative action under each draw (frames too, for datasets). Run with the Python
environment of the simulator (README, "Simulators").
"""
import shutil

from cwm import registry


def work(name, screen):
    from cwm.sims import population
    out = registry.OUT / "screens" / name if screen else registry.data(name, "population")
    if not (out / "results.json").exists():
        shutil.rmtree(out, ignore_errors=True)   # an interrupted run
        population.run(registry.simulator(name, "screen" if screen else "population"), out)


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("dataset", nargs="?")
    p.add_argument("--screen", help="one screen cohort")
    p.add_argument("--screens", action="store_true", help="every screen cohort")
    a = p.parse_args()
    if not (a.dataset or a.screen or a.screens):
        p.error("give DATASET, --screen NAME or --screens")
    names = (sorted(f.stem for f in (registry.CONFIGS / "sims" / "screens").glob("*.json")) if a.screens else
             [a.screen] if a.screen else [a.dataset])
    registry.run(a, [(n, n) for n in names], lambda n: work(n, bool(a.screen or a.screens)))
