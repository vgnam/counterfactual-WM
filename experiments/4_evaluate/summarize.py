"""Stage 4: the paper's numbers for every group of a tag, in summaries/TAG.json (cwm.evaluate.summarize).

    python experiments/4_evaluate/summarize.py TAG

For the recipe sweep (tag sweep) there is nothing to score: the summary ranks the recipes by held-out factual error
relative to the original recipe (anchor transitions, weight decay 1e-4, width 512), averaged over the benchmarks;
the lowest is the final recipe (app:factual-fitting). No counterfactual quantity enters the selection.
"""
import numpy as np

from cwm import evaluate, io, registry


def sweep():
    fits = registry.fits("sweep")
    mse = {(f["recipe"], f["dataset"]): io.read_json(registry.OUT / "fits" / f["key"] / "fit.json") for f in fits}
    datasets = sorted({f["dataset"] for f in fits})
    table = []
    for recipe in sorted({f["recipe"] for f in fits}):
        rel = {d: mse[(recipe, d)]["held_mse"] / mse[("anchor_wd0.0001_w512", d)]["held_mse"] for d in datasets}
        table.append(dict(recipe=recipe, mean_relative_mse=float(np.mean(list(rel.values()))), relative_mse=rel,
                          selected_steps={d: mse[(recipe, d)]["selected_step"] for d in datasets}))
    return sorted(table, key=lambda r: r["mean_relative_mse"])


def summarize(tag):
    records = []
    for group, fits in registry.groups(tag):
        f, d = fits[0], registry.dataset(fits[0]["dataset"])
        # the gates are measured on the population of the readouts' dataset: attach them only to groups scored there
        q = registry.OUT / "qualification" / d["readouts"] / f"{f['encoder']}.json"
        q = q if q.exists() and d["population"] == registry.dataset(d["readouts"])["population"] else None
        records.append(dict(group=group, dataset=f["dataset"], encoder=f["encoder"], history=f["history"],
                            limit=f["limit"], recipe=f["recipe"],
                            **evaluate.summarize(registry.OUT / "scores" / group,
                                                 registry.data(d["population"], "population"), q)))
    return records


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("tag", choices=[t for t in registry.tags() if t not in ("boat", "conditional")])  # no population
    a = p.parse_args()
    registry.run(a, [(a.tag, a.tag)], lambda t: io.write_json(sweep() if t == "sweep" else summarize(t),
                                                              registry.OUT / "summaries" / f"{t}.json"))
