"""Stage 4: decode the counterfactual predictions of every fit group of a tag (cwm.evaluate.score).

A group is the seeds of one configuration; it is scored on the evaluation population of its dataset with the
dataset's frozen state readout (and, for HandReach, the all-coordinate readout of the fingertips).

    python experiments/4_evaluate/score.py TAG [--list | --index I]
"""
from cwm import evaluate, io, registry


def readouts(d, encoder):
    source = registry.dataset(d["readouts"])
    out = dict(primary=(registry.readout(source["name"], encoder, "state"), list(range(len(source["coordinates"]))),
                        source["coordinates"]))
    if encoder in source.get("fingertips", {}).get("encoders", []):
        names = io.read_json(registry.data(d["population"], "population", "results.json"))["coordinates"]
        idx = [names.index(n) for n in source["fingertips"]["names"]]
        out["fingertips"] = (registry.readout(source["name"], encoder, "all"), idx, idx)
    return out


def score(group, device):
    out = registry.OUT / "scores" / group[0]["group"]
    if (out / "fits.json").exists():   # written last
        return
    d = registry.dataset(group[0]["dataset"])
    evaluate.score(out, [registry.OUT / "fits" / f["key"] / "fit.pt" for f in group],
                   registry.data(d["population"], "population"),
                   registry.features(d["population"], group[0]["encoder"], population=True),
                   readouts(d, group[0]["encoder"]), device)


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("tag", choices=[t for t in registry.tags() if t not in ("boat", "conditional")])  # no population
    a = p.parse_args()
    registry.run(a, registry.groups(a.tag), lambda g: score(g, a.device))
