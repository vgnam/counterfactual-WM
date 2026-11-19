"""Stage 2: the factual collection of a dataset (cwm.sims.collect; the boat: cwm.sims.boat).

    python experiments/2_data/collect.py DATASET               # every shard of 256 episodes, then the merge
    python experiments/2_data/collect.py DATASET --list        # the shards (and the merge, last)
    python experiments/2_data/collect.py DATASET --index I     # one shard, or the merge once all shards exist

Writes data/DATASET/{rollouts.npz, frames.npy}. Run with the Python environment of the dataset's simulator
(README, "Simulators"). Episode e is drawn from its own seed (seed + e), so shards are independent.
"""
import shutil
import subprocess
import sys

from cwm import registry

SHARD = 256


def items(name):
    d = registry.dataset(name)
    if d["simulator"] == "boat":
        return [("collect", ("boat", None))]
    parents = registry.simulator(name)["parents"]
    return [(f"shard {s}", ("shard", s)) for s in range(0, parents, SHARD)] + [("merge", ("merge", None))]


def work(name, kind, start):
    out = registry.data(name)
    if (out / "rollouts.npz").exists():
        return
    if kind == "boat":
        from cwm.sims import boat
        d = registry.dataset(name)
        return boat.collect(out, d["current"], d["episodes"])
    from cwm.sims import collect
    spec = registry.simulator(name)
    if kind == "shard":
        shard = out / "shards" / f"{start:06d}"
        if not (shard / "rollouts.npz").exists():
            shutil.rmtree(shard, ignore_errors=True)
            collect.collect(spec, shard, start, min(SHARD, spec["parents"] - start))
    else:
        collect.merge(out / "shards", out, spec["parents"])
        shutil.rmtree(out / "shards")


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("dataset")
    a = p.parse_args()
    if a.index is None and not a.list:     # one process per shard (PyFleX cannot be initialized twice per process)
        for i in range(len(items(a.dataset))):
            subprocess.run([sys.executable, __file__, a.dataset, "--index", str(i)], check=True)
    else:
        registry.run(a, items(a.dataset), lambda item: work(a.dataset, *item))
