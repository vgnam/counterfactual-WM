"""Stage 4: the four qualification gates of a dataset and encoder on its evaluation population (cwm.evaluate.qualify).

    python experiments/4_evaluate/qualify.py DATASET ENCODER
"""
from cwm import evaluate, registry

if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("dataset")
    p.add_argument("encoder")
    a = p.parse_args()
    d = registry.dataset(a.dataset)
    out = registry.OUT / "qualification" / a.dataset / f"{a.encoder}.json"
    registry.run(a, [(str(out), out)], lambda out: out.exists() or evaluate.qualify(
        out, registry.data(a.dataset, "population"), registry.features(a.dataset, a.encoder, population=True),
        d["coordinates"], registry.readout(a.dataset, a.encoder, "state"),
        registry.readout(d.get("epsilon_readout", a.dataset), a.encoder, "epsilon")))
