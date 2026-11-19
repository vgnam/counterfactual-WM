"""Stage 3: fit the factual predictors of a paper tag (experiments/configs/runs.yaml).

    python experiments/3_train/predictors.py TAG            # every missing fit of TAG, one after the other
    python experiments/3_train/predictors.py TAG --list     # its fits, one per line
    python experiments/3_train/predictors.py TAG --index I  # only fit I (e.g. one SLURM array task)
"""
import numpy as np

from cwm import io, predictor, registry


def fit(f, device):
    out = registry.OUT / "fits" / f["key"]
    if (out / "fit.pt").exists():
        return
    z = io.load(registry.features(f["dataset"], f["encoder"]))["z"]
    actions = np.load(registry.data(f["dataset"], "rollouts.npz"))["actions"]
    predictor.fit(out, z, actions, history=f["history"], anchor_time=registry.dataset(f["dataset"])["anchor"],
                  anchor_only=f["anchor_only"], hidden=f["hidden"], weight_decay=f["weight_decay"], seed=f["seed"],
                  fit_episode_limit=f["limit"], validation_interval=f["validation_interval"], device=device)


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("tag", choices=registry.tags())
    a = p.parse_args()
    registry.run(a, [(f["key"], f) for f in {f["key"]: f for f in registry.fits(a.tag)}.values()],
                 lambda f: fit(f, a.device))
