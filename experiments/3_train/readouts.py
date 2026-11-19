"""Stage 3: fit the physical readouts of a dataset and encoder (cwm.readout).

The state readout predicts the dataset's coordinates (readout transport and every reported R^2 use it); the
disturbance readout predicts the episode disturbance (qualification only). HandReach also gets an all-coordinate
state readout for the encoders listed under ``fingertips`` in datasets.yaml.

    python experiments/3_train/readouts.py DATASET ENCODER [--list | --index I]
"""
import numpy as np

from cwm import io, readout, registry


def roles(d, encoder):
    out = [("state", d["coordinates"]), ("epsilon", None)]
    return out + ([("all", "all")] if encoder in d.get("fingertips", {}).get("encoders", []) else [])


def fit(name, encoder, role, targets, device):
    out = registry.readout(name, encoder, role).parent
    if (out / "readout.pt").exists():
        return
    d = registry.dataset(name)
    rollouts = np.load(registry.data(name, "rollouts.npz"))
    physical = rollouts["physical"] if targets in (None, "all") else rollouts["physical"][..., targets]
    width = rollouts["epsilon"].reshape(*rollouts["epsilon"].shape[:2], -1).shape[-1] if role == "epsilon" \
        else physical.shape[-1]
    readout.fit(out, "epsilon" if role == "epsilon" else "state", io.load(registry.features(name, encoder))["z"],
                rollouts["actions"], physical, rollouts["epsilon"], anchor_time=d["anchor"],
                hidden=[1024, 1024, 1024, width], device=device)


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("dataset")
    p.add_argument("encoder")
    a = p.parse_args()
    registry.run(a, [(role, (role, t)) for role, t in roles(registry.dataset(a.dataset), a.encoder)],
                 lambda r: fit(a.dataset, a.encoder, *r, a.device))
