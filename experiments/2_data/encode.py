"""Stage 2: frozen features of a dataset's frames (cwm.encoders).

    python experiments/2_data/encode.py DATASET ENCODER              # factual collection -> features/ENCODER.pt
    python experiments/2_data/encode.py DATASET ENCODER --population # evaluation population frames

The frames are read memory-mapped; features are float16 with the frame layout, (episodes, frames, d) for the
collection and (parents x draws, 3 + actions, d) for the population.
"""
import numpy as np

from cwm import encoders, io, registry


def encode(name, encoder, population, device):
    out = registry.features(name, encoder, population)
    if out.exists():
        return
    src = registry.data(name, *(["population"] if population else []))
    if not (src / ("results.json" if population else "rollouts.npz")).exists():   # written last by stage 2
        raise SystemExit(f"{src} is incomplete: run experiments/2_data/{'population' if population else 'collect'}.py "
                         f"{name} first")
    frames = np.load(src / "frames.npy", mmap_mode="r")
    model = encoders.load(encoder, device)
    z = encoders.encode(model, frames.reshape(-1, *frames.shape[2:])).reshape(*frames.shape[:2], -1)
    io.save(dict(z=z, encoder=encoder, state_sha256=model.spec["state_sha256"]), out)


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("dataset")
    p.add_argument("encoder")
    p.add_argument("--population", action="store_true")
    a = p.parse_args()
    registry.run(a, [(f"{a.dataset}/{a.encoder}", None)], lambda _: encode(a.dataset, a.encoder, a.population,
                                                                            a.device))
