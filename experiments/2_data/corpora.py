"""Stage 2: the external corpora of the conditional-mean check (app:frozen-mean-checks) and their frozen features.

    python experiments/2_data/corpora.py download                 # OGBench visual stitch + LeWM Push-T
    python experiments/2_data/corpora.py encode CORPUS ENCODER    # data/CORPUS/{rollouts.npz, features/ENCODER.pt}

Corpora: antmaze, humanoidmaze (official visual-*-large-stitch-v0 training data; their -val files are the report
episodes antmaze_val, humanoidmaze_val) and lewm_pusht (LeWM Push-T: episodes in the first 80% fit, the last 20% are
the report episodes lewm_pusht_val). Every corpus is cut into episodes of equal length: OGBench episodes are used
whole; Push-T is sampled every 5 steps, with the 5 controls of each macro-step concatenated, in segments of 20
macro-steps.
"""
import io as bytes_io
import os

import numpy as np

from cwm import encoders, io, registry

OGBENCH = dict(antmaze="visual-antmaze-large-stitch-v0", humanoidmaze="visual-humanoidmaze-large-stitch-v0")
PUSHT = ("galilai-group/lewm-pusht", "ea321e392348e3c65a18ab0d685f00e57be2c3e0", "pusht_expert_train.lance")
ROOT = registry.OUT / "corpora"
SKIP, SEGMENT = 5, 20


def download():
    from huggingface_hub import snapshot_download
    from ogbench.utils import download_datasets
    download_datasets(list(OGBENCH.values()), dataset_dir=str(ROOT / "ogbench"))
    snapshot_download(PUSHT[0], repo_type="dataset", revision=PUSHT[1], local_dir=str(ROOT / "pusht"),
                      allow_patterns=[f"{PUSHT[2]}/**"])


class LanceFrames:
    """Rows of the Push-T corpus as a lazily decoded uint8 frame array (PNG ``pixels`` column)."""
    def __init__(self, rows):
        import lance
        self.ds, self.rows = lance.dataset(str(ROOT / "pusht" / PUSHT[2])), np.asarray(rows)
        self.shape = (len(self.rows),)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, s):
        from PIL import Image
        table = self.ds.take(self.rows[s].tolist(), columns=["pixels"]).to_pylist()
        return np.stack([np.asarray(Image.open(bytes_io.BytesIO(r["pixels"])).convert("RGB")) for r in table])


def corpus(name):
    """(frames as an (E x (T+1)) frame array, actions (E, T, a), E, T+1)."""
    base = name.removesuffix("_val")
    if base in OGBENCH:  # else lewm_pusht
        d = np.load(ROOT / "ogbench" / f"{OGBENCH[base]}{'-val' if name.endswith('_val') else ''}.npz")
        length = int(np.flatnonzero(d["terminals"])[0]) + 1
        episodes = len(d["observations"]) // length
        actions = d["actions"].reshape(episodes, length, -1)[:, :-1]
        return d["observations"], actions.astype(np.float32), episodes, length
    import lance
    table = lance.dataset(str(ROOT / "pusht" / PUSHT[2])).to_table(columns=["episode_idx", "step_idx", "action"])
    episode, step = (np.asarray(table[c]) for c in ("episode_idx", "step_idx"))
    action = np.stack(table["action"].to_numpy(zero_copy_only=False)).astype(np.float32)
    cut = int(.8 * (episode.max() + 1))
    order = np.lexsort((step, episode))
    starts = np.flatnonzero(np.r_[True, np.diff(episode[order]) != 0])
    rows, acts = [], []
    for r in np.split(order, starts[1:]):
        if (episode[r[0]] >= cut) != name.endswith("_val"):
            continue
        for s in range(0, len(r) - SKIP * SEGMENT, SKIP * SEGMENT):
            frames = r[s:s + SKIP * SEGMENT + 1:SKIP]
            rows.append(frames)
            acts.append(action[r[s:s + SKIP * SEGMENT]].reshape(SEGMENT, -1))
    return LanceFrames(np.concatenate(rows)), np.stack(acts), len(rows), SEGMENT + 1


def encode(name, encoder, device):
    out = registry.features(name, encoder)
    if out.exists():
        return
    frames, actions, episodes, length = corpus(name)
    if not registry.data(name, "rollouts.npz").exists():
        registry.data(name).mkdir(parents=True, exist_ok=True)
        io.savez(registry.data(name, "rollouts.npz"), actions=actions)
    model = encoders.load(encoder, device)
    z = encoders.encode(model, frames, batch_size=256).reshape(episodes, length, -1)
    io.save(dict(z=z, encoder=encoder, state_sha256=model.spec["state_sha256"]), out)


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("step", choices=["download", "encode"])
    p.add_argument("corpus", nargs="?")
    p.add_argument("encoder", nargs="?")
    a = p.parse_args()
    if a.step == "encode" and not (a.corpus and a.encoder):
        p.error("encode needs CORPUS and ENCODER")
    os.environ.setdefault("OGBENCH_DATASET_DIR", str(ROOT / "ogbench"))
    registry.run(a, [(a.step, None)], lambda _: download() if a.step == "download" else
                 encode(a.corpus, a.encoder, a.device))
