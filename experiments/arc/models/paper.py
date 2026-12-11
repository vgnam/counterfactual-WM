"""The world model of the paper: the repository's history predictor (cwm.predictor) on the pooled features of a
frozen encoder (cwm.encoders), read out to the wrist angles; with ``encoder=None``, the same predictor on the wrist
states themselves (no image, no readout; the wrist commands are then the only actions it reads).

The predictor keeps the lower held-out factual error of two weight decays, as experiments/arc/gain_dial.py does.
"""
from pathlib import Path

import numpy as np
import torch

from cwm import io, predictor

from . import PREFIX, WRIST, Readout, Set, World, fit_readout, quiet, split

DECAYS = (.3, 1e-4)


def embed(encoder, frames, device):
    """Pooled features (..., d) of uint8 frames (..., H, W, 3)."""
    from cwm import encoders
    flat = np.asarray(frames).reshape(-1, *frames.shape[-3:])
    return encoders.encode(encoder, flat).float().reshape(*frames.shape[:-3], -1)


def fit(out, root, *, history=1, steps=5000, seed=0, device="cuda", encoder="dinov2s_cls"):
    out = Path(out)
    quiet()
    data = Set(root, "corpus")
    rows = np.arange(len(data))
    states = torch.as_tensor(data.observations("states", rows, 0)).float()
    if encoder is None:
        z, readout = states, None
    else:
        from cwm import encoders
        frozen = encoders.load(encoder, device)
        z = torch.cat([embed(frozen, data.observations("frames", rows[i:i + 256], 0), device)
                       for i in range(0, len(rows), 256)])
        fit_rows, _ = split(len(data), seed)
        readout = Readout(z.shape[-1])
        readout.scale(z[fit_rows], states[fit_rows])
        generator = torch.Generator().manual_seed(seed)

        def batch(step):
            e = torch.as_tensor(fit_rows)[torch.randint(len(fit_rows), (256,), generator=generator)]
            t = torch.randint(z.shape[1], (256,), generator=generator)
            return z[e, t], states[e, t]
        fit_readout(readout, batch, steps, device=device).cpu()
    actions = torch.as_tensor(data.actions[:, :PREFIX + 1])
    actions = actions[..., WRIST] if encoder is None else actions
    fits = []
    for decay in DECAYS:
        folder = out / f"wd{decay:g}"
        if not (folder / "fit.pt").exists():
            predictor.fit(folder, z, actions, history=history, anchor_time=PREFIX, weight_decay=decay, steps=steps,
                          seed=seed, device=device)
        fits.append(io.load(folder / "fit.pt"))
    best = min(fits, key=lambda f: f["meta"]["held_mse"])
    held = best["validation_episodes"]
    predicted = predictor.predict(best, z[held, :PREFIX + 1], actions[held], actions[held, PREFIX:], device)[:, 0]
    wrist = predicted if readout is None else readout(predicted).detach()
    meta = dict(model="paper", encoder=encoder, history=history, steps=steps, seed=seed,
                weight_decay=best["meta"]["weight_decay"], selected_step=best["meta"]["selected_step"],
                fit_episodes=best["meta"]["fit_episodes"],
                held_mse=float((wrist - states[held, PREFIX + 1]).square().sum(-1).mean()))
    io.write_json(meta, out / "fit.json")
    io.save(dict(meta=meta, predictor=best, readout=None if readout is None else readout.state_dict(),
                 feature_dim=z.shape[-1]), out / "fit.pt")
    return meta


class Paper(World):
    def __init__(self, saved, device):
        self.meta, self.predictor, self.device = saved["meta"], saved["predictor"], device
        self.history, self.batch = saved["meta"]["history"], 256
        self.encoder = self.readout = None
        self.inputs = "states" if saved["meta"]["encoder"] is None else "frames"
        if self.inputs == "frames":
            from cwm import encoders
            self.encoder = encoders.load(saved["meta"]["encoder"], device)
            self.readout = Readout(saved["feature_dim"])
            self.readout.load_state_dict(saved["readout"])
            self.readout.eval()

    def latent(self, obs):
        return torch.as_tensor(obs).float() if self.encoder is None else embed(self.encoder, obs, self.device)

    @torch.no_grad()
    def wrist(self, z):
        return (z if self.readout is None else self.readout(z)).double().numpy()

    def read(self, obs, actions):
        return self.wrist(self.latent(obs[:, -1]))

    def predict(self, obs, actions, queries):
        own = (lambda x: x[..., WRIST]) if self.encoder is None else (lambda x: x)
        queries = own(torch.as_tensor(queries).float())
        commands = torch.cat((own(torch.as_tensor(actions).float()), queries[:, :1]), 1)   # the last is replaced
        return self.wrist(predictor.predict(self.predictor, self.latent(obs), commands, queries, self.device))


def load(out, device="cuda"):
    return Paper(io.load(Path(out) / "fit.pt"), device)
