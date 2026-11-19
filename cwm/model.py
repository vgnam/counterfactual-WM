"""The counterfactual world model as one object: a frozen encoder, a one-frame factual predictor and a state readout.

    model = WorldModel("mae_cls", "fits/<fit>/fit.pt", "readouts/<dataset>/mae_cls/state/readout.pt")
    z, z_next = model.encode(frame), model.encode(next_frame)          # the observed transition under action a
    y = model.counterfactual(z, a, z_next, alternatives)               # readout transport for every alternative

Used by closed-loop planning and the boat teaser; everything runs on ``device`` and nothing is fitted here.
"""
import numpy as np
import stable_pretraining as spt
import torch

from cwm import encoders, io
from cwm.predictor import HistoryPredictor


class WorldModel:
    def __init__(self, encoder, fit, readout, device="cuda"):
        self.device = device
        self.encoder = encoders.load(encoder, device)
        s = self.encoder.spec
        self.mean = torch.tensor(s["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(s["std"], device=device).view(1, 3, 1, 1)
        fit = io.load(fit)
        meta = fit["meta"]
        if meta["history"] != 1:
            raise ValueError("a one-frame predictor is required")
        self.d, self.a = meta["feature_dim"], meta["action_dim"]
        self.cm, self.cs, self.scale = (fit[k].float().to(device) for k in ("cm", "cs", "scale"))
        self.net = HistoryPredictor(self.d, self.a, meta["hidden"], 1, torch.zeros(2, self.d + self.a)).to(device)
        self.net.load_state_dict(fit["predictor"])
        self.net.eval()
        head = io.load(readout)
        with torch.random.fork_rng(devices=[]):
            self.readout = spt.backbone.MLP(len(head["xm"]), head["hidden"])
        self.readout.load_state_dict(head["state_dict"])
        self.readout = self.readout.to(device).eval()
        self.xm, self.xs, self.ym, self.ys = (torch.as_tensor(np.asarray(head[k]), dtype=torch.float32, device=device)
                                              for k in ("xm", "xs", "ym", "ys"))

    @torch.no_grad()
    def encode(self, frame):
        """Features of one uint8 RGB frame (H, W, 3), with the float16 rounding of the stored features."""
        x = torch.as_tensor(np.asarray(frame)[None], device=self.device).permute(0, 3, 1, 2)
        return encoders.features(self.encoder, (x.float() / 255 - self.mean) / self.std).half().float()[0]

    @torch.no_grad()
    def predict(self, z, actions):
        """Predicted next features after ``z`` for a batch of actions (B, a)."""
        context = (torch.cat((z, torch.zeros(self.a, device=z.device))) - self.cm) / self.cs
        self.net.bank = torch.cat((torch.zeros_like(context)[None], context[None]))
        query = (actions - self.cm[self.d:]) / self.cs[self.d:]
        return z + self.scale * self.net(torch.cat((torch.ones(len(actions), 1, device=z.device), query), -1))

    @torch.no_grad()
    def decode(self, z):
        return self.readout((z - self.xm) / self.xs) * self.ys + self.ym

    def counterfactual(self, z, action, z_next, alternatives):
        """Readout transport: pi(z_next) + pi(mu(z, a')) - pi(mu(z, a)) for each alternative a'."""
        factual = self.decode(self.predict(z, action[None]))
        return self.decode(z_next) + self.decode(self.predict(z, alternatives)) - factual
