"""The factual world model: a causal history transformer on frozen frame embeddings.

``fit`` trains it on factual transitions only (stable-pretraining runs the loop, ``cwm.train``); ``predict``
evaluates a fit on observed prefixes and query actions. A fit predicts the normalized displacement
(z_{t+1} - z_t) / scale of the next embedding from the last ``history`` (embedding, action) tokens of its episode,
the last action being the query.
"""
import math
from pathlib import Path

import stable_pretraining as spt
import torch
from stable_pretraining.backbone.pos_embed import get_1d_sincos_pos_embed

from cwm import io, train


class HistoryPredictor(torch.nn.Module):
    """Attend over the observed (embedding, action) tokens; the last token carries the query action."""

    def __init__(self, feature_dim, action_dim, hidden, context_length, bank):
        super().__init__()
        if not hidden or len(set(hidden)) != 1 or hidden[0] % 4:
            raise ValueError("equal transformer widths divisible by four required")
        self.feature_dim, self.action_dim, self.context_length = feature_dim, action_dim, context_length
        self.register_buffer("bank", bank, persistent=False)
        self.register_buffer("position", get_1d_sincos_pos_embed(hidden[0], context_length).flip(0), persistent=False)
        self.projection = spt.backbone.MLP(feature_dim + action_dim, [hidden[0]])
        self.blocks = torch.nn.ModuleList(
            [spt.backbone.TransformerBlock(hidden[0], num_heads=4, mlp_ratio=1.) for _ in hidden])
        self.output = spt.backbone.MLP(hidden[0], [feature_dim])

    def forward(self, inputs):
        indices = inputs[:, :-self.action_dim].long()
        tokens = self.bank[indices].clone()
        tokens[:, -1, self.feature_dim:] = inputs[:, -self.action_dim:]   # the query action, never the logged one
        tokens = self.projection(tokens) + self.position
        padding = (indices == 0)[:, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, attn_mask=padding)
        return self.output(tokens[:, -1])


def history_indices(episodes, length, context):
    """Bank rows (1-based, 0 = padding) of the last ``context`` transitions of every transition of ``episodes``
    regular episodes of ``length`` consecutive transitions, right-aligned."""
    t = torch.arange(length).repeat(episodes)[:, None] - torch.arange(context - 1, -1, -1)
    rows = torch.arange(episodes).repeat_interleave(length)[:, None] * length + t + 1
    return torch.where(t >= 0, rows, 0)


def split_episodes(episodes, seed, fit_fraction=.8, limit=None):
    """Whole-episode split: fitting episodes, and the held-out half used for checkpoint selection.

    The other held-out half is reserved and never used. ``limit`` keeps the first N fitting episodes of the same
    permutation, so the held-out episodes do not change with N."""
    order = torch.randperm(episodes, generator=torch.Generator().manual_seed(seed))
    count = int(episodes * fit_fraction)
    fit_ids, held = order[:count].sort().values, order[count:].sort().values
    if limit is not None:
        if limit > count:
            raise ValueError(f"limit {limit} exceeds the {count} fitting episodes")
        fit_ids = order[:limit].sort().values
    half = torch.randperm(len(held), generator=torch.Generator().manual_seed(seed + 997))
    return fit_ids, held[half[len(half) // 2:]], held[half[:len(half) // 2]]


def fit(out, z, actions, *, history, anchor_time=None, anchor_only=False, hidden=(1024, 1024), steps=20000,
        batch_size=256, lr=3e-4, weight_decay=.3, seed=0, fit_episode_limit=None, validation_interval=100,
        device="cuda", resume=None):
    """Fit on factual episodes ``z`` (E, T+1, d) with actions (E, T, a); write ``out/fit.pt`` and ``out/fit.json``.

    Every transition of the fitting episodes is a training target (only those at ``anchor_time`` if
    ``anchor_only``); held-out validation uses the transitions at ``anchor_time`` (all if None)."""
    out = Path(out)
    if (out / "fit.pt").exists():
        raise FileExistsError(out / "fit.pt")
    episodes, length = actions.shape[:2]
    z0, z1 = z[:, :-1].reshape(-1, z.shape[-1]).float(), z[:, 1:].reshape(-1, z.shape[-1]).float()
    action = torch.as_tensor(actions).reshape(episodes * length, -1).float()
    episode, time = torch.arange(episodes).repeat_interleave(length), torch.arange(length).repeat(episodes)
    fit_ids, validation_ids, reserved_ids = split_episodes(episodes, seed, limit=fit_episode_limit)
    at_anchor = (time == anchor_time) if anchor_time is not None else torch.ones_like(time, dtype=torch.bool)
    rows = torch.where(torch.isin(episode, fit_ids) & (at_anchor if anchor_only else True))[0]
    held = torch.where(torch.isin(episode, validation_ids) & at_anchor)[0]
    # Standardize (embedding, action) tokens and scale displacements on the fitting rows only.
    context = torch.cat((z0, action), -1)
    cm, cs = context[rows].mean(0), context[rows].std(0).clamp_min(1e-4)
    context = (context - cm) / cs
    scale = (z1[rows] - z0[rows]).std(0).square().mean().sqrt().clamp_min(1e-4)
    inputs = torch.cat((history_indices(episodes, length, history).float(), context[:, -action.shape[-1]:]), -1)
    bank = torch.cat((torch.zeros_like(context[:1]), context))
    torch.manual_seed(seed)
    model = HistoryPredictor(z0.shape[-1], action.shape[-1], list(hidden), history, bank).to(device)
    run = train.fit(model, inputs, (z1 - z0) / scale, rows=rows, held=held, steps=steps, batch_size=batch_size,
                    lr=lr, weight_decay=weight_decay, seed=seed, out=out / "predictor", device=device,
                    validation_interval=validation_interval, shuffle_validation=True, resume=resume)
    if not math.isfinite(run["validation_loss"]):
        raise ValueError("nonfinite held-out factual loss")
    meta = dict(history=history, hidden=list(hidden), feature_dim=z0.shape[-1], action_dim=action.shape[-1],
                seed=seed, lr=lr, weight_decay=weight_decay, steps=steps, batch_size=batch_size,
                anchor_time=anchor_time, anchor_only=anchor_only, fit_episodes=len(fit_ids),
                fit_episode_limit=fit_episode_limit,
                validation_episodes=len(validation_ids), held_mse=run["validation_loss"] * float(scale.square()),
                **{k: run[k] for k in ("selected_step", "selected_validation_loss")})
    model.cpu()
    io.write_json(meta, out / "fit.json")
    io.save(dict(meta=meta, cm=cm, cs=cs, scale=scale, predictor=model.state_dict(), fit_episodes=fit_ids,
                 validation_episodes=validation_ids, reserved_episodes=reserved_ids), out / "fit.pt")   # last: done
    return meta


@torch.no_grad()
def predict(fit, prefix, commands, queries, device="cuda"):
    """Next embeddings for ``queries`` (N, k, a) after observed ``prefix`` embeddings (N, L, d) and the commands
    (N, L, a) executed from them (the last one is replaced by each query). Returns (N, k, d)."""
    fit = io.load(fit) if isinstance(fit, (str, Path)) else fit
    meta, cm, cs, scale = fit["meta"], fit["cm"], fit["cs"], fit["scale"]
    n, length, d = prefix.shape
    k, a = queries.shape[1:]
    context = (torch.cat((prefix.float(), commands.float()), -1).reshape(n * length, -1) - cm) / cs
    bank = torch.cat((torch.zeros_like(context[:1]), context)).to(device)
    last = history_indices(n, length, meta["history"]).reshape(n, length, -1)[:, -1]
    action = (queries.float() - cm[-a:]) / cs[-a:]
    inputs = torch.cat((last.float()[:, None].expand(n, k, -1), action), -1).reshape(n * k, -1)
    model = HistoryPredictor(d, a, meta["hidden"], meta["history"], bank).to(device).eval()
    model.load_state_dict(fit["predictor"])
    out = torch.cat([model(x.to(device)).cpu() for x in inputs.split(128)])
    return prefix[:, -1, None].float() + scale * out.reshape(n, k, d)


@torch.no_grad()
def predict_episodes(fit, z, actions, device="cuda"):
    """Factual predictions of every transition of regular episodes ``z`` (E, T+1, d) under their logged actions
    (E, T, a): the history of each transition is its episode's past, as in fitting. Returns (E, T, d)."""
    fit = io.load(fit) if isinstance(fit, (str, Path)) else fit
    meta, cm, cs, scale = fit["meta"], fit["cm"], fit["cs"], fit["scale"]
    episodes, length = actions.shape[:2]
    z0 = z[:, :-1].reshape(episodes * length, -1).float()
    action = torch.as_tensor(actions).reshape(episodes * length, -1).float()
    context = (torch.cat((z0, action), -1) - cm) / cs
    bank = torch.cat((torch.zeros_like(context[:1]), context)).to(device)
    inputs = torch.cat((history_indices(episodes, length, meta["history"]).float(), context[:, -action.shape[-1]:]), -1)
    model = HistoryPredictor(z0.shape[-1], action.shape[-1], meta["hidden"], meta["history"], bank).to(device).eval()
    model.load_state_dict(fit["predictor"])
    out = torch.cat([model(x.to(device)).cpu() for x in inputs.split(4096)])
    return (z0 + scale * out).reshape(episodes, length, -1)
