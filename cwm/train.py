"""Supervised fitting on cached frozen features: stable-pretraining runs the loop.

``fit`` is the one training path of the repository (predictors, readouts and the conditional-mean checks). The
caller supplies a model, inputs, targets and the fitting/validation rows; stable-pretraining owns sampling,
optimization, validation, checkpointing and requeue. The checkpoint with the lowest held-out loss is restored, then the
checkpoints are deleted (the caller saves the fitted model).
"""
import shutil
from pathlib import Path

import lightning as pl
import numpy as np
import stable_pretraining as spt
import torch
from stable_pretraining.forward import supervised


class Rows(spt.data.FromTorchDataset):
    """Tensor rows fetched one batch at a time through spt's ``Subset.__getitems__`` (one index per batch instead of
    one dict per sample, which made large corpora input-bound). Batches hold the same values as the per-sample path."""

    def __getitems__(self, indices):
        index = torch.as_tensor(np.asarray(indices, dtype=np.int64))
        return dict(zip(self.names, self.dataset[index]), sample_idx=index)


def fit(model, x, y, *, rows, held, steps, batch_size, lr, weight_decay, seed, out, device="cpu",
        validation_interval, shuffle_validation=False, clip=10., resume=None):
    """Fit ``model`` to (x[rows], y[rows]) with AdamW and squared loss; select on (x[held], y[held]).

    Returns the selected step, its held-out loss and the stable-pretraining run directory. ``model`` is left on
    ``device`` in eval mode with the selected weights."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    spt.set(cache_dir=str(out), requeue_checkpoint_every_n_steps=1000)
    dataset = Rows(torch.utils.data.TensorDataset(x.detach().cpu(), y.detach().cpu()), names=["image", "label"])
    batched = dict(num_workers=0, collate_fn=lambda batch: batch)      # Rows returns whole batches
    train = spt.data.Subset(dataset, rows.detach().cpu().numpy())
    sampler = spt.data.RepeatedRandomSampler(train, n_views=1, replacement=False, seed=seed)
    loader = torch.utils.data.DataLoader(train, batch_size=min(batch_size, len(train)), sampler=sampler, **batched)
    held = held.detach().cpu()
    if shuffle_validation:
        held = held[torch.randperm(len(held), generator=torch.Generator().manual_seed(seed + 3167))]
    val = torch.utils.data.DataLoader(spt.data.Subset(dataset, held.numpy()), batch_size=batch_size, **batched)
    module_args = dict(forward=supervised, backbone=model, classifier=torch.nn.Identity(),
                       supervised_loss=torch.nn.MSELoss(),
                       optim={"optimizer": {"type": "AdamW", "lr": lr, "weight_decay": weight_decay}})
    module = spt.Module(**module_args)
    best = pl.pytorch.callbacks.ModelCheckpoint(monitor="validate/loss", mode="min", filename="best-{step}",
                                                save_last=True, save_top_k=1, save_on_train_epoch_end=False)
    manager = spt.Manager(module=module, data=spt.data.DataModule(train=loader, val=val), seed=seed,
        ckpt_path=resume, weights_only=False, trainer=pl.Trainer(
            default_root_dir=str(out), accelerator="gpu" if str(device).startswith("cuda") else "cpu", devices=1,
            precision="64-true" if x.dtype == torch.float64 else "32-true", max_steps=int(steps), max_epochs=-1,
            check_val_every_n_epoch=None, val_check_interval=validation_interval, num_sanity_val_steps=0,
            gradient_clip_val=clip, enable_checkpointing=True, callbacks=[best], enable_progress_bar=False,
            log_every_n_steps=max(1, min(steps, 50))))
    manager()
    if not best.best_model_path:
        raise RuntimeError("no validation checkpoint was selected")
    restored = spt.Module.load_from_checkpoint(best.best_model_path, map_location="cpu", weights_only=False,
                                               **module_args)
    if restored.backbone is not model:
        raise RuntimeError("the restored checkpoint must update the fitted model in place")
    step = int(torch.load(best.best_model_path, map_location="cpu", weights_only=False)["global_step"])
    manager.validate()
    shutil.rmtree(Path(best.best_model_path).parent)   # the selected weights are in ``model``; checkpoints are large
    model.to(device).eval()
    return dict(selected_step=step, selected_validation_loss=float(best.best_model_score),
                validation_loss=float(manager._trainer.callback_metrics["validate/loss"]), steps=int(steps),
                run=str(out))
