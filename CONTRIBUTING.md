# Contributing

Install as in the README and `pip install ruff==0.15.12`, then run `ruff check cwm experiments tests` and `pytest`
(CPU, a few minutes).
`pytest -m sim tests/test_sims.py` also checks the installed simulators against the paper's data.

Training, validation, optimizers, checkpointing and resumption come from
[stable-pretraining](https://github.com/galilai-group/stable-pretraining) through `cwm.train.fit`; please do not add
trainers, checkpoint managers or launchers that duplicate it. Reusable code belongs in `cwm/`, the commands of each
stage in `experiments/<stage>/`, and every experimental choice in `experiments/configs/`.

Keep the data boundary of the paper: predictors see frozen features, actions and episode membership only. Physical
states, disturbances and counterfactual outcomes are used by the readouts and the evaluator alone, and models are
selected on held-out factual error, never on counterfactual scores. A change to a simulator must keep
`tests/test_sims.py` passing, since the checksums there are those of the paper's data.
