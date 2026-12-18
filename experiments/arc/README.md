# ARC 2.0 on HandReach

This first experiment ranks one-transition action effects using other logged
transitions from the same episode. It leaves the original ARC experiments and
their score files intact. It does not run an LLM or train a vision model.

From the repository root, use the project's Python environment. NumPy and
PyYAML suffice for the linear pool. Fitting written programs also uses SciPy.
If the three gain-dial datasets are missing, run
`python -m experiments.arc.gain_dial simulate --gain 0` and repeat with
`0.5` and `1` in the simulator environment.

```sh
python -m experiments.arc.arc2_dial select
python -m experiments.arc.arc2_dial score
python -m experiments.arc.arc2_dial score --programs --fit 614
python -m pytest tests/test_arc.py tests/test_arc2.py
```

- `select` reads only the logged states, commands and single executed outcomes
  in each `factual.npz`. It works without any population file. It rejects
  branched input. By default it fits on the first 512 episodes, then draws
  16 alternative commands per held-out episode using seed 0.
- `score` repeats selection and writes `selection.json` **before** opening
  `population.npz`. It scores all candidates on all disturbance draws and
  records the frozen choice plus outcome and action-effect R² in
  `evaluation.json`. The score uses the observed last step, with no prefix
  for abduction. Only draw 0 shares the fault of the population prefix.
- `--programs` fits existing trusted `llm/candidate_*.py` and
  `llm/repair_*.py` in the gain-dial format with the original ARC fitter.
  Use only sources written without access to the validation or test outcomes.
  Failed candidates are logged. The default pool uses nominal transport as
  incumbent. A separate program-only comparison uses the original candidate
  with the lowest factual validation MSE as incumbent. A failure at test time
  is recorded without changing the selection.
- Reports live in `outputs/arc/gain_dial/<cell>/arc2/<settings>/`.
  Use `--cell g100` for a single cell, `--root` for a different dataset,
  `--method ols` to disable lagged instruments, `--rank` for the temporal
  bridge and `--penalty 0` for an unpenalized comparison. A repeat with
  identical settings replaces the reports. Seed changes affect validation
  commands only, and do not create independent datasets.

## Estimator and assumptions

For randomized uniform wrist actions in [-0.45, 0.45], let
`phi(a) = [1, sqrt(3) * a / 0.45]`. Fit a shared affine reference using
lagged commands as instruments for the current state. This requires relevant
instruments with no direct association with the remaining error. In particular,
unmodeled carryover can invalidate the fit.

In a validation episode, the four context transitions estimate random
coefficients by averaging outer products of phi and the reference residual.
Multiply by `phi(alternative) - phi(executed)` and add the nominal contrast.
This proxy targets a persistent linear action response under randomized
commands. The final observed outcome enters the candidate predictions only.

For each candidate, subtract the incumbent's squared proxy loss within each
query. Average queries within each episode, then rank by the mean paired
difference plus 2.5 estimated standard errors. Keep the incumbent unless a
challenger's score is strictly negative. Risk differences are unbiased only
if the proxy error is orthogonal to the difference in the predicted effects.
Disjoint windows do not guarantee this, especially when the last state encodes
the context. The penalty is exploratory. It gives no guarantee under proxy
bias, multiple comparisons or adaptive reuse of validation data for repairs.

The linear pool uses cross-time moments of the feature-residual outer
products. It compares a diagonal, full PSD and rank-one covariance with a
temporal estimate `C1 @ pinv(C2) @ C1` truncated to the requested rank.
The latter estimates a same-time signal covariance under a stationary linear
latent process with full-rank loadings on the signal subspace, invertible
latent dynamics and white observation errors. This concerns second moments.
Fresh hidden components cannot be identified from lags alone. The script skips
an unsupported rank and records the singular values. The prefix proxy still
assumes persistence, so time-varying faults need a separate validation study.

## Development check

With the existing 768-episode wrist datasets, `--programs --fit 614` and
default settings, the mixed pool selected nominal, rank-one and candidate 0
at 0%, 50% and 100% gain respectively. Their outcome R² values were 0.9866,
0.9929 and 0.9868. The program-only comparison retained the factual incumbent
in all three cases. These results depend on the local generated programs and
use the same development data as the earlier pilot. They do not establish
superiority over ARC 1.0 or validate multi-step program repair.
