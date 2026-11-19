"""Counterfactual world models: frozen pretrained encoders, a factual predictor, and readout transport.

    z_cf(a') = z_{t+1} + mu(H_t, a') - mu(H_t, a_t)        (residual transport, ``cwm.counterfactual``)

``cwm.encoders`` loads the frozen checkpoints, ``cwm.predictor`` fits mu on factual transitions with
stable-pretraining, ``cwm.readout`` fits the physical readouts, ``cwm.evaluate`` scores counterfactual queries and
``cwm.sims`` holds the simulators that generate the paper's data.
"""
