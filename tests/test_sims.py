"""The simulators reproduce the paper's data: the first two episodes of each collection match the checksums of the
archived paper data (sims_checksums.json). Each dataset runs only in its simulator's Python environment (README,
"Simulators"); elsewhere it is skipped. ``pytest -m sim tests/test_sims.py``."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cwm import registry
from cwm.sims import collect

CHECKSUMS = json.loads((Path(__file__).with_name("sims_checksums.json")).read_text())
NEEDS = dict(hand="gymnasium_robotics", fetch="gymnasium_robotics", cup="dm_control", passwater="softgym",
             racetrack="highway_env", bluerov="mujoco", pusht="pymunk")


@pytest.mark.sim
@pytest.mark.parametrize("name", sorted(CHECKSUMS))
def test_collection_matches_the_paper_data(name, tmp_path):
    module = NEEDS[registry.dataset(name)["simulator"]]
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed in this environment")
    collect.collect(registry.simulator(name), tmp_path / name, 0, 2)
    r = np.load(tmp_path / name / "rollouts.npz")
    got = {k: hashlib.sha256(np.ascontiguousarray(np.asarray(r[k], dtype=np.float64)).tobytes()).hexdigest()
           for k in ("physical", "actions", "epsilon")}
    assert got == CHECKSUMS[name]
