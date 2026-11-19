"""The simulators of the paper's benchmarks, behind one interface.

``make(spec)`` returns a simulator for a configuration of ``experiments/configs/sims`` (``cwm.registry.simulator``):
native Gymnasium/dm_control/SoftGym/highway-env environments (``cwm.sims.native``: HandReach, FetchReach,
Ball-in-Cup, PassWater, Racetrack) or the controller simulators (``cwm.sims.controller``: BlueROV2, Push-T). A
simulator exposes

    names, action_dim, action_limit, done, field (cwm.sims.fields)
    reset(seed) -> state            the native reset of episode ``seed``
    state() -> state                the current state
    step(action, eps) -> state      one transition under the physical disturbance eps
    query(action, eps) -> state     the scored transition (it may differ in duration, see ``query_*`` settings)
    render() -> uint8 (H, W, 3)
    behavior_action(t, rng)         the collection policy at prefix step t
    fix_actions(actions)            declared fixed action components (Fetch gripper)
    target(state)                   the recorded physical coordinates of a state
    epsilon(driver)                 the physical disturbance of a Gaussian driver
    location(state, t)              where the disturbance field is evaluated
    close()

Each family needs its own packages (README, "Simulators"); importing this module needs only numpy.
"""


def resolve(spec):
    """Spread the declared ``benchmark_design`` over the simulator settings it controls (idempotent)."""
    import copy
    spec = copy.deepcopy(spec)
    d = spec.get("benchmark_design")
    if d is None:
        return spec
    spec.update(innovation_variance=d["iid_fraction"], action_gain=d["action_gain"], field_time_only=True,
                native_steps_per_transition=d["native_steps_per_transition"],
                field_time_scale_steps=d["temporal_smoothness_steps"])
    if "controller" in spec:
        c = spec["controller"]
        c.update(controller_bias_scale=d["disturbance_scale"], innovation_variance=d["iid_fraction"],
                 field_time_only=True, lengthscale=1., field_temporal_lengthscale=d["temporal_smoothness_steps"])
        if c["environment"] != "pusht":
            c.update(controller_step_repeats=1, native_step_repeats=1)
    else:
        spec["disturbance_scale"] = d["disturbance_scale"]
    spec["audit_coordinates"] = d["coordinate_groups"][d["primary_group"]]
    return spec


def make(spec):
    spec = resolve(spec)
    if "controller" in spec:
        from cwm.sims.controller import ControllerSimulator
        return ControllerSimulator(spec)
    from cwm.sims.native import NativeSimulator
    return NativeSimulator(spec)
