"""The controller simulators: BlueROV2 (cwm.sims.bluerov) and Push-T (cwm.sims.pusht).

The disturbance eps = s tanh(driver) is a bounded bias of the normalized command, held for the
``native_steps_per_transition`` native steps of a transition (BlueROV2: +eps, -eps, ... on the five thrust axes;
Push-T: +eps, -eps on the goal position). The behavior policy is the native task controller (the BlueROV2 goal-seeking
controller, the Push-T diffusion policy) with Gaussian exploration, replaced by a uniform command with probability
``policy_uniform_probability``. A BlueROV2 episode ends when the vehicle reaches the goal or after 100 native steps;
later transitions then leave the state unchanged.
"""
import numpy as np

from cwm.sims.fields import EpisodeField


class ControllerSimulator:
    def __init__(self, spec):
        cfg = spec["controller"]
        self.spec, self.gain, self.steps = spec, float(spec["action_gain"]), spec["native_steps_per_transition"]
        self.scale, self.action_limit = cfg["controller_bias_scale"], cfg["controller_action_limit"]
        if cfg["environment"] == "pusht":
            from cwm.sims.pusht import PushT
            self.sim = PushT(spec)
        else:
            from cwm.sims.bluerov import BlueROV
            self.sim = BlueROV(cfg["camera_config"])
        self.names, self.action_dim = self.sim.names, self.sim.action_dim
        scale = self.sim.state_scale     # the field is a function of time only: index len(scale) of (state, t)
        self.field = EpisodeField(spec["seed"], np.r_[scale, cfg["field_temporal_lengthscale"] / cfg["lengthscale"]],
                                  [len(scale)])
        self.reset(spec["seed"])

    def reset(self, seed):
        self.current, self.elapsed, self.done = self.sim.reset(seed), 0, False
        return self.current.copy()

    def state(self):
        return self.current.copy()

    def step(self, action, eps):
        command = self.gain * np.asarray(action)
        for _ in range(self.steps):
            if self.done:
                break
            self.current, self.done = self.sim.advance(self.current, command, float(eps), self.elapsed)
            self.elapsed += 1
        return self.current.copy()

    def query(self, action, eps):
        """The scored transition: ``query_native_steps_per_transition`` native steps if declared, else a step."""
        steps, self.steps = self.steps, self.spec.get("query_native_steps_per_transition", self.steps)
        try:
            return self.step(action, eps)
        finally:
            self.steps = steps

    def render(self):
        return self.sim.render().copy()

    def behavior_action(self, t, rng):
        mean = self.sim.behavior_mean(self.current, self.gain, self.action_limit)
        action = np.clip(mean + rng.normal(scale=self.spec.get("policy_exploration", .03), size=self.action_dim),
                         -self.action_limit, self.action_limit)
        if rng.random() >= self.spec.get("policy_uniform_probability", 0.):
            return action
        return rng.uniform(-self.action_limit, self.action_limit, self.action_dim)

    def fix_actions(self, actions):
        return actions

    def target(self, state):
        return self.sim.target(state)

    def epsilon(self, driver):
        return self.scale * np.tanh(driver)

    def location(self, state, t):
        return np.r_[self.sim.coordinates(state), t]

    def close(self):
        self.sim.close()
