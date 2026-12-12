"""Native simulators with an episode disturbance: HandReach and FetchReach (gymnasium-robotics), Ball-in-Cup
(dm_control), PassWater (SoftGym) and Racetrack (highway-env). The environments are used unchanged; the disturbance
enters through the command or the plant:

    actuator_bias        normalized command a + s eps d, d = +-1 on the declared axes
    actuator_affine      the bias grows with the command: a + s eps d ((1 - g) + g a / (k limit))   (gain-fault dial)
    position_goal_bias   the biased command is a goal position, tracked by a proportional step   (Fetch, PassWater)
    lane_goal_bias       the biased command is a lateral lane offset, tracked by the native lane controller (Racetrack)
    body_force           a world-frame force eps F on one body during the transition    (external load)
    joint_damping        joint damping scaled by 1 + eps s d                              (plant parameter)
    friction, gravity    every friction coefficient of every geom, or gravity, times a multiple in ODRL's range:
                         10^v for v < 0 and 5^v for v > 0, v = s eps (0.1 to 5 for s = 1)
    joint_range          the range of the ``limited_joints`` scaled by 0.6 + 0.4 v (0.2 to 1, ODRL's kinematic
                         shift), about zero or, for a range that excludes zero, about its bound nearest zero

eps = tanh(driver) is held for ``native_steps_per_transition`` native steps. Python 3.7 compatible (PassWater).
"""
from contextlib import contextmanager

import numpy as np

from cwm.sims.fields import native_field

COMMAND = {"actuator_bias", "actuator_affine", "position_goal_bias", "lane_goal_bias"}
PLANT = {"joint_damping", "body_force", "friction", "gravity", "joint_range"}


class NativeSimulator:
    def __init__(self, spec):
        self.spec = spec
        self.action_gain = float(spec.get("action_gain", 1.))
        self.steps = spec.get("native_steps_per_transition", 1)
        self.action_limit = float(spec.get("action_limit", 0.35))
        self.scale = float(spec.get("disturbance_scale", 0.65))
        self.mechanism = spec.get("mechanism", "actuator_bias")
        self.gain_fraction = spec.get("gain_fraction")
        if self.gain_fraction is not None:
            self.affine_reference = self.action_gain * self.action_limit
        self.family, self.seed = spec["family"], int(spec["seed"])
        if self.family in {"fetch", "hand"}:
            import gymnasium as gym
            import gymnasium_robotics
            gym.register_envs(gymnasium_robotics)
            kwargs = dict(render_mode="rgb_array", width=224, height=224)
            if "camera_config" in spec:
                kwargs["default_camera_config"] = spec["camera_config"]
            self.env = gym.make(spec["task"], **kwargs).unwrapped
            limit = gym.spec(spec["task"]).max_episode_steps
            self.episode_env = self.env if limit is None else gym.wrappers.TimeLimit(self.env, max_episode_steps=limit)
        elif self.family == "dmc":
            from dm_control import suite
            domain, task = spec["task"].split("/")
            self.env = suite.load(domain, task, task_kwargs={"random": self.seed})
        elif self.family == "gym":
            import gymnasium as gym
            self.env = gym.make(spec["task"], render_mode="rgb_array", width=224, height=224,
                                **spec.get("make", {})).unwrapped
            self.episode_env = self.env
        elif self.family == "highway":
            import gymnasium as gym
            import highway_env  # noqa: F401 (registers the environments)
            self.env = gym.make(spec["task"], render_mode="rgb_array", config={
                "screen_width": 224, "screen_height": 224, "offscreen_rendering": True}).unwrapped
            self.env.render_mode = "rgb_array"
            self.episode_env = self.env
        else:
            import random
            from softgym.registered_env import SOFTGYM_ENVS, env_arg_dict
            np.random.seed(self.seed)
            random.seed(self.seed)
            kwargs = dict(env_arg_dict[spec["task"]])
            kwargs.update(observation_mode="key_point", camera_width=224, camera_height=224,
                          num_variations=spec.get("variations", 4), use_cached_states=False, save_cached_states=False)
            self.env = SOFTGYM_ENVS[spec["task"]](**kwargs)
            if spec.get("consistent_glass_boundary", False):
                self._native_glass_step, self.env._step = self.env._step, self._glass_step
        self.reset(self.seed)
        box = self.env.action_spec() if self.family == "dmc" else self.env.action_space
        self.low, self.high = (np.asarray(box.minimum if self.family == "dmc" else box.low).ravel(),
                               np.asarray(box.maximum if self.family == "dmc" else box.high).ravel())
        self.action_dim = self.low.size
        self.direction = np.zeros(self.action_dim)
        axes = spec.get("axes", list(range(self.action_dim)))
        self.direction[axes] = [(-1.0) ** i for i in range(len(axes))]
        if self.mechanism in PLANT:
            self._plant(axes)
        if spec.get("behavior_policy") == "cup_pretrained_ddpg":
            self._load_cup_policy()
        self.field = native_field(spec, len(self.state()))

    def _load_cup_policy(self):
        import hashlib
        from gymnasium import spaces
        from huggingface_hub import hf_hub_download
        from stable_baselines3 import DDPG
        c = self.spec["behavior_checkpoint"]
        path = hf_hub_download(c["hub"], c["file"], revision=c["revision"])
        if hashlib.sha256(open(path, "rb").read()).hexdigest() != c["sha256"]:
            raise ValueError("Ball-in-Cup behavior checkpoint differs from the pinned file")
        self.policy = DDPG.load(path, device="cpu", custom_objects={
            "observation_space": spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32),
            "action_space": spaces.Box(-1., 1., (2,), dtype=np.float32), "action_noise": None})
        self.policy.policy.set_training_mode(False)
        self.policy.policy.requires_grad_(False)

    def _plant(self, axes):
        import mujoco
        model, data = ((self.env.physics.model.ptr, self.env.physics.data.ptr) if self.family == "dmc" else
                       (self.env.model, self.env.data))
        self.plant_model, self.plant_data = model, data
        if self.mechanism == "joint_damping":
            self.plant_dofs = np.array([model.jnt_dofadr[model.actuator_trnid[a, 0]] for a in axes])
            self.plant_signs = self.direction[axes]
            self.nominal_damping = model.dof_damping[self.plant_dofs].copy()
        elif self.mechanism == "body_force":
            self.plant_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.spec["force_body"])
            self.force_vector = np.asarray(self.spec["force_vector"], dtype=float)
        elif self.mechanism == "joint_range":
            self.plant_joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                                 for name in self.spec["limited_joints"]]
            self.nominal = model.jnt_range[self.plant_joints].copy()
            nearest = np.where(np.abs(self.nominal[:, :1]) < np.abs(self.nominal[:, 1:]), self.nominal[:, :1],
                               self.nominal[:, 1:])
            self.anchor = np.where(self.nominal[:, :1] * self.nominal[:, 1:] < 0, 0., nearest)
        else:
            self.nominal = (model.geom_friction if self.mechanism == "friction" else model.opt.gravity).copy()

    @contextmanager
    def _disturbed_plant(self, value):
        """The disturbed plant for one native step; the nominal plant is restored afterwards."""
        model, multiple = self.plant_model, (5. if value > 0 else 10.) ** value
        if self.mechanism == "joint_damping":
            model.dof_damping[self.plant_dofs] = self.nominal_damping * (1 + value * self.plant_signs)
        elif self.mechanism == "body_force":
            self.plant_data.xfrc_applied[self.plant_body, :3] = value * self.force_vector
        elif self.mechanism == "joint_range":
            model.jnt_range[self.plant_joints] = self.anchor + (.6 + .4 * value) * (self.nominal - self.anchor)
        elif self.mechanism == "friction":
            model.geom_friction[:] = self.nominal * multiple
        else:
            model.opt.gravity[:] = self.nominal * multiple
        try:
            yield
        finally:
            if self.mechanism == "joint_damping":
                model.dof_damping[self.plant_dofs] = self.nominal_damping
            elif self.mechanism == "body_force":
                self.plant_data.xfrc_applied[self.plant_body, :3] = 0.0
            elif self.mechanism == "joint_range":
                model.jnt_range[self.plant_joints] = self.nominal
            elif self.mechanism == "friction":
                model.geom_friction[:] = self.nominal
            else:
                model.opt.gravity[:] = self.nominal

    def _glass_step(self, action):
        """PassWater moves the glass shapes before clipping its reported position; clip first, so the simulated
        geometry agrees with the reported position (the action support is unchanged)."""
        action = np.asarray(action, dtype=np.float64).copy()
        dx = np.clip(action[0], self.env.action_space.low[0], self.env.action_space.high[0])
        action[0] = np.clip(self.env.glass_x + dx, self.env.min_x, self.env.max_x) - self.env.glass_x
        return self._native_glass_step(action)

    def reset(self, seed):
        self.done = False
        np.random.seed(seed)
        if self.family == "dmc":
            self.env.task._random = np.random.RandomState(seed)
            self.last_ob = self.env.reset().observation
        elif self.family == "hand":
            import mujoco
            self.episode_env.reset(seed=seed)
            mujoco.mj_forward(self.env.model, self.env.data)
            if hasattr(self.env, "_render_callback"):
                self.env._render_callback()
            self.last_ob = self.env._get_obs()
        elif self.family == "softgym":
            self.last_ob = self.env.reset(config_id=(seed - self.seed) % self.spec.get("variations", 4))
            if "camera_config" in self.spec:
                self.env.update_camera(self.env.camera_name, dict(self.spec["camera_config"], width=224, height=224))
        else:
            self.last_ob = self.episode_env.reset(seed=seed)[0]
        return self.state()

    def state(self):
        if self.family == "hand":
            tips = np.asarray(self.last_ob["achieved_goal"])
            self.names = ["qpos[%d]" % i for i in range(self.env.model.nq)] + [
                "fingertip_%d_%s" % (i // 3, "xyz"[i % 3]) for i in range(tips.size)]
            return np.r_[self.env.data.qpos.copy(), tips]
        if self.family == "softgym":
            self.names = ["glass_x", "glass_width", "glass_depth", "glass_height", "water_height",
                          "water_fraction_inside", "water_fraction_outside"]
            return np.asarray(self.env._get_obs()).copy()
        if self.family == "fetch":
            ix = [0, 1, 2, 3, 4, 5, 9, 10] if self.env.has_object else list(range(5))
            self.names = ["native_observation[%d]" % i for i in ix]
            return np.asarray(self.last_ob["observation"])[ix].copy()
        if self.family == "highway":
            vehicle = self.env.vehicle
            _, lateral = vehicle.lane.local_coordinates(vehicle.position)
            self.names = ["world_x", "world_y", "heading", "lane_lateral_offset"]
            return np.r_[vehicle.position, vehicle.heading, lateral]
        self.names = ["qpos[%d]" % i for i in range(len(self.env.physics.data.qpos))]
        return self.env.physics.data.qpos.copy()

    def target(self, state):
        return state

    def epsilon(self, driver):
        return np.tanh(driver)

    def location(self, state, t):
        return np.r_[state, t]

    def step(self, action, epsilon):
        action = self.action_gain * np.asarray(action)
        for _ in range(self.steps):
            state = self._native_step(action, epsilon)
        return state

    def query(self, action, epsilon):
        """The scored transition, optionally of another duration (``query_native_steps_per_transition``)."""
        steps, self.steps = self.steps, self.spec.get("query_native_steps_per_transition", self.steps)
        try:
            return self.step(action, epsilon)
        finally:
            self.steps = steps

    def _native_step(self, action, epsilon):
        if self.done:      # absorbing termination
            return self.state()
        action, eps = np.asarray(action), float(epsilon)
        if self.mechanism == "actuator_affine":
            normalized = action + self.scale * eps * self.direction * (
                (1 - self.gain_fraction) + self.gain_fraction * (action / self.affine_reference))
        elif self.mechanism in PLANT:
            normalized = action
        else:
            normalized = action + self.scale * eps * self.direction
        if self.mechanism == "position_goal_bias":
            center, radius, current = self.workspace()
            width = len(current)
            normalized = normalized.copy()
            normalized[:width] = .98 * (center + radius * normalized[:width] - current) / (2 * radius)
        if self.mechanism == "lane_goal_bias":
            normalized = self.lane_goal_control(float(normalized[0]))
        if np.max(np.abs(normalized)) > 1 + 1e-12:
            raise ValueError("the disturbed command left the native action range")
        actual = (self.low + self.high) / 2 + normalized * (self.high - self.low) / 2
        env = self.env if self.family in {"dmc", "softgym"} else self.episode_env
        if self.mechanism in PLANT:
            with self._disturbed_plant(self.scale * eps):
                result = env.step(actual)
        else:
            result = env.step(actual)
        if self.family == "dmc":
            self.last_ob, self.done = result.observation, result.last()
        else:
            self.last_ob = result[0]
            self.done = bool(result[2] or result[3]) if len(result) == 5 else bool(result[2])
        return self.state()

    def workspace(self):
        """Center, radius and current position of the goal-tracking workspace (Fetch gripper, PassWater glass)."""
        if self.family == "fetch":
            return (np.asarray(self.env.initial_gripper_xpos[:3]), float(self.env.target_range),
                    np.asarray(self.last_ob["achieved_goal"]))
        return (np.array([.5 * (self.env.min_x + self.env.max_x)]), .5 * (self.env.max_x - self.env.min_x),
                np.array([self.env.glass_x]))

    def lane_goal_control(self, goal):
        """Steering of the native lane controller towards a lateral offset of goal x half the lane width."""
        from highway_env.vehicle.controller import ControlledVehicle
        vehicle = self.env.vehicle
        lane = vehicle.lane
        longitudinal, lateral = lane.local_coordinates(vehicle.position)
        virtual = lane.position(longitudinal, lateral - .5 * lane.width_at(longitudinal) * goal)
        controller = ControlledVehicle(vehicle.road, virtual, heading=vehicle.heading, speed=vehicle.speed,
                                       target_lane_index=vehicle.lane_index)
        lo, hi = self.env.action_type.steering_range
        return np.array([2 * (controller.steering_control(vehicle.lane_index) - lo) / (hi - lo) - 1])

    def behavior_action(self, t, rng):
        """The collection policy: a task controller plus Gaussian exploration, uniform with a declared probability."""
        policy = self.spec["behavior_policy"]
        if policy == "fetch_reach":
            center, radius, _ = self.workspace()
            action = np.r_[(self.env.goal - center) / (radius * self.action_gain), 0.0] / self.action_limit
        elif policy == "cup_pretrained_ddpg":
            action, _ = self.policy.predict(np.concatenate([self.last_ob["position"], self.last_ob["velocity"]]),
                                            deterministic=True)
        elif policy == "lane_follow":
            action = np.zeros(1)      # the lane-goal command of the native lane follower is the lane centre
        elif policy == "hand_reach_ik":
            action = self._hand_ik() / self.action_limit
        else:      # water_transport
            center, radius, _ = self.workspace()
            action = (self.env.terminal_x - center) / (radius * self.action_gain * self.action_limit)
        action = self.fix_actions(np.clip(self.action_limit * action + rng.normal(
            scale=self.spec.get("policy_exploration", 0.03), size=self.action_dim), -self.action_limit,
            self.action_limit))
        probability = self.spec.get("policy_uniform_probability", 0.0)
        if probability and rng.random() < probability:
            action = self.fix_actions(rng.uniform(-self.action_limit, self.action_limit, self.action_dim))
        return action

    def _hand_ik(self):
        """Damped least-squares fingertip IK towards the goal, as normalized joint-position targets."""
        import mujoco
        from gymnasium_robotics.envs.shadow_dexterous_hand.reach import FINGERTIP_SITE_NAMES
        model, data = self.env.model, self.env.data
        jac = np.zeros((15, model.nv))
        for i, name in enumerate(FINGERTIP_SITE_NAMES):
            mujoco.mj_jacSite(model, data, jac[3 * i:3 * i + 3], None,
                              mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name))
        error = self.env.goal - np.asarray(self.last_ob["achieved_goal"])
        desired = data.qpos + np.clip(jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(15), error), -0.15, 0.15)
        targets = []
        for i in range(self.action_dim):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i).replace(":A_", ":")
            target = desired[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]]
            if name.endswith(("FFJ1", "MFJ1", "RFJ1", "LFJ1")):
                target += desired[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name[:-1] + "0")]]
            targets.append(target)
        lo, hi = model.actuator_ctrlrange.T
        return 2 * (np.asarray(targets) - lo) / (hi - lo) - 1

    def fix_actions(self, action):
        for index, value in self.spec.get("fixed_actions", {}).items():
            action[..., int(index)] = value
        return action

    def render(self):
        if self.family == "highway":
            if self.env.viewer is None:
                self.env.render()
            self.env.viewer.enabled = True
            return self.env.render().copy()
        if self.family == "dmc":
            return self.env.physics.render(height=224, width=224, camera_id=self.spec.get("camera_id", 0))
        return self.env.render()[..., :3].copy()

    def close(self):
        self.env.close()
