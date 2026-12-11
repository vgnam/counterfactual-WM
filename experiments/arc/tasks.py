"""The ten tasks of the ARC benchmark: robot control from dm_control and Gymnasium-Robotics, in five levels.

    level                          dm_control          Gymnasium-Robotics
    1  free motion                 reacher             fetch_reach
    2  many joints, underactuated  cup                 hand_reach
    3  contact with one object     finger              fetch_push
    4  grasp, ground contact       cheetah             fetch_pick
    5  dexterous, legged in 3D     quadruped           hand_block

Every task has the same hidden quantity, the gain fault of the paper's dial (HandReach, lambda = 1): the commands use
38% of the actuator range, and those of the faulty ``axes`` are multiplied by 1 +- 1.59 eps, eps = tanh(N(0, 1)) held
for an episode. The environments are unchanged (cwm.sims.native); a ``Task`` only records a state with velocities
(positions and velocities of dm_control, the native observation of Gymnasium-Robotics), brings the two Fetch
tasks with an object to it by a scripted warm-up without fault (the gripper stops beside the block, fetch_push, or
grasps and lifts it, fetch_pick), and reads the commands of hand_block as offsets from the current joint positions,
so that the hand keeps the block. ``scored`` are the state coordinates in which counterfactuals are scored.
"""
import numpy as np

from cwm.sims.native import NativeSimulator

DESIGN = dict(action_limit=.45, action_gain=.8504663230227396, disturbance_scale=.6094797496324155,
              mechanism="actuator_affine")
CLOSED = -1 / DESIGN["action_gain"]          # the fixed gripper command that closes the Fetch fingers
HAND_CAMERA = dict(distance=.5, azimuth=55, elevation=-25., lookat=[1., .96, .14])
FETCH_CAMERA = dict(distance=1.5, azimuth=132, elevation=-20, lookat=[1.34, .75, .72])
TASKS = dict(
    reacher=dict(family="dmc", task="reacher/hard", level=1, axes=[0, 1], steps=8, scored=[0, 1]),
    cup=dict(family="dmc", task="ball_in_cup/catch", level=2, axes=[0, 1], steps=16, scored=[0, 1], camera_id=1),
    finger=dict(family="dmc", task="finger/spin", level=3, axes=[0, 1], steps=8, scored=[0, 1, 2]),
    cheetah=dict(family="dmc", task="cheetah/run", level=4, axes=[0, 1], steps=16, scored=[2, 3, 4]),
    quadruped=dict(family="dmc", task="quadruped/walk", level=5, axes=[0, 1], steps=8, scored=[7, 8, 9],
                   camera_id=2),
    fetch_reach=dict(family="fetch", task="FetchReachDense-v4", level=1, axes=[0, 1, 2], steps=4, scored=[0, 1, 2],
                     fixed_actions={"3": 0.}, camera_config=FETCH_CAMERA),
    hand_reach=dict(family="hand", task="HandReachDense-v3", level=2, axes=[0, 1], steps=4, scored=[0, 1],
                    camera_config=HAND_CAMERA),
    fetch_push=dict(family="fetch", task="FetchPushDense-v4", level=3, axes=[0, 1], steps=4, scored=[0, 1, 3, 4],
                    fixed_actions={"2": 0., "3": 0.}, warmup="push", camera_config=FETCH_CAMERA),
    fetch_pick=dict(family="fetch", task="FetchPickAndPlaceDense-v4", level=4, axes=[0, 1, 2], steps=4,
                    scored=[3, 4, 5], fixed_actions={"3": CLOSED}, warmup="pick", camera_config=FETCH_CAMERA),
    hand_block=dict(family="hand", task="HandManipulateBlockDense-v1", level=5, axes=[0, 1], steps=4,
                    scored=[0, 1, 54, 55, 56], relative_control=True, camera_config=HAND_CAMERA),
)


def spec(name, gain=1., seed=0):
    task = dict(TASKS[name])
    steps = task.pop("steps")
    return dict(DESIGN, **task, name=name, gain_fraction=gain, seed=seed, native_steps_per_transition=steps)


class Offsets:
    """A Shadow hand whose commands are offsets from its current joint positions (the native relative control of
    Gymnasium-Robotics does not run on MuJoCo 3)."""

    def __init__(self, env):
        import mujoco
        self.env, model, self.joints = env, env.model, []
        for i in range(model.nu):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i).replace(":A_", ":")
            names = [name] + ([name[:-1] + "0"] if name.endswith(("FFJ1", "MFJ1", "RFJ1", "LFJ1")) else [])
            self.joints.append([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                                for n in names])

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        low, high = self.env.model.actuator_ctrlrange.T
        held = np.array([self.env.data.qpos[j].sum() for j in self.joints])
        return self.env.step(np.clip(action + 2 * (held - low) / (high - low) - 1, -1, 1))


class Task(NativeSimulator):
    def __init__(self, spec):
        super().__init__(spec)
        if self.family != "dmc":                 # no time limit: a warm-up and the episode can exceed it
            self.episode_env = Offsets(self.env) if spec.get("relative_control") else self.env

    def reset(self, seed):
        super().reset(seed)
        if self.spec.get("warmup") == "push":
            block, gripper = self.last_ob["observation"][3:6], self.last_ob["observation"][:3]
            away = (gripper - block)[:2] / max(np.linalg.norm((gripper - block)[:2]), 1e-6)
            self._reach(np.r_[block[:2] + .055 * away, block[2]], 0., 15)
        elif self.spec.get("warmup") == "pick":
            block = self.last_ob["observation"][3:6].copy()
            self._reach(block + [0, 0, .08], 1., 15)
            self._reach(block, 1., 10)
            self._reach(block, -1., 8)
            self._reach(block + [0, 0, .08], -1., 10)
        return self._current()

    def _native_step(self, action, epsilon):
        super()._native_step(action, epsilon)
        return self._current()

    def _current(self):
        """The state, with the derived quantities of a Fetch simulation brought up to date. Fetch places its next
        command from body positions that are one substep old unless something has recomputed them (a render, or
        the blocked gripper of FetchReach and FetchPush); recomputing them after every step makes an episode the
        same with and without rendering."""
        if self.family == "fetch":
            import mujoco
            mujoco.mj_forward(self.env.model, self.env.data)
            self.last_ob = self.env._get_obs()
        return self.state()

    def _reach(self, point, fingers, steps):
        """Proportional native steps of the Fetch gripper towards a point, with a finger command."""
        for _ in range(steps):
            move = np.clip((point - self.last_ob["observation"][:3]) / .1, -1, 1)
            self.last_ob = self.env.step(np.r_[move, fingers].astype(np.float32))[0]

    def state(self):
        if self.family == "dmc":
            data = self.env.physics.data
            state = np.r_[data.qpos, data.qvel]
        else:
            state = np.asarray(self.last_ob["observation"], dtype=np.float64).copy()
        self.names = [f"state[{i}]" for i in range(len(state))]
        return state
