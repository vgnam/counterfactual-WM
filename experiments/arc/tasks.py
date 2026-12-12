"""The tasks of the ARC benchmark. Ten of robot control from dm_control and Gymnasium-Robotics, in five levels:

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

ODRL adds the four locomotion robots of the off-dynamics benchmark of Lyu et al. (2024), as Gymnasium has them
(HalfCheetah, Hopper, Walker2d, Ant; the last three do not end when the robot falls), and its shifts of the dynamics
as hidden quantities of an episode (``FAULTS``, cwm.sims.native): the friction of every geom and gravity, each a
multiple between 0.1 and 5, and ``kinematic``, the range of the joints ODRL restricts (``limited_joints``), a
fraction between 0.2 and 1 of the native one. ODRL sets a few fixed levels in these ranges; here an episode draws
its own. The state is positions and velocities, and the scored coordinates are those of the root.

HiddenPhys adds two tasks of a Franka Panda whose hidden quantity is a physical property of what the arm holds, each
with its own cell (experiments/arc/hiddenphys.py): the mass of a lifted cube and the force that frees a stiff door.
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
ODRL = dict(
    halfcheetah=dict(family="gym", task="HalfCheetah-v5", level=4, axes=[0, 1], steps=2, scored=[0, 1, 2],
                     limited_joints=["bthigh", "fthigh"]),
    hopper=dict(family="gym", task="Hopper-v5", level=4, axes=[0, 1], steps=10, scored=[0, 1, 2],
                limited_joints=["leg_joint"], make=dict(terminate_when_unhealthy=False)),
    walker=dict(family="gym", task="Walker2d-v5", level=4, axes=[0, 1], steps=10, scored=[0, 1, 2],
                limited_joints=["thigh_joint", "thigh_left_joint"], make=dict(terminate_when_unhealthy=False)),
    ant=dict(family="gym", task="Ant-v5", level=5, axes=[0, 1], steps=2, scored=[0, 1, 2],
             limited_joints=["ankle_1", "ankle_2", "ankle_3", "ankle_4"], make=dict(terminate_when_unhealthy=False)),
)
HIDDENPHYS = dict(      # ``cell``: the hidden quantity; ``reach``: metres of the gripper's target for a command of 1
    panda_lift=dict(family="hiddenphys", task="weight_sort", level=4, axes=[], steps=2, scored=[21, 22, 23],
                    cell="mass", reach=.05),
    panda_door=dict(family="hiddenphys", task="lock_or_stiff", level=3, axes=[], steps=2, scored=[21],
                    cell="breakaway", reach=.009),
)
NUMBER = {name: i for i, name in enumerate(sorted(TASKS) + list(ODRL) + list(HIDDENPHYS))}    # kept as tasks are added
TASKS.update(ODRL, **HIDDENPHYS)
FAULTS = dict(friction="friction", gravity="gravity", kinematic="joint_range")     # cell: mechanism of the plant


def spec(name, gain=1., seed=0, steps=None, fault=None):
    """A task with the gain fault of the dial or, with ``fault``, one of FAULTS (the commands are then exact). A
    task of HiddenPhys has its own hidden quantity only."""
    task = dict(TASKS[name])
    native, own = task.pop("steps"), task.get("cell")
    out = dict(DESIGN, **task, name=name, gain_fraction=gain, seed=seed, native_steps_per_transition=steps or native)
    return dict(out, mechanism=own or FAULTS[fault], disturbance_scale=1., axes=[]) if fault or own else out


def simulator(spec):
    """The simulator of a task; the tasks of HiddenPhys need the environment of ForceHarness."""
    if spec["family"] == "hiddenphys":
        import hiddenphys
        return hiddenphys.Task(spec)
    return Task(spec)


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
        if self.family in ("fetch", "hand"):     # no time limit: a warm-up and the episode can exceed it
            self.episode_env = Offsets(self.env) if spec.get("relative_control") else self.env

    def reset(self, seed, epsilon=None):
        """The start of an episode. The hidden quantity is not used: these warm-ups run without fault."""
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
        if self.family in ("dmc", "gym"):
            data = self.env.physics.data if self.family == "dmc" else self.env.data
            state = np.r_[data.qpos, data.qvel]
        else:
            state = np.asarray(self.last_ob["observation"], dtype=np.float64).copy()
        self.names = [f"state[{i}]" for i in range(len(state))]
        return state


TITLES = dict(
    reacher="A planar arm of two links that moves in a horizontal plane (DeepMind Control Suite, domain reacher).",
    cup="A cup that moves in a vertical plane, with a ball hanging from it on a string (DeepMind Control Suite, "
        "domain ball_in_cup).",
    finger="A planar finger of two links beside a body that turns freely on a hinge, which the finger can touch "
           "(DeepMind Control Suite, domain finger).",
    cheetah="A planar two-legged runner on flat ground, the half-cheetah (DeepMind Control Suite, domain cheetah).",
    quadruped="A four-legged robot on flat ground, each leg with four hinge joints (DeepMind Control Suite, domain "
              "quadruped).",
    fetch_reach="The Fetch robot arm with a two-finger gripper, in free space (Gymnasium-Robotics, FetchReach).",
    fetch_push="The Fetch robot arm with a two-finger gripper, and a block on a table (Gymnasium-Robotics, "
               "FetchPush). Before an episode starts, a scripted motion brings the closed gripper beside the block, "
               "at the height of the block.",
    fetch_pick="The Fetch robot arm with a two-finger gripper, and a block on a table (Gymnasium-Robotics, "
               "FetchPickAndPlace). Before an episode starts, a scripted motion grasps the block and lifts it by "
               "8 cm.",
    hand_reach="The Shadow Dexterous Hand, 24 joints driven by 20 actuators, in free space (Gymnasium-Robotics, "
               "HandReach).",
    hand_block="The Shadow Dexterous Hand, 24 joints driven by 20 actuators, holding a block on its palm "
               "(Gymnasium-Robotics, HandManipulateBlock).",
    halfcheetah="A planar two-legged runner on flat ground, the half-cheetah (Gymnasium, HalfCheetah).",
    hopper="A planar one-legged robot on flat ground, of a torso, a thigh, a leg and a foot (Gymnasium, Hopper).",
    walker="A planar two-legged walker on flat ground, each leg of a thigh, a leg and a foot (Gymnasium, Walker2d).",
    ant="A four-legged robot on flat ground, each leg with a hip and an ankle joint (Gymnasium, Ant).",
)
XYZ = ("x", "y", "z")
FETCH = ([f"gripper position {c} (m)" for c in XYZ],
         [f"{side} finger opening (m)" for side in ("right", "left")],
         [f"gripper velocity {c} (m per control step)" for c in XYZ],
         [f"{side} finger velocity (m per control step)" for side in ("right", "left")],
         [f"block position {c} (m)" for c in XYZ],
         [f"block position {c} relative to the gripper (m)" for c in XYZ],
         [f"block rotation, Euler angle {c} (rad)" for c in XYZ],
         [f"block velocity {c} relative to the gripper (m per control step)" for c in XYZ],
         [f"block angular velocity {c} (rad per control step)" for c in XYZ])


def describe(name, steps=None):
    """What the environment's documentation and model say about a task: the meaning and unit of every state and
    action coordinate, how an action becomes an actuator control, and the timing. Nothing about the fault."""
    if TASKS[name]["family"] == "hiddenphys":
        import hiddenphys
        return hiddenphys.describe(name, spec(name, steps=steps))
    import mujoco
    sim = Task(spec(name, steps=steps))
    try:
        model = sim.env.physics.model.ptr if sim.family == "dmc" else sim.env.model
        articulated = sim.family in ("dmc", "gym")
        named = lambda kind, i: mujoco.mj_id2name(model, kind, i).replace("robot0:", "")
        joint = lambda i: named(mujoco.mjtObj.mjOBJ_JOINT, i)
        if articulated:
            position, velocity = [], []
            control = sim.env.control_timestep() if sim.family == "dmc" else sim.env.dt
            for j in range(model.njnt):
                if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    position += [f"torso position {c} (m)" for c in XYZ] + [
                        f"torso orientation, quaternion {c}" for c in "wxyz"]
                    velocity += [f"torso velocity {c} (m/s)" for c in XYZ] + [
                        f"torso angular velocity {c}, in the torso frame (rad/s)" for c in XYZ]
                elif model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                    position.append(f"angle of the joint {joint(j)} (rad)")
                    velocity.append(f"angular velocity of the joint {joint(j)} (rad/s)")
                else:
                    position.append(f"position along the sliding joint {joint(j)} (m)")
                    velocity.append(f"velocity along the sliding joint {joint(j)} (m/s)")
            state, actions = position + velocity, []
            for i in range(model.nu):
                low, high = model.actuator_ctrlrange[i]
                on_joint = model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                if on_joint:
                    target = f"the joint {joint(model.actuator_trnid[i, 0])}"
                else:           # a fixed tendon: a weighted sum of joint angles
                    tendon = model.actuator_trnid[i, 0]
                    wraps = range(model.tendon_adr[tendon], model.tendon_adr[tendon] + model.tendon_num[tendon])
                    target = "the length " + " ".join(
                        f"{model.wrap_prm[w]:+g} x angle of {joint(model.wrap_objid[w])}" for w in wraps)
                if model.actuator_biasprm[i, 1]:
                    actions.append(f"position servo on {target}: the control is its target, in [{low:g}, {high:g}]")
                else:
                    slide = on_joint and model.jnt_type[model.actuator_trnid[i, 0]] == mujoco.mjtJoint.mjJNT_SLIDE
                    actions.append(f"motor on {target}: {'force' if slide else 'torque'} = "
                                   f"{model.actuator_gear[i, 0]:g} x control, control in [{low:g}, {high:g}]")
        else:
            control = model.opt.timestep * sim.env.n_substeps
            if sim.family == "fetch":
                gripper, fingers, velocity, finger_velocity, *block = FETCH
                state = gripper + (block[0] + block[1] + fingers + block[2] + block[3] + block[4] + velocity
                                   + finger_velocity if sim.env.has_object else fingers + velocity + finger_velocity)
                actions = [f"motion of the gripper along {c}: in every control step its target is set 0.05 m x "
                           "control away from its present position, control in [-1, 1]" for c in XYZ] + [
                    "fingers: a positive control opens them, a negative one closes them, control in [-1, 1]"]
            else:
                joints = [joint(j) for j in range(24)]
                state = [f"angle of the joint {j} (rad)" for j in joints] + [
                    f"angular velocity of the joint {j} (rad/s)" for j in joints]
                if name == "hand_reach":
                    state += [f"position {c} of the tip of the {finger} (m)" for finger in (
                        "first finger", "middle finger", "ring finger", "little finger", "thumb") for c in XYZ]
                else:
                    state += [f"block velocity {c} (m/s)" for c in XYZ] + [
                        f"block angular velocity {c} (rad/s)" for c in XYZ] + [
                        f"block position {c} (m)" for c in XYZ] + [f"block orientation, quaternion {c}" for c in "wxyz"]
                actions = []
                for i in range(model.nu):
                    driven, (low, high) = joint(model.actuator_trnid[i, 0]), model.actuator_ctrlrange[i]
                    pair = driven[2:] == "J1" and driven[:2] in ("FF", "MF", "RF", "LF")
                    what = f"the sum of the angles of {driven} and {driven[:-1]}0" if pair else f"the angle of {driven}"
                    actions.append(f"position servo on {what}: the control is its target, in "
                                   f"[{low:.3f}, {high:.3f}] rad")
        fixed = {int(i): v for i, v in sim.spec.get("fixed_actions", {}).items()}
        gain = sim.action_gain
        if sim.spec.get("relative_control"):
            mapping = (f"The control of actuator i is set again in every control step, to the present value of what "
                       f"it drives plus {gain:.3f} a[i] times half the width of its range, clipped to the range.")
        else:
            mapping = (f"The control of actuator i is the middle of its range plus {gain:.3f} a[i] times half the "
                       f"width of the range.")
        notes = [f"Every action coordinate lies in [{-sim.action_limit:g}, {sim.action_limit:g}]. " + mapping]
        notes += [f"a[{i}] is always {v:.4g}." for i, v in fixed.items()]
        notes.append(f"A control step of the environment lasts {control:g} s. One transition holds the action for "
                     f"{sim.steps} control steps, {sim.steps * control:g} s.")
        assert len(state) == len(sim.state()) and len(actions) == sim.action_dim
        return dict(title=TITLES[name], state=state, actions=actions, notes=notes)
    finally:
        sim.close()
