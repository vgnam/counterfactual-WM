"""Two tasks of HiddenPhys (ForceHarness, arXiv 2611.21099) as tasks of experiments/arc/tasks.py: a Franka Panda of
robosuite under operational-space control, and a physical property that cannot be seen, hidden in an episode.

    panda_lift   weight_sort     the mass of the held cube, 0.3 x 2^eps kg (the benchmark has 0.15 and 0.60 kg)
    panda_door   lock_or_stiff   the force at the handle that frees a stiff door, 8.5 + 2.5 eps N (the benchmark draws
                                 it in 6 to 11 N); once free, the hinge has a friction of half that force

The scene, the controller (stiffness 150), the set-up motion and the mechanics of the door are the benchmark's own
(forceharness.hiddenphys.tasks); the set-up, the scripted grasp and lift of the cube or the grasp of the handle,
runs under the hidden quantity of the episode. An action is a displacement of the gripper's position target,
``reach`` m x command in every control step; the gripper keeps its orientation and stays closed. The door's reach
is small, 3.4 mm at most: larger steps put far more than the benchmark's damage line of 15 N on the handle and free
every door at once. Half of the benchmark's doors are locked; here every door is a stiff one. The state has no
force: the hidden quantity shows in how the arm and the object move.

ForceHarness needs robosuite 1.5 and its own MuJoCo, so these tasks are simulated in its environment:

    PYTHONPATH=.:experiments/arc <forceharness>/.venv/bin/python experiments/arc/horizon.py simulate \
        --task panda_lift panda_door --set factual population corpus --workers 16
"""
import numpy as np

ARM = [f"robot0_joint{i}" for i in range(1, 8)]
FINGERS = ["gripper0_right_finger_joint1", "gripper0_right_finger_joint2"]
GRIP = "gripper0_right_grip_site"
XYZ = ("x", "y", "z")
TITLES = dict(
    panda_lift="A Franka Panda robot arm with a two-finger gripper, holding a cube of 4 cm above a table (robosuite, "
               "Lift). Before an episode starts, a scripted motion grasps the cube on the table and lifts it by 10 cm.",
    panda_door="A Franka Panda robot arm with a two-finger gripper, holding the handle of a door that turns about a "
               "vertical hinge (robosuite, Door, without a latch). Before an episode starts, a scripted motion closes "
               "the gripper around the handle.",
)
PANDA = ([f"angle of the arm joint {i} (rad)" for i in range(1, 8)]
         + [f"angular velocity of the arm joint {i} (rad/s)" for i in range(1, 8)]
         + [f"position of the {side} finger along its slide (m)" for side in ("right", "left")]
         + [f"velocity of the {side} finger along its slide (m/s)" for side in ("right", "left")]
         + [f"gripper position {c}, the point between the fingers (m)" for c in XYZ])
OBJECT = dict(
    panda_lift=[f"cube position {c} (m)" for c in XYZ] + [f"cube orientation, quaternion {c}" for c in "wxyz"]
    + [f"cube velocity {c} (m/s)" for c in XYZ]
    + [f"cube angular velocity {c}, in the cube frame (rad/s)" for c in XYZ],
    panda_door=["angle of the door hinge (rad), 0 when the door is closed",
                "angular velocity of the door hinge (rad/s)"],
)


def describe(name, spec):
    """tasks.describe for these tasks, from the documentation of robosuite: nothing about the hidden quantity."""
    step, steps = .05, spec["native_steps_per_transition"]
    actions = [f"motion of the gripper along {c}: in every control step its position target is set "
               f"{spec['reach'] * spec['action_gain']:.4g} m x a away from its present position" for c in XYZ]
    notes = [f"Every action coordinate lies in [{-spec['action_limit']:g}, {spec['action_limit']:g}]. The operational-"
             "space controller of robosuite (OSC_POSE, stiffness kp = 150, critically damped) turns the target into "
             "joint torques. The orientation target of the gripper does not change and the fingers stay closed.",
             "Positions are in the world frame, z up.",
             f"A control step of the environment lasts {step:g} s. One transition holds the action for {steps} control "
             f"steps, {steps * step:g} s."]
    return dict(title=TITLES[name], state=PANDA + OBJECT[name], actions=actions, notes=notes)


class Task:
    """The interface of tasks.Task that horizon.simulate uses."""

    def __init__(self, spec):
        import mujoco
        from forceharness.backends.mujoco.env import ForceSim
        from forceharness.hiddenphys import tasks as benchmark
        from forceharness.primitives.library import Primitives
        self.spec, self.steps, self.benchmark = spec, spec["native_steps_per_transition"], benchmark
        self.action_dim, self.action_limit, self.action_gain = 3, spec["action_limit"], spec["action_gain"]
        self.task = benchmark.get_task(spec["task"])
        self.sim = ForceSim(self.task, seed=0, kp=150, render=False)
        self.primitives = lambda: Primitives(self.sim, interface="force",
                                             extra_tools=tuple(self.task.extra.get("extra_tools", ())))
        model, joint = self.sim.m, lambda name: mujoco.mj_name2id(self.sim.m, mujoco.mjtObj.mjOBJ_JOINT, name)
        joints = [joint(name) for name in ARM + FINGERS]
        assert min(joints) >= 0, "the joints of the Panda are not named as expected"
        self.q, self.v = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        if spec["name"] == "panda_lift":
            (free,) = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
            self.object_q = model.jnt_qposadr[free] + np.arange(7)
            self.object_v = model.jnt_dofadr[free] + np.arange(6)
            self.cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube_main")
            self.native = model.body_mass.copy(), model.body_inertia.copy(), model.body_subtreemass.copy()
        else:
            hinge = joint(self.sim.find_names("joint", "hinge")[0])
            self.object_q, self.object_v = model.jnt_qposadr[[hinge]], model.jnt_dofadr[[hinge]]
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, GRIP)
        assert self.site >= 0, "the site between the fingers is not named as expected"
        self.scratch, self.kinematics = mujoco.MjData(model), mujoco.mj_kinematics

    def epsilon(self, driver):
        return np.tanh(driver)

    def fix_actions(self, action):
        return action

    def hide(self, epsilon):
        """Set the hidden quantity of the benchmark's task."""
        sim = self.sim
        if self.spec["name"] == "panda_lift":
            # from the native model: sim.set_body_mass rescales the inertia the cube has, so that its result depends
            # on the masses the cube had before, in the last digits
            model, cube, (mass, inertia, subtree) = sim.m, self.cube, self.native
            model.body_mass[cube] = .3 * 2. ** epsilon
            model.body_inertia[cube] = inertia[cube] * model.body_mass[cube] / mass[cube]
            for body in (cube, 0):
                model.body_subtreemass[body] = subtree[body] + model.body_mass[cube] - mass[cube]
        else:
            door = sim._ls
            door["f_b"] = 8.5 + 2.5 * epsilon
            sim.task_state["label"] = "stiff"
            if sim.task_state["broke_free"]:
                sim.m.dof_frictionloss[door["dof"]] = self.benchmark.LS_KINETIC * door["f_b"] * door["r"]

    def reset(self, seed, epsilon=0.):
        """The scene of a seed and the benchmark's set-up motion, under the hidden quantity of the episode."""
        sim = self.sim
        sim.seed, sim._n_resets, sim.rng = int(seed) % 2 ** 22, 0, np.random.default_rng(seed)
        sim.set_kp(150.)
        sim.reset()
        self.hide(epsilon)
        move = self.primitives().call
        if self.spec["name"] == "panda_lift":       # the grasp of the benchmark's scripted expert
            from forceharness.baselines.expert import _pick_yaw
            scene = {thing["name"]: thing for thing in sim.scene()}
            (x, y, _), top = scene["cube"]["pos"], scene["table"]["top_z"]
            move("rotate_z", angle_deg=_pick_yaw(scene["cube"].get("yaw_deg", 0.), 90., 0.))
            move("move_to", x=x, y=y, z=top + .15)
            move("move_until_contact", direction=[0, 0, -1], max_dist=.2, f_threshold=3.)
            move("move_by", dx=0, dy=0, dz=.018)
            move("grasp")
            move("lift", height=.10, hold_time=1.)
        else:
            self.task.pregrasp_hook(sim, self.primitives())
        sim.set_kp(150.)
        return self.state()

    def step(self, action, epsilon):
        self.hide(epsilon)
        move = self.spec["reach"] * self.action_gain * np.asarray(action, dtype=float)
        for _ in range(self.steps):
            self.sim.step(move, None, 1.)
        return self.state()

    def state(self):
        data = self.sim.d
        self.scratch.qpos[:] = data.qpos          # the gripper's position at the present joint angles
        self.kinematics(self.sim.m, self.scratch)
        return np.r_[data.qpos[self.q[:7]], data.qvel[self.v[:7]], data.qpos[self.q[7:]], data.qvel[self.v[7:]],
                     self.scratch.site_xpos[self.site], data.qpos[self.object_q], data.qvel[self.object_v]]

    def close(self):
        self.sim.close()
