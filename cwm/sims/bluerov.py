"""BlueROV2: 5-DOF underwater vehicle dynamics (coefficients from gokulp01/bluerov2_gym), rendered with MuJoCo.

State [x, y, z, pitch, yaw, vx, vy, vz, omega_y, omega_z]: world-frame position, pitch and yaw, body-frame velocities
and pitch and yaw rates. Five normalized controls (surge, sway, heave, yaw, pitch); one native step is 0.1 s. This is
the paper's configuration: no process noise and no current field, the goal fixed at (0, 6, -4), the decorated seafloor
of scene seed 0 with the BlueROV2 meshes of assets/bluerov2_meshes, and a world-oriented camera following the vehicle.
Python floats carry the arithmetic that NumPy 1.26 promoted to float64, so results do not depend on the NumPy version.
"""
import json
from pathlib import Path

import numpy as np

MESHES = Path(__file__).resolve().parents[2] / "assets" / "bluerov2_meshes"
GOAL = np.asarray((0.0, 6.0, -4.0), dtype=np.float32)
DT, BOUND, Z_LO, Z_HI = 0.1, 14.0, -14.0, 0.0
A = dict(vx=-0.5265, vy=-0.5357, vz=-1.0653, vw=-4.2579, vx2=-1.1984, vy2=-5.1626, vz2=-1.76e-5, vw2=-2.48e-8,
         vyw=-0.5350, vwx=-1.2633, vxy=-0.9808, p=-2.0)          # damping and coupling
B = dict(vx=1.2810, vy=0.9512, vz=0.7820, vw=2.6822, p=1.5)      # control gains
RESTORE = 4.0                                                     # pitch restoring torque
NAMES = ["x", "y", "z", "sin_pitch", "cos_pitch", "sin_yaw", "cos_yaw", "body_velocity_x", "body_velocity_y",
         "body_velocity_z", "body_angular_velocity_y", "body_angular_velocity_z"]


def wrap(a):
    return float(((a + np.pi) % (2.0 * np.pi)) - np.pi)


def goal_command(state, goal):
    """The velocity-feedback goal-seeking controller: PD on yaw and pitch, braking surge and heave."""
    x, y, z, pitch, theta, vx, vy, vz, wy, w = (float(v) for v in np.asarray(state, dtype=np.float32))
    gx, gy, gz = (float(v) for v in goal)
    dx, dy, dz = gx - x, gy - y, gz - z
    d_xy = float(np.hypot(dx, dy))
    angle_err = wrap(float(np.arctan2(dy, dx)) - theta)
    align = max(0.0, float(np.cos(angle_err)))
    u_yaw = float(np.clip(4.0 * angle_err - 5.0 * w, -1.0, 1.0))
    u_surge = float(np.clip((align * min(1.0 * d_xy, 2.0) - vx) * 1.5, -1.0, 1.0))
    u_sway = float(np.clip(-0.6 * vy, -1.0, 1.0))
    u_heave = float(np.clip((float(np.clip(1.0 * dz, -2.0, 2.0)) - vz) * 1.5, -1.0, 1.0))
    u_pitch = float(np.clip(-4.0 * pitch - 3.0 * wy, -1.0, 1.0))
    return np.array([u_surge, u_sway, u_heave, u_yaw, u_pitch], dtype=np.float32)


def perlin(shape, scale, seed):
    """Bilinear value noise."""
    rng = np.random.RandomState(seed)
    h, w = shape
    gh, gw = h // scale + 2, w // scale + 2
    grid = rng.uniform(0, 1, (gh, gw))
    yi, xi = np.linspace(0, gh - 1, h), np.linspace(0, gw - 1, w)
    y0, x0 = np.floor(yi).astype(int), np.floor(xi).astype(int)
    y1, x1 = np.minimum(y0 + 1, gh - 1), np.minimum(x0 + 1, gw - 1)
    fy, fx = (yi - y0)[:, None], (xi - x0)[None, :]
    return (grid[y0][:, x0] * (1 - fy) * (1 - fx) + grid[y1][:, x0] * fy * (1 - fx) +
            grid[y0][:, x1] * (1 - fy) * fx + grid[y1][:, x1] * fy * fx)


def fbm(shape, octaves, scale, seed):
    """Fractal sum of value-noise octaves (lacunarity 2, persistence 0.5)."""
    result, amplitude, total = np.zeros(shape, dtype=np.float64), 1.0, 0.0
    for i in range(octaves):
        result += amplitude * perlin(shape, max(2, scale), seed + i * 137)
        total += amplitude
        amplitude *= 0.5
        scale = max(2, int(scale / 2.0))
    return result / total


def terrain(n=160):
    """Seafloor heights in [0, 1]: a flat basin, dunes, and a carved mountain rim."""
    lo, hi, canyon = fbm((n, n), 5, 42, 11), fbm((n, n), 5, 10, 23), fbm((n, n), 3, 18, 31)
    ridges_lo = np.abs(lo - lo.mean())
    ridges_lo = (ridges_lo / (ridges_lo.max() + 1e-8)) ** 0.55
    ridges_hi = np.abs(hi - hi.mean())
    ridges_hi = (ridges_hi / (ridges_hi.max() + 1e-8)) ** 0.65
    canyon = (canyon - canyon.min()) / (canyon.max() - canyon.min() + 1e-8)
    ys, xs = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
    radial = np.sqrt(xs ** 2 + ys ** 2)
    base = 0.35 * lo + 0.15 * hi
    base = (base - base.min()) / (base.max() - base.min() + 1e-8) * 0.16
    t = np.clip((radial - 0.50) / 0.80, 0.0, 1.0)
    rim = np.clip(t * t * (3.0 - 2.0 * t) * (0.45 + 0.55 * (0.55 * ridges_lo + 0.45 * ridges_hi)), 0.0, 1.0)
    h = np.clip(base + rim, 0.0, 1.0)
    carve = np.clip((canyon - 0.55) * 5.0, 0.0, 1.0) * (radial > 0.55).astype(np.float32)
    h = np.clip(h * (1.0 - 0.85 * carve), 0.0, 1.0)
    h = np.clip(h - np.exp(-(xs ** 2 + ys ** 2) / (2 * 0.15 ** 2)) * 0.08, 0.0, 1.0)
    return np.clip(h + 0.04 * (hi - hi.mean()), 0.0, 1.0)


MATERIALS = """
<material name="goal_pole" rgba="0.95 0.95 0.30 1.0" emission="0.55" specular="0.2"/>
<material name="goal_band" rgba="1.00 0.30 0.20 1.0" emission="0.65"/>
<material name="goal_top" rgba="0.30 1.00 0.45 1.0" emission="0.70"/>
<material name="goal_glow" rgba="0.40 1.00 0.50 0.18"/>
<material name="rock_a" rgba="0.32 0.28 0.24 1" specular="0.1"/>
<material name="rock_b" rgba="0.42 0.36 0.30 1" specular="0.1"/>
<material name="rock_c" rgba="0.25 0.24 0.22 1" specular="0.05"/>
<material name="kelp_a" rgba="0.18 0.55 0.22 1" specular="0.2" emission="0.05"/>
<material name="kelp_b" rgba="0.10 0.42 0.16 1" specular="0.15" emission="0.05"/>
<material name="coral_0" rgba="0.95 0.45 0.55 1" specular="0.3" emission="0.08"/>
<material name="coral_1" rgba="0.95 0.55 0.30 1" specular="0.3" emission="0.08"/>
<material name="coral_2" rgba="0.65 0.35 0.85 1" specular="0.3" emission="0.08"/>
<material name="anem_stalk" rgba="0.55 0.35 0.45 1" specular="0.15"/>
<material name="anem_a" rgba="1.00 0.40 0.65 1" specular="0.4" emission="0.50"/>
<material name="anem_b" rgba="0.30 0.85 0.95 1" specular="0.4" emission="0.50"/>
<material name="anem_c" rgba="1.00 0.85 0.30 1" specular="0.4" emission="0.50"/>
<material name="barrel_body" rgba="0.35 0.28 0.20 1" specular="0.25" shininess="0.3"/>
<material name="barrel_rib" rgba="0.18 0.14 0.10 1" specular="0.15"/>"""
GOAL_BODY = """<body name="goal_marker" pos="0 0 0" mocap="true">
<geom type="capsule" fromto="0 0 -0.6 0 0 0.6" size="0.06" material="goal_pole" {c}/>
<geom type="cylinder" fromto="0 0 -0.30 0 0 -0.20" size="0.10" material="goal_band" {c}/>
<geom type="cylinder" fromto="0 0 0.20 0 0 0.30" size="0.10" material="goal_band" {c}/>
<geom type="sphere" pos="0 0 0.75" size="0.18" material="goal_top" {c}/>
<geom type="sphere" pos="0 0 0.75" size="0.40" material="goal_glow" {c}/></body>"""


def scene_xml():
    """The MJCF scene of seed 0, and the rock, boulder and barrel sizes that seat the decoration on the terrain."""
    rng = np.random.default_rng(0)
    u = lambda a, b: float(rng.uniform(a, b))   # noqa: E731
    c = 'contype="0" conaffinity="0"'
    body = lambda name, geoms: f'<body name="{name}" pos="0 0 0" mocap="true">{geoms}</body>'   # noqa: E731
    bodies, rocks, boulders, barrels = [], [], [], []
    for i in range(50):
        sx, sy, sz = u(0.4, 1.2), u(0.4, 1.2), u(0.3, 0.8)
        rocks.append(sz)
        bodies.append(body(f"rock{i}", f'<geom type="ellipsoid" pos="0 0 0" size="{sx:.2f} {sy:.2f} {sz:.2f}" '
                                       f'material="rock_{"abc"[i % 3]}" {c}/>'))
    for i in range(75):
        h, r = u(1.5, 3.5), u(0.04, 0.08)
        bodies.append(body(f"kelp{i}", f'<geom type="capsule" fromto="0 0 0 0 0 {h:.2f}" size="{r:.3f}" '
                                       f'material="kelp_{"ab"[i % 2]}" {c}/>'))
    for i in range(12):
        sx, sy, sz = u(0.9, 1.8), u(0.9, 1.8), u(0.7, 1.5)
        boulders.append(sz)
        bodies.append(body(f"boulder{i}", f'<geom type="ellipsoid" pos="0 0 0" size="{sx:.2f} {sy:.2f} {sz:.2f}" '
                                          f'material="rock_{"abc"[i % 3]}" {c}/>'))
    for i in range(12):
        trunk = u(0.8, 1.6)
        geoms = f'<geom type="capsule" fromto="0 0 0 0 0 {trunk:.2f}" size="0.07" material="coral_{i % 3}" {c}/>'
        for b in range(int(rng.integers(2, 5))):
            h0, azim, length, tilt = trunk * u(0.3, 0.95), u(0, 2 * np.pi), u(0.35, 0.75), u(0.3, 0.9)
            dx, dy, dz = (length * np.cos(azim) * np.sin(tilt), length * np.sin(azim) * np.sin(tilt),
                          length * np.cos(tilt))
            geoms += (f'<geom type="capsule" fromto="0 0 {h0:.2f} {dx:.2f} {dy:.2f} {h0 + dz:.2f}" size="0.045" '
                      f'material="coral_{(i + b) % 3}" {c}/>')
        bodies.append(body(f"coral{i}", geoms))
    for i in range(7):
        h, r_bot, r_top = u(2.5, 4.5), u(0.18, 0.30), u(0.06, 0.12)
        bodies.append(body(f"pinnacle{i}",
                           f'<geom type="capsule" fromto="0 0 0 0 0 {h * 0.55:.2f}" size="{r_bot:.3f}" '
                           f'material="rock_c" {c}/><geom type="capsule" fromto="0 0 {h * 0.55:.2f} 0 0 {h:.2f}" '
                           f'size="{r_top:.3f}" material="rock_a" {c}/>'))
    for i in range(14):
        h, r = u(0.20, 0.45), u(0.06, 0.12)
        bodies.append(body(f"anemone{i}",
                           f'<geom type="capsule" fromto="0 0 0 0 0 {h:.2f}" size="{r:.3f}" material="anem_stalk" '
                           f'{c}/><geom type="sphere" pos="0 0 {h:.2f}" size="{r * 1.45:.3f}" '
                           f'material="anem_{"abc"[i % 3]}" {c}/>'))
    for i in range(6):
        h, r = u(0.55, 0.90), u(0.30, 0.45)
        barrels.append(r)
        bodies.append(body(f"barrel{i}", "".join(
            f'<geom type="cylinder" fromto="0 0 {a:.2f} 0 0 {b:.2f}" size="{s:.3f}" material="barrel_{m}" {c}/>'
            for a, b, s, m in ((0., h, r, "body"), (h * 0.25, h * 0.30, r * 1.05, "rib"),
                               (h * 0.70, h * 0.75, r * 1.05, "rib")))))
    for i in range(8):
        w, h = u(0.45, 0.85), u(0.55, 1.10)
        bodies.append(body(f"fan{i}", f'<geom type="box" pos="0 0 {h / 2:.2f}" size="{w / 2:.2f} 0.025 {h / 2:.2f}" '
                                      f'material="coral_{i % 3}" {c}/>'))
    buckets = json.loads((MESHES / "bluerov2_meshes.json").read_text())["buckets"]
    meshes = [f'<mesh name="bluerov2_{k}" file="{MESHES / v["stl"]}"/>' for k, v in buckets.items()]
    for k, v in buckets.items():
        m = v["material"]
        extra = " ".join(f'{key}="{m[key]}"' for key in ("specular", "shininess", "emission", "reflectance")
                         if key in m)
        meshes.append(f'<material name="rov_{k}" rgba="{" ".join(f"{x:.3f}" for x in m["rgba"])}" {extra}/>')
    rov = "".join(f'<geom name="rov_{k}" type="mesh" mesh="bluerov2_{k}" material="rov_{k}" {c}/>' for k in buckets)
    vortices = "".join(f'<body name="vort{i}" pos="0 0 -8" mocap="true"><geom type="sphere" size="0.25" '
                       f'rgba="0.30 0.70 1.00 0.0" {c}/></body>' for i in range(6))
    xml = f"""<mujoco model="bluerov2_scene">
<option timestep="0.01" gravity="0 0 0" viscosity="0" density="0"/>
<visual><headlight diffuse="0.55 0.65 0.70" ambient="0.30 0.38 0.45" specular="0.05 0.05 0.05"/>
<rgba haze="0.12 0.22 0.30 1.0"/><global offwidth="512" offheight="512"/><map fogstart="6" fogend="48"/>
<quality shadowsize="1024"/></visual>
<asset>
<texture name="skybox" type="skybox" builtin="gradient" rgb1="0.18 0.36 0.48" rgb2="0.02 0.06 0.12" width="256"
 height="256"/>
<texture name="sand_tex" type="2d" builtin="flat" rgb1="0.80 0.70 0.50" rgb2="0.80 0.70 0.50" mark="random"
 markrgb="0.55 0.45 0.30" random="0.55" width="1024" height="1024"/>
<material name="seafloor" texture="sand_tex" texrepeat="3 3" reflectance="0.02" specular="0.04" shininess="0.05"
 rgba="0.78 0.68 0.50 1"/>{MATERIALS}
<hfield name="terrain" nrow="160" ncol="160" size="30.0 30.0 9.0 0.4"/>
{chr(10).join(meshes)}
</asset>
<worldbody>
<light name="sun" pos="0 0 12" dir="0 0 -1" diffuse="0.55 0.65 0.70" specular="0.1 0.1 0.1" castshadow="true"/>
<light name="fill" pos="6 -6 4" dir="-0.4 0.4 -0.6" diffuse="0.30 0.32 0.30"/>
<geom name="floor" type="hfield" hfield="terrain" pos="0 0 -16.0" material="seafloor" {c}/>
<geom name="abyss" type="plane" pos="0 0 -24.0" size="60.0 60.0 0.5" rgba="0.02 0.05 0.10 1" {c}/>
{chr(10).join(bodies)}
<body name="rov" pos="0 0 0"><freejoint name="rov_free"/>{rov}</body>
{GOAL_BODY.format(c=c)}
{vortices}
</worldbody>
</mujoco>"""
    return xml, rocks, boulders, barrels


class BlueROV:
    """The vehicle, its native reset law, one bounded-bias actuator step and the rendered frame."""
    names, action_dim = NAMES, 5
    state_scale = np.array([10., 10., 10., 1., 1., 1., 1., 1., 1., 1.])

    def __init__(self, camera_config):
        self.camera, self.renderer, self.step_count = dict(camera_config), None, 0

    def reset(self, seed):
        """Episode ``seed``: the native reset draws (the zero-strength current field keeps its place in the stream)."""
        r = np.random.default_rng(int(np.random.RandomState(seed).randint(0, 2 ** 31 - 1)))
        self.vortex = r.uniform([-12., -12., -12.], [12., 12., -1.], size=(6, 3)).astype(np.float32)
        r.normal(size=(6, 3)), r.choice([-1.0, 1.0], size=(6,)), r.uniform(0.5, 1.0, size=(6,))
        r.uniform(2.0, 5.0, size=(6,))
        self.position = r.uniform([-11., -11., -11.], [11., 11., -2.]).astype(np.float32)
        self.yaw = float(r.uniform(-np.pi, np.pi))
        self.pitch = float(r.uniform(-np.deg2rad(10), np.deg2rad(10)))
        self.velocity, self.omega_y, self.omega_z = np.zeros(3, dtype=np.float32), 0.0, 0.0
        return self.proprio().astype(np.float64)

    def proprio(self):
        p, v = self.position, self.velocity
        return np.array([p[0], p[1], p[2], self.pitch, self.yaw, v[0], v[1], v[2], self.omega_y, self.omega_z],
                        dtype=np.float32)

    def set_state(self, state):
        q = np.asarray(state, dtype=np.float32)
        self.position, self.velocity = np.array(q[0:3], dtype=np.float32), np.array(q[5:8], dtype=np.float32)
        self.pitch, self.yaw, self.omega_y, self.omega_z = float(q[3]), float(q[4]), float(q[8]), float(q[9])

    def coordinates(self, state):
        self.set_state(state)
        return self.proprio().astype(np.float64)

    def target(self, state):
        """Positions in units of 10 m, sin and cos of pitch and yaw, body velocities and rates."""
        x = self.coordinates(state)
        return np.concatenate((x[..., :3] / 10., np.sin(x[..., 3:4]), np.cos(x[..., 3:4]), np.sin(x[..., 4:5]),
                               np.cos(x[..., 4:5]), x[..., 5:]), axis=-1)

    def behavior_mean(self, current, gain, limit):
        return limit * goal_command(current, GOAL)

    def advance(self, state, command, eps, t):
        """Native step t of an episode from ``state`` with the actuator offset eps (alternating signs)."""
        actual = command + eps * np.where(np.arange(5) % 2, -1., 1.)
        self.set_state(state)
        self.step_count = t
        done = self.step(actual)
        return self.proprio().astype(np.float64), done

    def step(self, action):
        """0.1 s of the 5-DOF dynamics; returns whether the episode ended (goal within 0.6 m or 100 steps)."""
        u = [float(v) for v in np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)]
        vx, vy, vz = (float(v) for v in self.velocity)
        wy, wz, pitch, yaw = self.omega_y, self.omega_z, self.pitch, self.yaw
        cy, sy, cp, sp = float(np.cos(yaw)), float(np.sin(yaw)), float(np.cos(pitch)), float(np.sin(pitch))
        ex, ey, ez = (cy * cp, sy * cp, -sp), (-sy, cy, 0.0), (cy * sp, sy * sp, cp)
        vx_n = vx + (A["vx"] * vx + A["vx2"] * vx * abs(vx) + A["vyw"] * vy * wz + B["vx"] * u[0]) * DT
        vy_n = vy + (A["vy"] * vy + A["vy2"] * vy * abs(vy) + A["vwx"] * wz * vx + B["vy"] * u[1]) * DT
        vz_n = vz + (A["vz"] * vz + A["vz2"] * vz * abs(vz) + B["vz"] * u[2]) * DT
        wy_n = wy + (A["p"] * wy + B["p"] * u[4] - RESTORE * float(np.sin(pitch))) * DT
        wz_n = wz + (A["vw"] * wz + A["vw2"] * wz * abs(wz) + A["vxy"] * vx * vy + B["vw"] * u[3]) * DT
        x, y, z = (float(self.position[k]) + (vx_n * ex[k] + vy_n * ey[k] + vz_n * ez[k]) * DT for k in range(3))
        self.pitch = float(np.clip(wrap(pitch + wy_n * DT), -np.deg2rad(75), np.deg2rad(75)))
        self.yaw = wrap(yaw + wz_n * DT / max(0.05, float(np.cos(self.pitch))))
        self.position = np.array([float(np.clip(x, -BOUND, BOUND)), float(np.clip(y, -BOUND, BOUND)),
                                  float(np.clip(z, Z_LO, Z_HI))], dtype=np.float32)
        self.velocity, self.omega_y, self.omega_z = np.array([vx_n, vy_n, vz_n], dtype=np.float32), wy_n, wz_n
        self.step_count += 1
        return float(np.linalg.norm(self.position - GOAL)) < 0.6 or self.step_count >= 100

    def render(self):
        """The frame of the recorded (float32) state, whether or not it was set from a record."""
        import mujoco
        if self.renderer is None:
            self._build()
        d = self.data
        d.qpos[:3] = self.position
        yaw, pitch = float(np.float32(self.yaw)), float(np.float32(self.pitch))
        cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
        cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
        d.qpos[3:7] = np.array([cy * cp, -sy * sp, cy * sp, sy * cp])     # yaw then pitch, no roll
        d.mocap_pos[self.goal_id] = GOAL
        d.mocap_pos[self.vortex_ids] = self.vortex
        mujoco.mj_forward(self.model, d)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.position
        cam.distance, cam.azimuth, cam.elevation = 2.0, 45.0, -10.0
        for key, value in self.camera.items():
            setattr(cam, key, float(value))
        self.renderer.update_scene(d, camera=cam)
        return self.renderer.render()

    def _build(self):
        import mujoco
        xml, rocks, boulders, barrels = scene_xml()
        m = self.model = mujoco.MjModel.from_xml_string(xml)
        for i in range(m.nmesh):     # keep the STL frames: MuJoCo would align each mesh to its inertia axes
            if m.mesh(i).name.startswith("bluerov"):
                m.mesh_pos[i], m.mesh_quat[i] = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        m.hfield_data[:160 * 160] = terrain().astype(np.float32).ravel()
        self.data = mujoco.MjData(m)
        self.renderer = mujoco.Renderer(m, height=224, width=224)
        self.goal_id = m.body("goal_marker").mocapid[0]
        self.vortex_ids = [m.body(f"vort{i}").mocapid[0] for i in range(6)]
        self._decorate(rocks, boulders, barrels)

    def _decorate(self, rocks, boulders, barrels):
        """Seat the decoration on the terrain, then tint the seafloor and set the fog (scene seed 0)."""
        m, d, rng = self.model, self.data, np.random.default_rng(0)
        u = lambda a, b: float(rng.uniform(a, b))   # noqa: E731
        size, elev = float(m.hfield_size[0, 0]), float(m.hfield_size[0, 2])

        def floor(x, y):
            col, row = (int(np.clip((v + size) / (2 * size) * 159, 0, 159)) for v in (x, y))
            return -16.0 + float(m.hfield_data[row * 160 + col]) * elev

        def place(name, x, y, z, q):
            i = m.body(name).mocapid[0]
            d.mocap_pos[i], d.mocap_quat[i] = [x, y, z], q

        def turn(yaw):
            return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        def lean(tilt, azim):
            return [float(np.cos(tilt / 2.0)), np.cos(azim) * float(np.sin(tilt / 2.0)),
                    np.sin(azim) * float(np.sin(tilt / 2.0)), 0.0]

        for i, sz in enumerate(rocks):
            x, y = u(-18., 18.), u(-18., 18.)
            place(f"rock{i}", x, y, floor(x, y) + sz * 0.5, turn(u(0, 2 * np.pi)))
        for i in range(75):
            x, y = u(-18., 18.), u(-18., 18.)
            place(f"kelp{i}", x, y, floor(x, y) + 0.05, lean(u(0.0, 0.25), u(0, 2 * np.pi)))
        for i, sz in enumerate(boulders):
            x, y = u(-12.5, 12.5), u(-12.5, 12.5)
            place(f"boulder{i}", x, y, floor(x, y) + sz * 0.55, turn(u(0, 2 * np.pi)))
        for i in range(12):
            x, y = u(-13., 13.), u(-13., 13.)
            tilt, azim, yaw = u(0.0, 0.18), u(0, 2 * np.pi), u(0, 2 * np.pi)
            ct, st, cy, sy = np.cos(tilt / 2.0), np.sin(tilt / 2.0), np.cos(yaw / 2.0), np.sin(yaw / 2.0)
            ax, ay = np.cos(azim) * st, np.sin(azim) * st
            place(f"coral{i}", x, y, floor(x, y) + 0.02,
                  [cy * ct - sy * 0.0, cy * ax + sy * ay, cy * ay - sy * ax, sy * ct + cy * 0.0])
        for i in range(7):
            x, y = u(-12.5, 12.5), u(-12.5, 12.5)
            place(f"pinnacle{i}", x, y, floor(x, y) + 0.05, lean(u(0.0, 0.12), u(0, 2 * np.pi)))
        for i in range(14):
            x, y = u(-18., 18.), u(-18., 18.)
            place(f"anemone{i}", x, y, floor(x, y) + 0.02, lean(u(0.0, 0.20), u(0, 2 * np.pi)))
        for i, r in enumerate(barrels):
            x, y = u(-12.5, 12.5), u(-12.5, 12.5)
            if rng.random() < 0.5:     # on its side
                tilt, z = float(np.pi / 2 + rng.uniform(-0.2, 0.2)), floor(x, y) + r * 0.7
            else:
                tilt, z = u(0.0, 0.25), floor(x, y) + 0.02
            place(f"barrel{i}", x, y, z, lean(tilt, u(0, 2 * np.pi)))
        for i in range(8):
            x, y = u(-18., 18.), u(-18., 18.)
            place(f"fan{i}", x, y, floor(x, y) + 0.02, turn(u(0, 2 * np.pi)))
        floor_id = m.material("seafloor").id
        rgba = m.mat_rgba[floor_id].copy()
        rgba[:3] = np.clip(rgba[:3] + rng.uniform(-0.06, 0.06, size=3).astype(np.float32), 0.20, 0.95)
        m.mat_rgba[floor_id] = rgba
        m.vis.map.fogstart, m.vis.map.fogend = u(2.5, 5.5), u(20.0, 34.0)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
