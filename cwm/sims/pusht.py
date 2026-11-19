"""Push-T: the vendored simulator (cwm/sims/vendor) commanded by a biased position goal, and the frozen LeRobot
diffusion policy (lerobot/diffusion_pusht) that drives the behavior prefixes.

State [agent_x, agent_y, block_x, block_y, cos_theta, sin_theta, agent_vx, agent_vy, block_vx, block_vy, block_omega]
in pixels of the 512 x 512 board. A normalized command a in [-1, 1]^2 is the goal 256 + 216 a of the native PD
controller; one native step is 1 / control_hz s. The policy is sampled on CUDA when available: the archived prefixes
were sampled on CUDA, and CPU sampling draws different diffusion noise. The archived frames and policy inputs were
drawn with pygame 2.6.1; pygame-ce draws some edges differently, which changes the policy's actions.
"""
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def load_policy(checkpoint, device):
    """The frozen diffusion policy and its configuration, both from one pinned revision of the Hub repository."""
    import dataclasses
    import draccus
    from huggingface_hub import hf_hub_download
    from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.configs.policies import PreTrainedConfig
    hub, revision = checkpoint["hub"], checkpoint["revision"]
    weights = Path(hf_hub_download(hub, checkpoint["file"], revision=revision))
    raw = json.loads(Path(hf_hub_download(hub, "config.json", revision=revision)).read_text())
    accepted = {f.name for f in dataclasses.fields(DiffusionConfig)} | {"type"}
    config = draccus.decode(PreTrainedConfig, {k: v for k, v in raw.items() if k in accepted})
    return DiffusionPolicy.from_pretrained(weights.parent, config=config, map_location=device,
                                           strict=True).eval().requires_grad_(False)


class PushT:
    names = ["agent_x", "agent_y", "block_x", "block_y", "cos_theta", "sin_theta", "agent_vx", "agent_vy",
             "block_vx", "block_vy", "block_omega"]
    action_dim, state_scale = 2, np.array([64., 64., 64., 64., 1., 1.])

    def __init__(self, spec):
        import torch
        from cwm.sims.vendor.pusht_env import PushTEnv
        self.env = PushTEnv(render_size=224, relative=True, with_velocity=False, legacy=False, action_scale=100.)
        self.env.reset()
        self.env.relative, self.env.action_scale = False, 1.
        self.env.control_hz = spec["controller"]["pusht_control_hz"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.policy = load_policy(spec["behavior_checkpoint"], self.device)

    def reset(self, seed):
        """The native reset of episode ``seed``; the policy restarts with seeded diffusion noise."""
        import torch
        self.env.seed(seed)
        self.env.reset()
        state = self.state()
        self.policy.reset()
        torch.manual_seed(int(seed) + 10000000)
        return state

    def state(self):
        e = self.env
        a, b, th = e.agent.position, e.block.position, e.block.angle
        return np.array([a[0], a[1], b[0], b[1], np.cos(th), np.sin(th), *e.agent.velocity, *e.block.velocity,
                         e.block.angular_velocity], dtype=np.float64)

    @staticmethod
    def coordinates(state):
        return np.asarray(state, dtype=np.float64)[:6]

    @staticmethod
    def target(state):
        return state.copy()

    def advance(self, state, command, eps, t):
        """One native step with the goal offset eps (+eps on x, -eps on y); contacts and velocities carry over."""
        self.env.step(256. + 216. * (np.asarray(command, dtype=np.float64) + eps * np.array([1., -1.])))
        return self.state(), False

    def render(self):
        return self.env._render_frame("rgb_array")

    def behavior_mean(self, current, gain, limit):
        """The policy's next goal from the 96 x 96 frame and the agent position, as a normalized command."""
        import torch
        size, self.env.render_size = self.env.render_size, 96
        try:
            image = self.env._render_frame("rgb_array").copy()
        finally:
            self.env.render_size = size
        batch = {"observation.image": torch.from_numpy(image).permute(2, 0, 1)[None].float().to(self.device) / 255.,
                 "observation.state": torch.as_tensor(current[:2], dtype=torch.float32, device=self.device)[None]}
        self.policy._queues["action"].clear()     # replan every transition from the two-observation queue
        with torch.inference_mode():
            goal = self.policy.select_action(batch)[0].cpu().numpy()
        return (goal - 256.) / (216. * gain)

    def close(self):
        self.env.close()
