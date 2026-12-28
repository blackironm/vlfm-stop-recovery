"""PointNav continuation for one fixed history projection, reusing the live controller."""

import hashlib

import numpy as np

STOP_RADIUS = 0.9


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def center(v):
    xy = np.asarray(v, dtype=np.float64)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("invalid center_xy")
    return xy


class Controller:
    def __init__(self, policy):
        import torch
        from vlfm.obs_transformers.utils import image_resize
        from vlfm.utils.geometry_utils import rho_theta

        self.policy = policy
        self.torch = torch
        self.resize = image_resize
        self.polar = rho_theta

    def reset(self):
        self.policy.reset()

    def decide(self, obs, goal, first):
        torch = self.torch
        # Habitat GPS and compass sensors publish float32, before VLFM builds a float64 pose.
        xy = np.asarray(obs["episodic_xy"], dtype=np.float32).astype(np.float64)
        yaw = float(np.float32(obs["yaw"]))
        rho, theta = self.polar(xy, yaw, goal)
        depth = np.ascontiguousarray(obs["nav_depth"], dtype=np.float32)
        if depth.shape != (480, 640, 1) or not np.isfinite(depth).all():
            raise ValueError("invalid depth")
        with torch.inference_mode():
            batch = torch.from_numpy(depth[None]).to("cuda")
            small = self.resize(batch, (224, 224), channels_last=True, interpolation_mode="area")
            scores = dict(
                rho_m=float(rho),
                theta_rad=float(theta),
                nav_depth_sha256=digest(depth),
                pointnav_depth_sha256=digest(small.detach().cpu().numpy()),
            )
            if rho < STOP_RADIUS:
                return 0, dict(scores, source="radius")
            inputs = dict(
                depth=small,
                pointgoal_with_gps_compass=torch.tensor(
                    [[rho, theta]], device="cuda", dtype=torch.float32
                ),
            )
            masks = torch.tensor([not first], device="cuda", dtype=torch.bool)
            action = int(self.policy.act(inputs, masks, deterministic=True).item())
        if action not in (0, 1, 2, 3):
            raise ValueError("non-native action")
        return action, dict(scores, source="pointnav")
