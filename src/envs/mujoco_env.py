"""MuJoCo environment builders, physics perturbation wrapper, and normalization sync."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np


def resolve_env_id(env_id: str) -> str:
    """Return a registered Gymnasium env ID, falling back from -v5 to -v4 if needed."""
    registry = gym.envs.registry
    if env_id in registry:
        return env_id
    if env_id.endswith("-v5"):
        fallback = env_id[:-3] + "-v4"
        if fallback in registry:
            return fallback
    raise ValueError(
        f"Environment '{env_id}' is not registered in Gymnasium "
        f"(and fallback was not found). Ensure gymnasium[mujoco] and mujoco are installed."
    )


class PhysicsPerturbWrapper(gym.Wrapper):
    """Scale MuJoCo gravity, geom friction, and body mass for cross-task transfer (Exp 4D)."""

    def __init__(
        self,
        env: gym.Env,
        gravity_scale: float = 1.0,
        friction_scale: float = 1.0,
        mass_scale: float = 1.0,
    ) -> None:
        super().__init__(env)
        self.gravity_scale = float(gravity_scale)
        self.friction_scale = float(friction_scale)
        self.mass_scale = float(mass_scale)

        is_perturbed = (
            abs(self.gravity_scale - 1.0) > 1e-8
            or abs(self.friction_scale - 1.0) > 1e-8
            or abs(self.mass_scale - 1.0) > 1e-8
        )
        if is_perturbed:
            model = self.unwrapped.model
            if abs(self.gravity_scale - 1.0) > 1e-8:
                model.opt.gravity[:] = model.opt.gravity * self.gravity_scale
            if abs(self.friction_scale - 1.0) > 1e-8:
                model.geom_friction[:] = model.geom_friction * self.friction_scale
            if abs(self.mass_scale - 1.0) > 1e-8:
                model.body_mass[:] = model.body_mass * self.mass_scale


class RunningObsClipNorm(gym.ObservationWrapper):
    """Version-agnostic running observation normalizer with clipping and freeze support."""

    def __init__(
        self,
        env: gym.Env,
        clip_obs: float = 10.0,
        epsilon: float = 1e-8,
        update_running_mean: bool = True,
    ) -> None:
        super().__init__(env)
        obs_shape = env.observation_space.shape
        self.mean = np.zeros(obs_shape, dtype=np.float64)
        self.var = np.ones(obs_shape, dtype=np.float64)
        self.count = 1e-4
        self.clip_obs = float(clip_obs)
        self.epsilon = float(epsilon)
        self.update_running_mean = bool(update_running_mean)

    def _update(self, obs: np.ndarray) -> None:
        arr = np.asarray(obs, dtype=np.float64)
        batch_mean = arr
        batch_var = np.zeros_like(arr)
        batch_count = 1.0
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def observation(self, observation: np.ndarray) -> np.ndarray:
        if self.update_running_mean:
            self._update(observation)
        normed = (observation - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(normed, -self.clip_obs, self.clip_obs).astype(np.float32)

    def set_stats(self, mean: np.ndarray, var: np.ndarray, count: float = 1.0) -> None:
        self.mean = np.array(mean, dtype=np.float64, copy=True)
        self.var = np.array(var, dtype=np.float64, copy=True)
        self.count = float(count)


def _wrap_transform_obs_clip(env: gym.Env, clip_obs: float = 10.0) -> gym.Env:
    """Apply observation clipping across Gymnasium 1.0+ and 0.29 wrapper signatures."""
    try:
        return gym.wrappers.TransformObservation(
            env,
            lambda obs: np.clip(obs, -clip_obs, clip_obs),
            env.observation_space,
        )
    except TypeError:
        return gym.wrappers.TransformObservation(
            env,
            lambda obs: np.clip(obs, -clip_obs, clip_obs),
        )


def _wrap_transform_reward_clip(env: gym.Env, clip_rew: float = 10.0) -> gym.Env:
    """Apply reward clipping across Gymnasium 1.0+ and 0.29 wrapper signatures."""
    return gym.wrappers.TransformReward(
        env,
        lambda rew: np.clip(rew, -clip_rew, clip_rew),
    )


def _make_norm_reward_env(env: gym.Env, gamma: float) -> gym.Env:
    return gym.wrappers.NormalizeReward(env, gamma=gamma)


def make_single_env(
    env_id: str,
    seed: int,
    physics_cfg: Optional[Dict[str, Any]] = None,
    record_stats: bool = True,
    gamma: float = 0.99,
    normalize_obs: bool = False,
    normalize_reward: bool = False,
    clip_action: bool = True,
    clip_obs: float = 10.0,
    clip_rew: float = 10.0,
    freeze_obs_norm: bool = False,
) -> gym.Env:
    """Build a single MuJoCo environment with optional physics perturbation and normalization."""
    resolved = resolve_env_id(env_id)
    env = gym.make(resolved)

    if physics_cfg is not None:
        env = PhysicsPerturbWrapper(
            env,
            gravity_scale=physics_cfg.get("gravity_scale", 1.0),
            friction_scale=physics_cfg.get("friction_scale", 1.0),
            mass_scale=physics_cfg.get("mass_scale", 1.0),
        )

    if record_stats:
        env = gym.wrappers.RecordEpisodeStatistics(env)
    if clip_action:
        env = gym.wrappers.ClipAction(env)

    if normalize_obs:
        env = gym.wrappers.NormalizeObservation(env)
        env = _wrap_transform_obs_clip(env, clip_obs=clip_obs)
        if freeze_obs_norm:
            _set_obs_norm_update_flag(env, False)

    if normalize_reward:
        env = _make_norm_reward_env(env, gamma=gamma)
        env = _wrap_transform_reward_clip(env, clip_rew=clip_rew)

    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def _make_thunk(
    env_id: str,
    seed: int,
    gamma: float,
    physics_cfg: Optional[Dict[str, Any]],
    clip_obs: float,
    clip_rew: float,
) -> Callable[[], gym.Env]:
    def thunk() -> gym.Env:
        return make_single_env(
            env_id=env_id,
            seed=seed,
            physics_cfg=physics_cfg,
            record_stats=True,
            gamma=gamma,
            normalize_obs=True,
            normalize_reward=True,
            clip_action=True,
            clip_obs=clip_obs,
            clip_rew=clip_rew,
        )

    return thunk


def make_vec_env(
    env_id: str,
    num_envs: int,
    seed: int,
    gamma: float = 0.99,
    physics_cfg: Optional[Dict[str, Any]] = None,
    use_async: bool = False,
    clip_obs: float = 10.0,
    clip_rew: float = 10.0,
) -> gym.vector.VectorEnv:
    """Create vectorized training environments with obs/reward normalization and raw episode stats."""
    resolved = resolve_env_id(env_id)
    thunks = [
        _make_thunk(resolved, seed + i, gamma, physics_cfg, clip_obs, clip_rew)
        for i in range(num_envs)
    ]
    vec_cls = gym.vector.AsyncVectorEnv if use_async else gym.vector.SyncVectorEnv
    return vec_cls(thunks)


def _find_wrapper(env: gym.Env, wrapper_cls: type) -> Optional[gym.Wrapper]:
    cur: Any = env
    while cur is not None:
        if isinstance(cur, wrapper_cls):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _set_obs_norm_update_flag(env: gym.Env, flag: bool) -> None:
    norm_wrapper = _find_wrapper(env, gym.wrappers.NormalizeObservation)
    if norm_wrapper is not None and hasattr(norm_wrapper, "update_running_mean"):
        norm_wrapper.update_running_mean = flag
    custom_wrapper = _find_wrapper(env, RunningObsClipNorm)
    if custom_wrapper is not None:
        custom_wrapper.update_running_mean = flag


def make_eval_env(
    env_id: str,
    seed: int,
    physics_cfg: Optional[Dict[str, Any]] = None,
    clip_obs: float = 10.0,
) -> gym.Env:
    """Create an evaluation env that reports unnormalized returns and uses frozen obs norm."""
    resolved = resolve_env_id(env_id)
    env = gym.make(resolved)
    if physics_cfg is not None:
        env = PhysicsPerturbWrapper(
            env,
            gravity_scale=physics_cfg.get("gravity_scale", 1.0),
            friction_scale=physics_cfg.get("friction_scale", 1.0),
            mass_scale=physics_cfg.get("mass_scale", 1.0),
        )
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.ClipAction(env)
    env = RunningObsClipNorm(env, clip_obs=clip_obs, update_running_mean=False)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def make_eval_vec_env(
    env_id: str,
    num_eval_envs: int,
    seed: int,
    physics_cfg: Optional[Dict[str, Any]] = None,
    clip_obs: float = 10.0,
) -> gym.vector.SyncVectorEnv:
    """Create parallel evaluation envs for fast batched deterministic evaluation."""
    resolved = resolve_env_id(env_id)

    def _make(s: int) -> Callable[[], gym.Env]:
        return lambda: make_eval_env(
            env_id=resolved,
            seed=s,
            physics_cfg=physics_cfg,
            clip_obs=clip_obs,
        )

    return gym.vector.SyncVectorEnv([_make(seed + i) for i in range(max(1, int(num_eval_envs)))])


def sync_eval_obs_norm(train_envs: gym.vector.VectorEnv, eval_env: Any) -> bool:
    """Copy running observation mean/var from training vector env to frozen eval env(s)."""
    eval_norms: List[RunningObsClipNorm] = []
    if hasattr(eval_env, "envs"):
        for sub_env in eval_env.envs:
            found = _find_wrapper(sub_env, RunningObsClipNorm)
            if found is not None:
                eval_norms.append(found)
    else:
        found = _find_wrapper(eval_env, RunningObsClipNorm)
        if found is not None:
            eval_norms.append(found)

    if not eval_norms:
        return False

    means: List[np.ndarray] = []
    vars_: List[np.ndarray] = []
    counts: List[float] = []

    if hasattr(train_envs, "envs"):
        for sub_env in train_envs.envs:
            w = _find_wrapper(sub_env, gym.wrappers.NormalizeObservation)
            if w is not None and hasattr(w, "obs_rms"):
                rms = w.obs_rms
                means.append(np.asarray(rms.mean, dtype=np.float64))
                vars_.append(np.asarray(rms.var, dtype=np.float64))
                counts.append(float(rms.count))
    elif hasattr(train_envs, "call"):
        try:
            obs_rms_list = train_envs.call("get_wrapper_attr", "obs_rms")
            for rms in obs_rms_list:
                means.append(np.asarray(rms.mean, dtype=np.float64))
                vars_.append(np.asarray(rms.var, dtype=np.float64))
                counts.append(float(rms.count))
        except Exception:
            return False

    if not means:
        return False

    # Combine running statistics weighted by count across parallel envs.
    total_count = sum(counts)
    if total_count <= 0:
        return False
    weights = np.asarray(counts, dtype=np.float64) / total_count
    pooled_mean = sum(w * m for w, m in zip(weights, means))
    pooled_var = sum(w * (v + np.square(m - pooled_mean)) for w, m, v in zip(weights, means, vars_))
    for eval_norm in eval_norms:
        eval_norm.set_stats(pooled_mean, pooled_var, count=total_count)
        eval_norm.update_running_mean = False
    return True


def extract_completed_episodes(infos: Dict[str, Any]) -> List[Tuple[float, int]]:
    """Extract (episode_return, episode_length) across Gymnasium 1.0+ and 0.29 info dicts."""
    episodes: List[Tuple[float, int]] = []
    if not infos:
        return episodes

    # Gymnasium >= 1.0 format
    if "episode" in infos and "_episode" in infos:
        ep_info = infos["episode"]
        mask = np.asarray(infos["_episode"], dtype=bool)
        if np.any(mask):
            returns = np.asarray(ep_info["r"], dtype=np.float64)
            lengths = np.asarray(ep_info["l"], dtype=np.int64)
            for idx in np.flatnonzero(mask):
                episodes.append((float(returns[idx]), int(lengths[idx])))
        return episodes

    # Gymnasium 0.29 format
    if "final_info" in infos and infos["final_info"] is not None:
        final_infos = infos["final_info"]
        mask = infos.get("_final_info", None)
        for idx, info in enumerate(final_infos):
            if mask is not None and not mask[idx]:
                continue
            if info and "episode" in info:
                r = info["episode"]["r"]
                l = info["episode"]["l"]
                episodes.append((float(np.asarray(r).item()), int(np.asarray(l).item())))
    return episodes
