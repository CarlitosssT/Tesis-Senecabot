from typing import Any, Dict, Sequence, Tuple, Union
from types import ModuleType

import mujoco
import numpy as np
import jax
import jax.numpy as jnp
from flax import struct
from mujoco import MjData, MjModel
from mujoco.mjx import Data, Model

from loco_mujoco.core.domain_randomizer.no_randomization import NoDomainRandomization
from loco_mujoco.core.utils.backend import assert_backend_is_supported
from loco_mujoco.core.utils.math import calculate_relative_site_quatities


@struct.dataclass
class SensorNoiseState:
    """ Per-environment state of the sensor noise. """

    level: Union[float, jax.Array]      # scale of the noise in the current episode
    # only with a filter (None otherwise)
    est: Any = None                     # filtered [z, quat(4), v(3), w(3)]
    fresh: Any = None                   # True until the first observation of the episode
    # only with the matching range (None otherwise)
    mu: Any = None                      # sliding friction of the current episode
    com_x: Any = None                   # x displacement of the trunk's centre of mass in the current episode [m]


class SensorNoiseRandomizer(NoDomainRandomization):
    """
    [SENECA LOCAL CHANGE 2026-12-22] White Gaussian measurement noise on the proprioceptive observations of SenecaBotRR.

    Every control step adds  level * std * N(0, 1)  to the measured entries, with ``level`` sampled uniformly once per
    episode in ``level_range`` (so the policy also keeps training with (almost) clean measurements).

    Observation layout (checked on the first use):
        [z, quat(4), joint pos(n), v(3), w(3), joint vel(n)] + [relative sites: pos, angle, vel] + [reference].
    The site quantities are not measured on the robot but computed by forward kinematics, so their noise is the noise of
    the joints through the site Jacobian (at the first pose of the reference), not an independent one: independent noise
    would move entries that are constant on the robot, which the observation normalizer amplifies without bound.
    Same model as ``analisis/robustez/robustez.py`` (``ruido_fn``).

    Optional state filter (``filter_gain``), as an onboard estimator would run at the control rate on the noisy
    measurements (complementary filter: the velocities predict, so height and orientation have no lag when moving):
        v, w:   x <- x + a (measured - x)                             (low-pass, a = 1: no filter)
        z:      p = z + vz dt;                    z <- p + a (measured - p)
        quat:   p = q + dt/2 q * (0, w);          q <- normalized  p + a (measured - p)
    The policy then observes the filtered values. It starts each episode converged (the filter runs before walking).

    Optional physical perturbations (all off by default), as in ``analisis/robustez/robustez.py``:
        friction_range: sliding friction of every geom, uniform per episode;
        com_x_range [m]: x displacement of the trunk's centre of mass, uniform per episode;
        push_max [m/s], push_interval_s: horizontal velocity kicks of the trunk, uniform magnitude in [0, push_max] and
            direction, at random instants with that mean interval.

    Args:
        env: The environment instance.
        std: standard deviations at level 1: z [m], quat [per component, ~ angle / 2 in rad], q [rad],
            v [m/s], w [rad/s], dq [rad/s].
        level_range: [min, max] of the episode level.
        filter_gain: None (off) or the gains a in (0, 1] for z, quat, v, w.

    """

    _KEYS = ("z", "quat", "q", "v", "w", "dq")

    def __init__(self, env, std: Dict[str, float], level_range: Sequence[float] = (0.0, 1.0),
                 filter_gain: Union[Dict[str, float], None] = None,
                 friction_range: Union[Sequence[float], None] = None,
                 com_x_range: Union[Sequence[float], None] = None,
                 push_max: float = 0.0,
                 push_interval_s: float = 2.0):
        assert set(std) == set(self._KEYS), f"std needs exactly the keys {self._KEYS}, got {sorted(std)}."
        lo, hi = (float(v) for v in level_range)
        assert 0.0 <= lo <= hi, f"level_range must be 0 <= min <= max, got {list(level_range)}."
        self._std = {k: float(std[k]) for k in self._KEYS}
        self._lo, self._hi = lo, hi
        self._maps = None                                   # built on first use (the goal and trajectory do not exist yet)
        self._gain = None
        if filter_gain is not None:
            assert set(filter_gain) == {"z", "quat", "v", "w"} and all(0 < float(a) <= 1 for a in filter_gain.values()), \
                "filter_gain needs z, quat, v, w in (0, 1]."
            self._gain = np.repeat([float(filter_gain[k]) for k in ("z", "quat", "v", "w")], (1, 4, 3, 3)).astype(np.float32)
        pair = lambda r: None if r is None else (float(r[0]), float(r[1]))
        self._mu_range, self._com_range = pair(friction_range), pair(com_x_range)
        assert self._mu_range is None or 0 < self._mu_range[0] <= self._mu_range[1], "friction_range must be 0 < min <= max"
        self._push, self._push_interval = float(push_max), float(push_interval_s)
        self._friction0 = np.array(env._model.geom_friction, dtype=np.float32)      # nominal values, copied
        self._ipos0 = np.array(env._model.body_ipos, dtype=np.float32)
        self._trunk = mujoco.mj_name2id(env._model, mujoco.mjtObj.mjOBJ_BODY, "base")
        assert self._trunk > 0, "trunk body 'base' not found"
        super().__init__(env, std=dict(self._std), level_range=[lo, hi], friction_range=self._mu_range,
                         com_x_range=self._com_range, push_max=self._push, push_interval_s=self._push_interval,
                         filter_gain=None if filter_gain is None else {k: float(v) for k, v in filter_gain.items()})

    def init_state(self, env: Any, key: Any, model: Union[MjModel, Model], data: Union[MjData, Data],
                   backend: ModuleType) -> SensorNoiseState:
        """ No noise until the first reset samples a level. """
        assert_backend_is_supported(backend)
        state = SensorNoiseState(level=backend.asarray(0.0, dtype=backend.float32))
        if self._gain is not None:
            state = state.replace(est=backend.zeros(11, dtype=backend.float32), fresh=backend.asarray(True))
        if self._mu_range is not None:
            state = state.replace(mu=backend.asarray(1.0, dtype=backend.float32))
        if self._com_range is not None:
            state = state.replace(com_x=backend.asarray(0.0, dtype=backend.float32))
        return state

    def reset(self, env: Any, model: Union[MjModel, Model], data: Union[MjData, Data], carry: Any,
              backend: ModuleType) -> Tuple[Union[MjData, Data], Any]:
        """ Sample the noise level of the new episode. """
        assert_backend_is_supported(backend)
        if backend == jnp:
            key, _k = jax.random.split(carry.key)
            u = jax.random.uniform(_k)
            carry = carry.replace(key=key)
        else:
            u = np.random.uniform()
        level = backend.asarray(self._lo + (self._hi - self._lo) * u, dtype=backend.float32)
        state = carry.domain_randomizer_state.replace(level=level)
        if self._gain is not None:
            state = state.replace(fresh=backend.asarray(True))
        for name, r in (("mu", self._mu_range), ("com_x", self._com_range)):
            if r is not None:
                u, carry = self._uniform(carry, backend)
                state = state.replace(**{name: backend.asarray(r[0] + (r[1] - r[0]) * u, dtype=backend.float32)})
        return data, carry.replace(domain_randomizer_state=state)

    @staticmethod
    def _uniform(carry, backend, shape=()):
        if backend == jnp:
            key, _k = jax.random.split(carry.key)
            return jax.random.uniform(_k, shape), carry.replace(key=key)
        return np.random.uniform(size=shape), carry

    def update(self, env: Any, model: Union[MjModel, Model], data: Union[MjData, Data], carry: Any,
               backend: ModuleType) -> Tuple[Union[MjModel, Model], Union[MjData, Data], Any]:
        """ Before every control step: friction and centre of mass of the episode, and the pushes. """
        assert_backend_is_supported(backend)
        state = carry.domain_randomizer_state
        for name, field, base, idx, delta in (
                ("mu", "geom_friction", self._friction0, (slice(None), 0), False),
                ("com_x", "body_ipos", self._ipos0, (self._trunk, 0), True)):
            v = getattr(state, name)
            if v is None:
                continue
            v = base[idx] + v if delta else v
            if backend == jnp:
                model = self._set_attribute_in_model(model, field, jnp.asarray(base).at[idx].set(v), backend)
            else:
                getattr(model, field)[idx] = v
        if self._push > 0:
            u, carry = self._uniform(carry, backend, (3,))
            on = u[0] < float(env.dt) / self._push_interval
            kick = backend.where(on, self._push * u[1], 0.0) * backend.stack([backend.cos(2 * np.pi * u[2]),
                                                                             backend.sin(2 * np.pi * u[2])])
            if backend == jnp:
                data = data.replace(qvel=data.qvel.at[:2].add(kick.astype(data.qvel.dtype)))
            else:
                data.qvel[:2] += kick
        return model, data, carry

    def _build_maps(self, env):
        """ Std of the directly measured entries and Jacobians joint -> site quantities (plain numpy constants). """
        m, g, s = env._model, env._goal, self._std
        order = list(env.obs_container.items())
        joints = [name for name, o in order if type(o).__name__ == "JointPos"]
        nj = len(joints)
        std = np.concatenate([[s["z"]], [s["quat"]] * 4, [s["q"]] * nj, [s["v"]] * 3, [s["w"]] * 3, [s["dq"]] * nj])
        # layout check: z + quat, joint positions, root velocity, joint velocities, in this order
        kinds, n_obs = [], 0
        for _, o in order:
            if n_obs >= len(std):
                break
            kinds.append(type(o).__name__)
            n_obs += len(np.atleast_1d(o.obs_ind))
        assert n_obs == len(std) and kinds == ["FreeJointPosNoXY"] + ["JointPos"] * nj + ["FreeJointVel"] + ["JointVel"] * nj, \
            f"unexpected observation layout {kinds} ({n_obs} entries)"

        jid = [int(np.atleast_1d(m.joint(o.xml_name).id)[0]) for _, o in order if type(o).__name__ == "JointPos"]
        jid_v = [int(np.atleast_1d(m.joint(o.xml_name).id)[0]) for _, o in order if type(o).__name__ == "JointVel"]
        assert jid == jid_v, "joint positions and velocities must be observed in the same order"
        ids = np.asarray(g._rel_site_ids)
        q0 = np.asarray(env.th.traj.data.qpos)[0].astype(float)     # index in numpy: this also runs while jit traces

        def sites(k=None, dq=0.0, vel=None):
            d = mujoco.MjData(m)
            d.qpos[:] = q0
            if k is not None:
                d.qpos[m.jnt_qposadr[jid[k]]] += dq
            if vel is not None:
                d.qvel[m.jnt_dofadr[jid[vel]]] = 1.0
            mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d), mujoco.mj_comVel(m, d)
            a, b, c = calculate_relative_site_quatities(d, ids, g._site_bodyid[ids], g._body_rootid, np)
            return np.concatenate([np.ravel(a), np.ravel(b)]), np.ravel(c)
        h, base = 1e-4, sites()
        jq = np.stack([(sites(k, h)[0] - base[0]) / h for k in range(nj)], 1)
        jv = np.stack([sites(vel=k)[1] - base[1] for k in range(nj)], 1)
        assert np.abs(jq).max() < 5 and np.abs(jv).max() < 5, "site Jacobian out of range"
        self._maps = (std.astype(np.float32), jq.astype(np.float32), jv.astype(np.float32),
                      slice(5, 5 + nj), slice(11 + nj, 11 + 2 * nj))

    def noise(self, env, eps, backend):
        """ Noise at level 1 of the first entries of the observation, from standard normal ``eps``. """
        std, jq, jv, iq, iv = self._maps
        n = std * eps
        return backend.concatenate([n, jq @ n[iq], jv @ n[iv]])

    def filter_step(self, est, meas, dt, backend):
        """ One step of the state filter; est, meas = [z, quat(4), v(3), w(3)] (v world, w trunk frame, as qvel). """
        a = self._gain
        vw = est[5:] + a[5:] * (meas[5:] - est[5:])
        z = est[0] + vw[2] * dt
        q, (x, y, zz) = est[1:5], vw[3:]
        dq = backend.stack([-q[1] * x - q[2] * y - q[3] * zz, q[0] * x + q[2] * zz - q[3] * y,
                            q[0] * y - q[1] * zz + q[3] * x, q[0] * zz + q[1] * y - q[2] * x])
        q = q + 0.5 * dt * dq
        qm = meas[1:5] * backend.where(backend.sum(meas[1:5] * q) < 0, -1.0, 1.0)     # q and -q are the same rotation
        z, q = z + a[0] * (meas[0] - z), q + a[1:5] * (qm - q)
        q = q / backend.sqrt(backend.sum(q ** 2))
        return backend.concatenate([z[None], q, vw])

    def update_observation(self, env: Any, obs: Union[np.ndarray, jnp.ndarray], model: Union[MjModel, Model],
                           data: Union[MjData, Data], carry: Any,
                           backend: ModuleType) -> Tuple[Union[np.ndarray, jnp.ndarray], Any]:
        """ Add the measurement noise of this step. """
        assert_backend_is_supported(backend)
        if self._maps is None:
            self._build_maps(env)
        dim, level = len(self._maps[0]), carry.domain_randomizer_state.level
        clean = obs
        if backend == jnp:
            key, _k = jax.random.split(carry.key)
            carry = carry.replace(key=key)
            n = level * self.noise(env, jax.random.normal(_k, (dim,)), backend)
            obs = obs.at[:n.shape[0]].add(n.astype(obs.dtype))
        else:
            n = level * self.noise(env, np.random.normal(size=dim), backend)
            obs = obs.copy()
            obs[:n.shape[0]] += n
        if self._gain is not None:
            state = carry.domain_randomizer_state
            ids = np.concatenate([np.arange(5), np.arange(self._maps[3].stop, self._maps[3].stop + 6)])
            # first observation of the episode: a converged filter, error ~ sqrt(a / (2 - a)) of the measurement noise
            start = clean[ids] + np.sqrt(self._gain / (2 - self._gain)) * n[ids]
            est = backend.where(state.fresh, start, self.filter_step(state.est, obs[ids], float(env.dt), backend))
            est = est.astype(backend.float32)
            if backend == jnp:
                obs = obs.at[ids].set(est.astype(obs.dtype))
            else:
                obs[ids] = est
            carry = carry.replace(domain_randomizer_state=state.replace(est=est, fresh=backend.asarray(False)))
        return obs, carry
