"""
[SENECA LOCAL CHANGE] Position control through an identified actuator transfer function (see SENECA_LOCAL_CHANGES.md,
2026-11-11).

The policy commands the angle of every actuated joint. Each command goes through the transfer function identified on
the real MyActuator in motion mode 0x400 (hardware/myactuator_esp32/sysid/, tf_por_modo.json):

    G(s) = K / (tau s + 1) * exp(-Td s)          (default K = 1.0130, tau = 14.61 ms, Td = 5.34 ms)

and a stiff PD, saturated at the actuator ctrlrange (the motor torque limits of the XML), makes the joint follow the
filtered angle. With the PD much faster than tau the joint reproduces G(s) at no load; under load the torque limit
slows it down, as on the real motor.

Discretisation, at the simulation step dt (the controller runs with the simulation frequency):
  * delay: ring buffer of past commands with linear interpolation for the fractional part of Td / dt;
  * first order: exact zero-order-hold step, y[k+1] = a y[k] + (1 - a) (c + K (u_d[k] - c)), a = exp(-dt / tau);
    the gain K acts on the displacement from the actuator's center c (assumed mounting zero of the motor: the bench
    identification started and ended at 0 deg), not on the absolute joint angle;
  * PD: torque = kp (y - q) - kd qdot, clipped to ctrlrange.

Unlike PDControl, the action is not scaled to the joint range (the RR crank joints are unlimited): action a in [-1, 1]
maps to  center + a * half_range  per actuator (radians; given in degrees in the config).
At reset the filter and the delay buffer are set to the current joint angle, so the actuators start at rest.

[SENECA LOCAL CHANGE 2026-11-20] Optional motor limits (all off by default, behaviour unchanged):
  * cmd_max_speed_dps: the commanded angle moves at most this fast (slew-rate limit before G(s)), as the trajectory
    playback of the real motor (hardware/myactuator_esp32: 600 dps);
  * motor_peak_torque, motor_no_load_rpm, motor_env_slope_rpm_per_Nm: torque-speed envelope of the motor
    (analisis/energia_rr/motores.Motor): in the motor quadrant (torque and speed of the same sign) the torque is
    limited to  min(peak, (no_load - |omega|) / -slope)  (0 at the no-load speed); braking up to the peak. Applied
    to the PD torque before the ctrlrange clip.

[SENECA LOCAL CHANGE 2026-11-23] Optional speed cap of the envelope (off by default): motor_max_rpm, with the envelope on,
  also limits the driving torque to  (max_rpm - |omega|) * peak / band  (full peak `band` rpm below the cap, 0 at the
  cap), so the motor cannot drive the joint faster than max_rpm (braking is still allowed up to the peak). Used to
  model the X4-36-L conservatively by its measured load curve (83 rpm up to ~17 N.m) instead of the catalogue no-load
  speed (111 rpm).

[SENECA LOCAL CHANGE 2026-12-21] Optional motion-mode loop (off by default): motion_interp = True replaces the held
  command by what the 0x400 loop of the real motor tracks when it plays a trajectory (hardware/myactuator_esp32): the
  commanded angle is interpolated linearly over the control step, from where the interpolation was to the new command
  (at most motion_max_speed_dps), and its slope v is the velocity feedforward:
      torque = kp (p - q) + kd (v - qdot)        [p, v delayed by tf_delay]
  Use it with the gains of the motor (p_gain <= 500, d_gain <= 5), tf_gain = 1 and the reflected rotor inertia in the
  XML. tf_tau then acts as a first-order prefilter of the command (on p and v alike) on the ESP32, not as the motor's
  response; tf_tau = 0 is no prefilter. motion_vel_ff (default 1) weights the feedforward (0: position only).

[SENECA LOCAL CHANGE 2026-12-22] Optional random delay (off by default): tf_delay_range = [min, max] seconds samples the
  delay uniformly at every episode reset instead of the fixed tf_delay.
"""
from typing import Any, List, Tuple, Union
from types import ModuleType

import numpy as np
import jax
import mujoco
from flax import struct
from mujoco import MjData, MjModel
from mujoco.mjx import Data, Model

from loco_mujoco.core.utils.backend import assert_backend_is_supported
from loco_mujoco.core.control_functions import ControlFunction
from loco_mujoco.core.utils import mj_jntname2qposid, mj_jntname2qvelid


@struct.dataclass
class TFPDControlState:
    filt: Union[np.ndarray, jax.Array]        # output of G(s): the angle the PD tracks [rad], shape (n_act,)
    delay_buf: Union[np.ndarray, jax.Array]   # past commands, newest first [rad], shape (n_buf, n_act)
    # [SENECA LOCAL CHANGE 2026-12-21] only with motion_interp (None otherwise)
    path: Any = None                          # interpolated command [rad], shape (n_act,)
    start: Any = None                         # path at the beginning of the control step [rad], shape (n_act,)
    tick: Any = None                          # simulation step within the control step
    # [SENECA LOCAL CHANGE 2026-12-22] only with tf_delay_range (None otherwise)
    delay: Any = None                         # delay of the current episode [simulation steps]


class TFPDControl(ControlFunction):

    def __init__(self, env: Any,
                 p_gain: Union[float, List[float]],
                 d_gain: Union[float, List[float]],
                 action_center_deg: List[float],
                 action_half_range_deg: List[float],
                 tf_gain: float = 1.0129645664540181,
                 tf_tau: float = 0.014612171384488929,
                 tf_delay: float = 0.005340280763591637,
                 cmd_max_speed_dps: Union[float, None] = None,
                 motor_peak_torque: Union[float, List[float], None] = None,
                 motor_no_load_rpm: Union[float, List[float], None] = None,
                 motor_env_slope_rpm_per_Nm: Union[float, List[float]] = 0.0,
                 motor_max_rpm: Union[float, List[float], None] = None,
                 motor_max_rpm_band: float = 3.0,
                 motion_interp: bool = False,
                 motion_max_speed_dps: float = 600.0,
                 motion_vel_ff: float = 1.0,
                 tf_delay_range: Union[List[float], None] = None,
                 **kwargs: Any):
        """
        Args:
            env: environment instance.
            p_gain, d_gain: PD gains [N.m/rad], [N.m.s/rad]; scalar or one per actuator (action order).
            action_center_deg, action_half_range_deg: one per actuator (action order); action a in [-1, 1] commands
                center + a * half_range.
            tf_gain, tf_tau [s], tf_delay [s]: K, tau and Td of G(s). tf_tau <= 0 disables the lag, tf_delay = 0 the
                delay (tf_gain = 1, tf_tau = 0, tf_delay = 0 is a plain PD on the commanded angle).
            cmd_max_speed_dps: [SENECA LOCAL CHANGE 2026-11-20] slew-rate limit of the commanded angle [deg/s]; None = off.
            motor_peak_torque [N.m], motor_no_load_rpm [rpm], motor_env_slope_rpm_per_Nm [rpm/(N.m), <= 0]:
                [SENECA LOCAL CHANGE 2026-11-20] torque-speed envelope (scalar or one per actuator); None = off.
            motor_max_rpm [rpm], motor_max_rpm_band [rpm]: [SENECA LOCAL CHANGE 2026-11-23] speed cap of the envelope
                (needs motor_peak_torque); None = off.
            motion_interp, motion_max_speed_dps [deg/s]: [SENECA LOCAL CHANGE 2026-12-21] interpolate the command over
                the control step, with its slope as velocity feedforward (0x400 loop); False = off. Excludes
                cmd_max_speed_dps (the interpolation already limits the speed). motion_vel_ff: weight of the
                velocity feedforward (1 = the firmware's trajectory playback, 0 = position only, damping on qdot).
            tf_delay_range [s, s]: [SENECA LOCAL CHANGE 2026-12-22] the delay is uniform in [min, max], sampled at every
                reset; replaces tf_delay. None = off.
        """
        n = len(env._action_indices)
        self._jnt_names, ctrl_ranges = [], []
        for i in env._action_indices:
            act = env.mjspec.actuators[i]
            for j in env.mjspec.joints:
                if j.name == act.target:
                    assert j.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE), \
                        "Only hinge and slide joints are supported by TFPDControl."
            self._jnt_names.append(act.target)
            ctrl_ranges.append(act.ctrlrange if act.ctrllimited else np.array([-np.inf, np.inf]))
        self._ctrl_ranges = np.array(ctrl_ranges, dtype=float)
        self._qpos_ids = np.concatenate([mj_jntname2qposid(name, env._model) for name in self._jnt_names])
        self._qvel_ids = np.concatenate([mj_jntname2qvelid(name, env._model) for name in self._jnt_names])

        def per_actuator(v, name):
            v = np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()
            assert v.shape == (n,), f"{name}: expected {n} values"
            return v
        self._p_gain = per_actuator(p_gain, "p_gain")
        self._d_gain = per_actuator(d_gain, "d_gain")
        self._center = np.deg2rad(per_actuator(action_center_deg, "action_center_deg"))
        self._half_range = np.deg2rad(per_actuator(action_half_range_deg, "action_half_range_deg"))

        # the controller is called before every physics step (run_with_simulation_frequency)
        self._dt = float(env._model.opt.timestep)
        self._gain = float(tf_gain)
        self._alpha = float(np.exp(-self._dt / tf_tau)) if tf_tau > 0 else 0.0
        d = max(float(tf_delay), 0.0) / self._dt
        self._delay_int = int(np.floor(d))
        self._delay_frac = d - self._delay_int
        self._n_buf = self._delay_int + 2
        # [SENECA LOCAL CHANGE 2026-12-22] random delay per episode
        self._delay_range = None if tf_delay_range is None else tuple(float(v) / self._dt for v in tf_delay_range)
        if self._delay_range is not None:
            assert 0.0 <= self._delay_range[0] <= self._delay_range[1], "tf_delay_range must be 0 <= min <= max"
            self._n_buf = int(np.floor(self._delay_range[1])) + 2

        # [SENECA LOCAL CHANGE 2026-11-20] motor limits
        self._cmd_step = None if cmd_max_speed_dps is None else float(np.deg2rad(cmd_max_speed_dps)) * self._dt
        self._env = motor_peak_torque is not None
        if self._env:
            assert motor_no_load_rpm is not None, "motor_peak_torque needs motor_no_load_rpm"
            rpm = 2 * np.pi / 60
            self._peak = per_actuator(motor_peak_torque, "motor_peak_torque")
            self._w_nl = per_actuator(motor_no_load_rpm, "motor_no_load_rpm") * rpm                      # rad/s
            slope = per_actuator(motor_env_slope_rpm_per_Nm, "motor_env_slope_rpm_per_Nm") * rpm         # rad/s per N.m
            assert np.all(slope <= 0), "motor_env_slope_rpm_per_Nm must be <= 0"
            self._inv_slope = np.where(slope < 0, -1.0 / np.where(slope < 0, slope, -1.0), 1e9)         # N.m per rad/s (vertical envelope: 1e9)
        # [SENECA LOCAL CHANGE 2026-11-23] speed cap of the envelope
        self._cap = motor_max_rpm is not None
        if self._cap:
            assert self._env, "motor_max_rpm needs the torque-speed envelope (motor_peak_torque)"
            assert motor_max_rpm_band > 0, "motor_max_rpm_band must be > 0"
            rpm = 2 * np.pi / 60
            self._w_max = per_actuator(motor_max_rpm, "motor_max_rpm") * rpm                              # rad/s
            self._k_cap = self._peak / (float(motor_max_rpm_band) * rpm)                                 # N.m per rad/s

        # [SENECA LOCAL CHANGE 2026-12-21] motion-mode loop
        self._interp = bool(motion_interp)
        if self._interp:
            assert cmd_max_speed_dps is None, "motion_interp already limits the speed: set cmd_max_speed_dps to null"
            assert np.all(self._p_gain > 0), "motion_interp needs p_gain > 0"
            self._n_ticks = int(env._n_substeps) * int(env._n_intermediate_steps)       # simulation steps per control step
            self._v_max = float(np.deg2rad(motion_max_speed_dps))
            self._ff = float(motion_vel_ff) * self._d_gain / self._p_gain              # kd v as a shift of the command [s]

        super().__init__(env, -np.ones(n), np.ones(n), **kwargs)

    @property
    def run_with_simulation_frequency(self):
        return True

    def init_state(self, env: Any, key: Any, model: Union[MjModel, Model], data: Union[MjData, Data],
                   backend: ModuleType) -> TFPDControlState:
        assert_backend_is_supported(backend)
        return self._rest_state(data.qpos[self._qpos_ids], backend)

    def reset(self, env: Any, model: Union[MjModel, Model], data: Union[MjData, Data], carry: Any,
              backend: ModuleType) -> Tuple[Union[MjData, Data], Any]:
        """Start at rest on the reset pose (called after the initial state handler set qpos)."""
        assert_backend_is_supported(backend)
        state = self._rest_state(data.qpos[self._qpos_ids], backend)
        if self._delay_range is not None:       # [SENECA LOCAL CHANGE 2026-12-22]
            if backend == np:
                u = np.random.uniform()
            else:
                key, _k = jax.random.split(carry.key)
                carry, u = carry.replace(key=key), jax.random.uniform(_k)
            lo, hi = self._delay_range
            state = state.replace(delay=backend.asarray(lo + (hi - lo) * u, dtype=backend.float32))
        return data, carry.replace(control_func_state=state)

    def _rest_state(self, q, backend):
        """Filter, delay buffer and (motion_interp) interpolation at rest on the angles q."""
        rest = self._at_rest_command(q)
        state = TFPDControlState(filt=q, delay_buf=backend.tile(rest, (self._n_buf, 1)))
        if self._interp:                        # [SENECA LOCAL CHANGE 2026-12-21]
            state = state.replace(path=rest, start=rest, tick=backend.zeros((), dtype=backend.int32))
        if self._delay_range is not None:       # [SENECA LOCAL CHANGE 2026-12-22] middle of the range until a reset
            state = state.replace(delay=backend.asarray(0.5 * sum(self._delay_range), dtype=backend.float32))
        return state

    def _at_rest_command(self, q):
        """Command whose steady-state output of G(s) is q."""
        return self._center + (q - self._center) / self._gain

    def generate_action(self, env: Any, action: Union[np.ndarray, jax.Array], model: Union[MjModel, Model],
                        data: Union[MjData, Data], carry: Any,
                        backend: ModuleType) -> Tuple[Union[np.ndarray, jax.Array], Any]:
        assert_backend_is_supported(backend)
        state = carry.control_func_state
        command = self._center + action * self._half_range                        # commanded angle [rad]
        if self._cmd_step is not None:          # [SENECA LOCAL CHANGE 2026-11-20] slew-rate limit of the command
            prev = state.delay_buf[0]
            command = prev + backend.clip(command - prev, -self._cmd_step, self._cmd_step)

        new = {}
        if self._interp:                        # [SENECA LOCAL CHANGE 2026-12-21] 0x400 loop: interpolation + feedforward
            start = backend.where(state.tick == 0, state.path, state.start)
            v = backend.clip((command - start) / (self._n_ticks * self._dt), -self._v_max, self._v_max)
            path = state.path + v * self._dt
            new = dict(path=path, start=start, tick=(state.tick + 1) % self._n_ticks)
            command = path + self._ff * v       # kp (p - q) + kd (v - qdot) = kp (p + kd/kp v - q) - kd qdot

        # delay: newest command first, interpolate between the two samples around Td
        buf = backend.concatenate([command[None, :], state.delay_buf[:-1]], axis=0)
        if self._delay_range is None:
            delayed = ((1.0 - self._delay_frac) * buf[self._delay_int]
                       + self._delay_frac * buf[self._delay_int + 1])
        else:                                   # [SENECA LOCAL CHANGE 2026-12-22] delay of this episode
            i = backend.clip(backend.floor(state.delay).astype(backend.int32), 0, self._n_buf - 2)
            frac = state.delay - i
            delayed = (1.0 - frac) * buf[i] + frac * buf[i + 1]

        # first order lag (exact for a command held over dt), gain K
        target = self._center + self._gain * (delayed - self._center)
        filt = self._alpha * state.filt + (1.0 - self._alpha) * target

        # stiff PD on the filtered angle, saturated at the motor torque limits
        torque = (self._p_gain * (filt - data.qpos[self._qpos_ids])
                  - self._d_gain * data.qvel[self._qvel_ids])
        if self._env:                           # [SENECA LOCAL CHANGE 2026-11-20] torque-speed envelope
            w = data.qvel[self._qvel_ids]
            drive = backend.clip((self._w_nl - backend.abs(w)) * self._inv_slope, 0.0, self._peak)
            if self._cap:                       # [SENECA LOCAL CHANGE 2026-11-23] speed cap
                drive = backend.minimum(drive, backend.clip((self._w_max - backend.abs(w)) * self._k_cap, 0.0, self._peak))
            upper = backend.where(w > 0, drive, self._peak)
            lower = -backend.where(w < 0, drive, self._peak)
            torque = backend.clip(torque, lower, upper)
        torque = backend.clip(torque, self._ctrl_ranges[:, 0], self._ctrl_ranges[:, 1])

        carry = carry.replace(control_func_state=state.replace(filt=filt, delay_buf=buf, **new))
        return torque, carry
