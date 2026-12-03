"""
Rollout determinista de un agente RR registrando lo que hace falta para el análisis de par y energía.

    python analisis/energia_rr/rollout.py --agent <pkl> --out <npz> [--motors X4-36-L] [--n_envs 32] [--n_steps 1000]
    python analisis/energia_rr/rollout.py --agent <pkl> --out <npz> --motors fr_rr1=X6-50-L,fr_rr2=X4-36-L,...

(desde simulacion/). Sin --motors usa el modelo tal cual (senecabot_loco_rr.xml: motores sin masa, par limitado a
la ctrlrange del XML, 120 / 32 N·m). Con --motors el modelo se modifica en memoria (MjSpec):
  * cada motor se añade como masa puntual en el torso, en el eje de su manivela (B para RR 1, O para RR 2), porque
    en la pata RR los 8 motores van montados en el torso;
  * la ctrlrange de cada actuador pasa a ± el par de pico del motor (TFPDControl satura el PD ahí).
La inercia del rotor reflejada por el reductor no está en el catálogo y no se modela (armature del XML = 0.01).

Registra por paso de control (dt = 0.01 s) y por entorno: par de cada manivela (`actuator_force`, N·m, salida del
motor), velocidad y ángulo de la manivela, acción, rodillas/tobillos y su referencia, velocidad y altura del tronco,
alturas de los pies y caídas (absorbing).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
SIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIM / "seneca_loco"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from omegaconf import OmegaConf

from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJax
from loco_mujoco.task_factories.dataset_confs import CustomDatasetConf
from loco_mujoco.trajectory.dataclasses import Trajectory

from simulation.config import paths
import motores as M

LEGS = ("fr", "fl", "br", "bl")
ACTS = [f"{l}_rr{k}" for l in LEGS for k in (1, 2)]
XML = SIM / "seneca_loco" / "simulation" / "assets" / "xml" / "senecabot_loco_rr.xml"


def parse_motors(s):
    """'X4-36-L' (los 8 iguales) o 'fr_rr1=X6-50-L,fr_rr2=...' -> dict actuador -> modelo."""
    if s is None:
        return None
    if "=" not in s:
        return {a: s for a in ACTS}
    d = dict(kv.split("=") for kv in s.split(","))
    assert set(d) == set(ACTS), f"faltan actuadores: {set(ACTS) - set(d)}"
    return d


def build_spec(motors=None):
    spec = mujoco.MjSpec.from_file(str(XML))
    if motors:
        base = spec.body("base")
        for leg in LEGS:
            for k, body in ((1, f"{leg}_rr1_l1"), (2, f"{leg}_rr2_l3")):
                act = f"{leg}_rr{k}"
                mot = M.load_motor(motors[act])
                base.add_geom(name=f"{act}_motor", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.025, 0.02, 0],
                              pos=spec.body(body).pos, quat=[0.7071068, 0.7071068, 0, 0], mass=mot.mass,
                              contype=0, conaffinity=0, group=1, rgba=[0.2, 0.2, 0.2, 1])
                spec.actuator(act).ctrlrange = [-mot.peak, mot.peak]
    return spec


def _inner(state):
    while hasattr(state, "env_state"):
        state = state.env_state
    return state


def make_env(config, n_envs, spec):
    OmegaConf.set_struct(config, False)
    ep = OmegaConf.to_container(config.experiment.env_params, resolve=True)
    ep["headless"] = True
    ep["record_camera"] = None
    ep["nconmax"] = max(64, 13 * n_envs)
    ep["spec"] = spec
    ref = config.get("reference")
    if config.get("finetune") is not None and config.finetune.get("reference") is not None:
        ref = config.finetune.reference
    traj = Trajectory.load(paths.PROJECT_ROOT / str(ref))
    factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
    return factory.make(**ep, custom_dataset_conf=CustomDatasetConf(traj=traj))


def rollout(agent, motors=None, n_envs=32, n_steps=1000, seed=0):
    agent_conf, agent_state = PPOJax.load_agent(str(agent))
    config = agent_conf.config
    spec = build_spec(motors)
    env = make_env(config, n_envs, spec)
    model = env.model
    jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    kn = [f"{l}_{j}" for l in LEGS for j in ("knee", "ankle")]
    kq = np.array([model.jnt_qposadr[jid(f"{n}_joint")] for n in kn])
    cq = np.array([model.jnt_qposadr[jid(f"{a}_joint")] for a in ACTS])
    cd = np.array([model.jnt_dofadr[jid(f"{a}_joint")] for a in ACTS])
    act_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in ACTS])
    feet = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{l}_foot_mimic") for l in LEGS])

    wenv = PPOJax._wrap_env(env, config.experiment)
    ts = agent_state.train_state
    ts.params["log_std"] = np.ones_like(ts.params["log_std"]) * -np.inf      # determinista
    traj_qpos, traj_qvel = env.th.traj.data.qpos, env.th.traj.data.qvel
    split = env.th.traj.data.split_points

    @jax.jit
    def step(carry, key):
        ts, obs, st = carry
        (pi, _), upd = agent_conf.network.apply({"params": ts.params, "run_stats": ts.run_stats}, obs,
                                                mutable=["run_stats"])
        ts = ts.replace(run_stats=upd["run_stats"])
        a = pi.sample(seed=key)
        obs, rew, absorbing, done, info, st = wenv.step(st, a)
        s = _inner(st)
        tr = s.additional_carry.traj_state
        idx = split[tr.traj_no] + tr.subtraj_step_no
        out = dict(tau=s.data.actuator_force[:, act_ids], omega=s.data.qvel[:, cd], qc=s.data.qpos[:, cq],
                   a=jnp.clip(a, -1, 1), q=s.data.qpos[:, kq], ref=traj_qpos[idx][:, kq],
                   vx=s.data.qvel[:, 0], ref_vx=traj_qvel[idx][:, 0], z=s.data.qpos[:, 2], z_ref=traj_qpos[idx][:, 2],
                   foot_z=s.data.site_xpos[:, feet, 2], rew=s.reward, absorbing=absorbing)
        return (ts, obs, st), out

    rng = jax.random.key(seed)
    rng, *keys = jax.random.split(rng, n_envs + 1)
    obs, st = wenv.reset(jnp.stack(keys))
    carry, outs = (ts, obs, st), []
    for k in jax.random.split(rng, n_steps):
        carry, o = step(carry, k)
        outs.append(jax.device_get(o))
    o = {k: np.stack([x[k] for x in outs]) for k in outs[0]}
    o["absorbing"] = o["absorbing"].astype(bool)
    o["alive"] = np.cumprod(~o["absorbing"], axis=0).astype(bool)
    o.update(dt=float(env.dt), total_mass=float(model.body_mass.sum()), acts=np.array(ACTS), legs=np.array(LEGS),
             joint_names=np.array(kn), ctrlrange=model.actuator_ctrlrange[act_ids],
             motors=np.array([motors[a] if motors else "" for a in ACTS]), agent=str(agent))
    return o


def save(path, o):
    """npz comprimido, flotantes en float32 (los rollouts de 32 x 1000 pasos ocupan ~5 MB)."""
    np.savez_compressed(path, **{k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype == np.float64
                                     else v) for k, v in o.items()})


def resumen(o):
    al = o["alive"]
    vx = np.where(al, o["vx"], np.nan)
    err = np.where(al[..., None], o["q"] - o["ref"], np.nan)
    first = o["absorbing"] & np.vstack([np.ones((1, al.shape[1]), bool), al[:-1]])
    return dict(falls=int(first.sum()), envs_fallen=int((~al[-1]).sum()), speed=float(np.nanmean(vx)),
                speed_ref=float(np.mean(o["ref_vx"])), z=float(np.nanmean(np.where(al, o["z"], np.nan))),
                rms_deg=float(np.degrees(np.sqrt(np.nanmean(err ** 2)))), mass=o["total_mass"],
                sat=float(np.mean(np.abs(o["tau"][al]) >= 0.999 * o["ctrlrange"][:, 1])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--motors", default=None)
    ap.add_argument("--n_envs", type=int, default=32)
    ap.add_argument("--n_steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    o = rollout(a.agent, parse_motors(a.motors), a.n_envs, a.n_steps, a.seed)
    save(a.out, o)
    print(resumen(o))
