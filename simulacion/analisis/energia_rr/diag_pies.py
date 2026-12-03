"""
Datos para hallazgos.ipynb (GPU): trayectoria de los pies respecto al tronco de varios agentes RR y de su
referencia, y ángulo de las manivelas en la referencia.

    python analisis/energia_rr/diag_pies.py            # desde simulacion/, deja datos/pies.npz

Por agente (rollout determinista, 8 entornos × 500 pasos, sin los 100 primeros): x del pie − x del tronco y z del
pie (mundo), velocidad del tronco, y lo mismo para el cuadro de referencia que el entorno sigue en cada paso.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(SIM / "seneca_loco"))
sys.path.insert(0, str(HERE))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from loco_mujoco.algorithms import PPOJax
from loco_mujoco.trajectory.dataclasses import Trajectory

import rollout as R

ART = SIM / "seneca_loco/artifacts/trained_agents_rr"
AGENTES = {"b1737": "2026-11-04/17-37-28", "t0643": "2026-11-11/06-43-54", "t0821": "2026-11-11/08-21-19",
           "t2050": "2026-11-11/20-50-08"}
REF = SIM / "seneca_loco/data/processed_data/trajectory_adapted_rr_1p40.npz"


def pies(agent, n_envs=8, n_steps=500, skip=100):
    conf, state = PPOJax.load_agent(str(ART / agent / "PPOJax_final.pkl"))
    env = R.make_env(conf.config, n_envs, R.build_spec(None))
    m = env.model
    feet = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{l}_foot_mimic") for l in R.LEGS])
    tsites = list(env.th.traj.info.site_names)
    tfeet = np.array([tsites.index(f"{l}_foot_mimic") for l in R.LEGS])
    tbase = tsites.index("base_mimic")
    tq, tv, tsx = env.th.traj.data.qpos, env.th.traj.data.qvel, env.th.traj.data.site_xpos
    split = env.th.traj.data.split_points
    wenv = PPOJax._wrap_env(env, conf.config.experiment)
    ts = state.train_state

    @jax.jit
    def step(carry, _):
        ts, obs, st = carry
        (pi, _), upd = conf.network.apply({"params": ts.params, "run_stats": ts.run_stats}, obs, mutable=["run_stats"])
        ts = ts.replace(run_stats=upd["run_stats"])
        obs, rew, absorbing, done, info, st = wenv.step(st, pi.mean())
        s = R._inner(st)
        tr = s.additional_carry.traj_state
        idx = split[tr.traj_no] + tr.subtraj_step_no
        return (ts, obs, st), dict(
            fx=s.data.site_xpos[:, feet, 0] - s.data.qpos[:, :1], fz=s.data.site_xpos[:, feet, 2],
            vx=s.data.qvel[:, 0], rfx=tsx[idx][:, tfeet, 0] - tsx[idx][:, tbase, 0][:, None],
            rfz=tsx[idx][:, tfeet, 2], ref_vx=tv[idx][:, 0], absorbing=absorbing)

    rng = jax.random.key(0)
    rng, *keys = jax.random.split(rng, n_envs + 1)
    obs, st = wenv.reset(jnp.stack(keys))
    carry, outs = (ts, obs, st), []
    for _ in range(n_steps):
        carry, o = step(carry, None)
        outs.append(jax.device_get(o))
    o = {k: np.stack([x[k] for x in outs])[skip:] for k in outs[0]}
    o["dt"] = float(env.dt)
    return o


def manivelas_referencia():
    t = Trajectory.load(str(REF))
    adr, i = {}, 0
    for n in t.info.joint_names:
        adr[n] = i
        i += 7 if n == "root" else 1
    q = np.asarray(t.data.qpos)
    return np.degrees(np.stack([q[:, adr[f"{a}_joint"]] for a in R.ACTS], 1))


def main():
    out = {"ref_crank_deg": manivelas_referencia(), "acts": np.array(R.ACTS), "legs": np.array(R.LEGS)}
    for tag, agent in AGENTES.items():
        o = pies(agent)
        print(f"{agent}: vx {o['vx'].mean():+.3f} (ref {o['ref_vx'].mean():+.3f}), caídas {int(o['absorbing'].sum())}",
              flush=True)
        out.update({f"{tag}_{k}": v for k, v in o.items()})
    np.savez_compressed(HERE / "datos/pies.npz", **out)
    print("escrito", HERE / "datos/pies.npz")


if __name__ == "__main__":
    main()
