"""
par_manivelas.py — par y velocidad de los 8 motores de manivela de un agente RR con TFPDControl, medidos en CADA
subpaso de simulación (se envuelve TFPDControl.generate_action), en un rollout determinista.

    python analisis/mecanismos_rr/par_manivelas.py --agent 2026-11-22/HH-MM-SS [--n_envs 16] [--n_steps 400]
                                                    [--umbral 30] [--nominal 10.5]

Desde simulacion/ (con SENECA_HOME; GPU). Muestrear el par cada paso de control (10 ms) oculta vibraciones más rápidas
del PD (2026-11-20: kd 25 con paso de 1 ms hacía vibrar el rotor y el par se veía "sostenido"), por eso se mide aquí
por subpaso. Imprime por manivela: par RMS, p99, máximo, fracción del tiempo con |par| >= umbral, velocidad máxima.
2026-11-23: se excluyen los `--post_reset` pasos de control que siguen a cada reinicio de episodio: el robot aparece en
una pose de la referencia y las primeras acciones quedan lejos de la pose de las manivelas; sin límite de comando eso da
picos de par y velocidad que no son de la marcha (83 % de los saltos de comando > 20° caían en los 5 pasos tras un
reinicio).
"""
import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

SIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIM / "seneca_loco" / "simulation" / "training"))
import eval_rr                                                      # noqa: E402
from loco_mujoco.algorithms import PPOJax                           # noqa: E402

ART = SIM / "seneca_loco" / "artifacts" / "trained_agents_rr"
RPM = 60 / (2 * np.pi)


def medir(path, n_envs=16, n_steps=400, warmup=50, post_reset=20):
    conf, st0 = PPOJax.load_agent(str(path))
    config = conf.config
    env = eval_rr._make_env(config, n_envs)
    cf = env._control_func
    acts = [env.mjspec.actuators[i].name for i in env._action_indices]
    log = []
    orig = cf.generate_action

    def wrapped(env_, action, model, data, carry, backend):
        torque, carry2 = orig(env_, action, model, data, carry, backend)
        jax.debug.callback(lambda w, t: log.append((np.asarray(w), np.asarray(t))), data.qvel[cf._qvel_ids], torque)
        return torque, carry2

    cf.generate_action = wrapped
    wenv = PPOJax._wrap_env(env, config.experiment)
    ts = st0.train_state

    @jax.jit
    def step(obs, st):
        (pi, _), _ = conf.network.apply({"params": ts.params, "run_stats": ts.run_stats}, obs, mutable=["run_stats"])
        obs, rew, ab, done, info, st = wenv.step(st, pi.mean())
        return obs, st, ab, done

    obs, st = wenv.reset(jnp.stack(jax.random.split(jax.random.key(0), n_envs)))
    falls = np.zeros(n_envs, bool)
    since = np.zeros(n_envs, int)              # control steps since the last reset of each env
    keep = []
    for t in range(n_steps):
        keep.append((since >= post_reset) & (t >= warmup))
        obs, st, ab, done = step(obs, st)
        falls |= np.asarray(ab).astype(bool)
        since = np.where(np.asarray(done).astype(bool), 0, since + 1)
    jax.effects_barrier()
    sub = int(round(float(env.dt) / float(env._model.opt.timestep)))
    mask = np.repeat(np.array(keep), sub, axis=0)[:, :, None]          # [T * sub, n_envs, 1]
    # under vmap the debug callback runs once per env (in env order) -> reshape to [T * sub, n_envs, n_act]
    shape = (n_steps * sub, n_envs, -1)
    W = np.where(mask, np.array([x[0] for x in log]).reshape(shape), np.nan)   # excluded samples -> NaN
    F = np.where(mask, np.array([x[1] for x in log]).reshape(shape), np.nan)
    return acts, W, F, falls, config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True, help="carpeta en trained_agents_rr (p. ej. 2026-11-21/01-28-15) o ruta a un .pkl")
    ap.add_argument("--n_envs", type=int, default=16)
    ap.add_argument("--n_steps", type=int, default=400)
    ap.add_argument("--umbral", type=float, default=30.0, help="par [N·m] contra el que se mide la fracción del tiempo")
    ap.add_argument("--nominal", type=float, default=10.5, help="par nominal de referencia [N·m] (X4-36-L: 10.5)")
    ap.add_argument("--post_reset", type=int, default=20, help="pasos de control excluidos tras cada reinicio")
    a = ap.parse_args()
    path = Path(a.agent) if a.agent.endswith(".pkl") else ART / a.agent / "PPOJax_final.pkl"
    acts, W, F, falls, config = medir(path, a.n_envs, a.n_steps, post_reset=a.post_reset)
    cp = config.experiment.env_params.control_params
    print(f"{path}\n  kd {cp.d_gain}, paso {config.experiment.env_params.get('timestep', 'XML')}, "
          f"límites: pico {cp.get('motor_peak_torque')}, comando {cp.get('cmd_max_speed_dps')} dps | caídos "
          f"{int(falls.sum())}/{a.n_envs}")
    print(f"  par de los motores por subpaso [N·m] (nominal de referencia {a.nominal}):")
    for i, n in enumerate(acts):
        t, w = np.abs(F[..., i]), np.abs(W[..., i]) * RPM
        t, w = t[np.isfinite(t)], w[np.isfinite(w)]
        print(f"    {n}: RMS {np.sqrt(np.mean(t ** 2)):5.1f}  p99 {np.percentile(t, 99):5.1f}  máx {t.max():6.1f}  "
              f">= {a.umbral:g} N·m {100 * np.mean(t >= a.umbral - 1e-3):4.1f} %  |  rpm máx {w.max():5.0f}  p99 "
              f"{np.percentile(w, 99):5.0f}")
    t, p = np.abs(F), np.abs(F * W)
    t, p = t[np.isfinite(t)], p[np.isfinite(p)]
    print(f"  total: RMS {np.sqrt(np.mean(t ** 2)):.1f} N·m, >= {a.umbral:g} N·m {100 * np.mean(t >= a.umbral - 1e-3):.2f} % | "
          f"potencia |tau omega| media {p.mean():.1f} W, RMS {np.sqrt(np.mean(p ** 2)):.1f}, p99 {np.percentile(p, 99):.0f}, "
          f"máx {p.max():.0f} W")
    return 0


if __name__ == "__main__":
    sys.exit(main())
