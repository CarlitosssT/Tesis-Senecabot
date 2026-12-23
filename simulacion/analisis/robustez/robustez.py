"""
robustez.py — ¿aguanta el agente final (A par, X4-36-L, 0.70 m/s) cuando el robot no es exactamente el modelo?

Solo evalúa (no entrena). Cada condición cambia una cosa del modelo nominal, corre la política determinista en 64
robots x 500 pasos de control (5 s, ~4 ciclos) y mide caídas, velocidad, RMS de rodilla/tobillo y par/velocidad de las manivelas.

    cd simulacion
    export SENECA_HOME=$PWD/seneca_loco
    python analisis/robustez/robustez.py [--grupos nominal inercia ...] [--rehacer] [--agent 2026-11-23/15-53-56]

Escribe datos/<agente>.json (una entrada por condición; las que ya están no se repiten salvo --rehacer).
Las figuras y la tabla las hace resumen.py.

Detalles que importan al leer los números:
  * "Caída" = estado absorbente del entrenamiento: tronco 6 cm por debajo (o por encima) del rango de altura de la
    referencia, o inclinado más de 30° sobre su rango. Es más estricto que tocar el suelo.
  * Las estadísticas del normalizador de observaciones quedan congeladas, como en un robot real (eval_rr.py las sigue
    actualizando; en el caso nominal la diferencia es despreciable).
  * El par se acumula en CADA subpaso de simulación (no cada 10 ms) y se excluyen los 20 pasos tras cada reinicio.
  * El término D del PD de TFPDControl es explícito: inestable si kd*dt/I > 2. Con inercias menores que la nominal se
    reduce el paso para dejar kd*dt/I <= 1.25, como en el nominal; si no, se mediría la discretización y no el robot.
  * El ruido se aplica al estado que se mediría en el robot (y a los sitios que se calculan con él), no a la referencia.
    Es blanco, a 100 Hz y sin filtrar: más duro que una IMU con estimador.
  * El peso lo carga la punta de la cápsula del metatarso, no la esfera `*_foot`: ese contacto usa la fricción del suelo
    (1.0), no los 0.8 del pie. Por eso la fricción se cambia en todas las piezas (cambiar solo el pie no hace nada).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(SIM / "seneca_loco" / "simulation" / "training"))
import eval_rr                                                                     # noqa: E402
from loco_mujoco.core.utils.math import calculate_relative_site_quatities          # noqa: E402
from loco_mujoco.algorithms import PPOJax                                          # noqa: E402
from loco_mujoco.environments.quadrupeds.senecabot_rr import SenecaBotRR           # noqa: E402

ART = SIM / "seneca_loco" / "artifacts" / "trained_agents_rr"
RPM = 60 / (2 * np.pi)
LEGS = eval_rr.LEGS
TAU, TD = 0.014612171384488929, 0.005340280763591637          # G(s) identificada (modo 0x400)
N_ACT = 8

# ruido gaussiano por paso de control (1 sigma): z [m], cuaternión, q [rad], v lineal, v angular, dq
RUIDO = {
    "bajo": dict(z=0.01, quat=np.radians(1) / 2, q=np.radians(0.5), v=0.1, w=0.1, dq=0.2),
    "alto": dict(z=0.02, quat=np.radians(2) / 2, q=np.radians(1.0), v=0.2, w=0.2, dq=0.5),
}


GRUPOS_RUIDO = {"altura y orientación": ["z", "quat"], "articulaciones": ["q", "dq"], "velocidad del tronco": ["v", "w"]}


def condiciones():
    """[(grupo, etiqueta, parámetros)]. Parámetros ausentes = nominal."""
    c = [("nominal", "nominal", {})]
    c += [("inercia", f"inercia {v:g} kg·m²", dict(armature=v)) for v in (0.02, 0.026, 0.039, 0.07, 0.106)]
    c += [("masa", f"torso +{v:g} kg", dict(dmasa=v)) for v in (1.0, 2.0, 3.0)]
    c += [("empujon", f"empujón {v:g} m/s cada 2 s", dict(push=v)) for v in (0.3, 0.6)]
    c += [("friccion_suelo", f"fricción {v:g}", dict(mu=v)) for v in (0.3, 0.4, 0.6, 0.8)]
    c += [("ruido", f"ruido {k}", dict(ruido=k)) for k in RUIDO]
    c += [("actuador", f"retardo {v * 1e3:.0f} ms", dict(td=v)) for v in (0.010, 0.015, 0.020)]
    c += [("actuador", f"tau ×{v:g} ({TAU * v * 1e3:.0f} ms)", dict(tau=TAU * v)) for v in (2.0, 3.0)]
    c += [("actuador", f"velocidad del motor ×{v:g}", dict(volt=v)) for v in (0.9, 0.8)]
    c += [("actuador", f"fricción seca del motor {v:g} N·m", dict(fric=v)) for v in (0.2, 1.0)]
    c += [("masa", f"centro de masa {v * 100:+.0f} cm en x", dict(dcom=v)) for v in (-0.03, 0.03)]
    # diagnóstico: qué medición es la que no tolera ruido (nivel bajo, un grupo a la vez)
    c += [("ruido", f"ruido bajo solo en {k}", dict(ruido="bajo", solo=v)) for k, v in GRUPOS_RUIDO.items()]
    # lazo del modo 0x400 en vez de G(s) + PD rígido: par = kp (p - q) + kd (v - dq), con p interpolada entre comandos y v su
    # pendiente (vff = 1), como la reproducción de trayectorias del firmware (TFPDControl motion_interp); retardo de 5 ms y la inercia
    # identificada en los registros de sysid (identificar_inercia.py; supone que se grabaron con kp 20, kd 1)
    c += [("lazo_motor", f"lazo 0x400 kp {kp:g} kd {kd:g}, inercia 0.026", dict(kp=kp, kd=kd, tau=0.0, armature=0.026))
          for kp, kd in ((20.0, 1.0), (500.0, 5.0))]
    # 2026-12-22, etapa 2: lo que el agente verá a la vez en el robot
    c += [("combinado", f"retardo {v * 1e3:.0f} ms + ruido {k}", dict(td=v, ruido=k)) for v, k in ((0.010, "bajo"), (0.015, "alto"))]
    # filtro de estado en el robot (SensorNoiseRandomizer.filter_gain), añadido a un agente que no se entrenó con él
    base, con_v = dict(z=0.1, quat=0.1, v=1.0, w=1.0), dict(z=0.1, quat=0.1, v=0.4, w=1.0)
    c += [("filtro", "filtro completo sin ruido", dict(ruido="bajo", nivel=0.0, filtro=con_v)),
          ("filtro", "filtro z y orientación, ruido bajo", dict(ruido="bajo", filtro=base)),
          ("filtro", "filtro completo, ruido bajo", dict(ruido="bajo", filtro=con_v)),
          ("filtro", "filtro completo, ruido alto", dict(ruido="alto", filtro=con_v)),
          ("filtro", "filtro completo, ruido bajo + 15 ms", dict(ruido="bajo", td=0.015, filtro=con_v))]
    # etapa 3: comprueba que SensorNoiseRandomizer aplica fricción, centro de masa y empujones por robot en MJWarp (deben dar
    # lo mismo que las condiciones "friccion_suelo", "masa" y "empujon", que cambian el modelo compilado)
    c += [("chequeo", "aleatorizador: fricción 0.3", dict(azar=dict(friction_range=[0.3, 0.3]))),
          ("chequeo", "aleatorizador: centro de masa -3 cm", dict(azar=dict(com_x_range=[-0.03, -0.03]))),
          ("chequeo", "aleatorizador: empujones hasta 0.6 m/s", dict(azar=dict(push_max=0.6)))]
    c += [("combinado", "empujón 0.3 m/s + retardo 10 ms + ruido bajo", dict(push=0.3, td=0.010, ruido="bajo"))]
    return c


@struct.dataclass
class Estado:                       # estado de TFPDControl + acumuladores por manivela
    ctrl: struct.PyTreeNode         # estado de TFPDControl
    t2: jax.Array                   # suma de par^2
    pico: jax.Array                 # subpasos con |par| >= 99.9 % del pico
    wmax: jax.Array                 # |velocidad| máxima del paso de control en curso


def hacer_env(config, n_envs, p):
    """Entorno del agente con los cambios de `p`, aplicados al modelo compilado antes de pasarlo a MJWarp."""
    OmegaConf.set_struct(config, False)
    ep = config.experiment.env_params
    cp = ep.control_params
    # con filtro (de la condición o del agente) el ruido entra dentro del entorno, antes del filtro; sin él, en ruido_fn
    filtro = p.get("filtro") or (ep.get("domain_randomization_params") or {}).get("filter_gain")
    if filtro and "ruido" in p:
        r = {k: v if p.get("solo") is None or k in p["solo"] else 0.0 for k, v in RUIDO[p["ruido"]].items()}
        ep["domain_randomization_type"] = "SensorNoiseRandomizer"
        ep["domain_randomization_params"] = dict(std={k: float(v) for k, v in r.items()}, filter_gain=dict(filtro),
                                                 level_range=[p.get("nivel", 1.0)] * 2)
    if "azar" in p:
        ep["domain_randomization_type"] = "SensorNoiseRandomizer"
        ep["domain_randomization_params"] = dict(std={k: 0.0 for k in RUIDO["bajo"]}, level_range=[0.0, 0.0], **p["azar"])
    if "tau" in p:
        cp["tf_tau"] = float(p["tau"])
    if "kp" in p:
        cp["p_gain"], cp["d_gain"], cp["tf_gain"], cp["cmd_max_speed_dps"], cp["motion_interp"] = p["kp"], p["kd"], 1.0, None, True
    if "td" in p:
        cp["tf_delay"] = float(p["td"])
    if "volt" in p:                                            # batería baja: la recta par-velocidad se corre hacia abajo
        cp["motor_no_load_rpm"] = float(cp.motor_no_load_rpm) * p["volt"]
        cp["motor_max_rpm"] = float(cp.motor_max_rpm) * p["volt"]
    arm = p.get("armature")
    if arm is not None:
        kd = float(np.max(np.asarray(cp.d_gain)))
        dt, n = float(ep.timestep), int(ep.n_substeps)
        while kd * dt / arm > 1.25 + 1e-9:
            dt, n = dt / 2, n * 2
        ep["timestep"], ep["n_substeps"] = dt, n

    orig = SenecaBotRR.load_mujoco

    def load(self, *a, **k):
        _, m, data, spec = orig(self, *a, **k)
        jid = lambda s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, s)
        dofs = [m.jnt_dofadr[jid(f"{l}_rr{i}_joint")] for l in LEGS for i in (1, 2)]
        if arm is not None:
            assert np.isclose(m.dof_armature[dofs], [[0.01], [0.026]]).all(1).any(), "inercia nominal de las manivelas inesperada"
            m.dof_armature[dofs] = arm
        if "fric" in p:
            m.dof_frictionloss[dofs] = p["fric"]
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        if "dmasa" in p:                                       # carga puntual en el centro de masa del torso
            m.body_mass[b] += p["dmasa"]
        if "dcom" in p:
            m.body_ipos[b, 0] += p["dcom"]
        if "mu" in p:
            m.geom_friction[:, 0] = p["mu"]                    # suelo y todas las piezas de la pata, ver docstring
        if p:
            mujoco.mj_setConst(m, mujoco.MjData(m))            # masas de subárbol e inercias inversas de los contactos
        return m, m, mujoco.MjData(m), spec

    SenecaBotRR.load_mujoco = load
    try:
        env = eval_rr._make_env(config, n_envs, keep_noise=bool(filtro and "ruido" in p) or "azar" in p)
    finally:
        SenecaBotRR.load_mujoco = orig
    return env


def instrumentar(env, p):
    """Acumula par y velocidad de las manivelas en cada subpaso y, si se pide, da los empujones."""
    cf = env._control_func
    init, reset, gen = cf.init_state, cf.reset, cf.generate_action
    peak = float(np.max(cf._peak))

    def init_state(env_, key, model, data, backend):
        z = jnp.zeros(N_ACT)
        return Estado(init(env_, key, model, data, backend), z, z, z)

    def reset_(env_, model, data, carry, backend):
        old = carry.control_func_state
        data, carry = reset(env_, model, data, carry, backend)
        return data, carry.replace(control_func_state=old.replace(ctrl=carry.control_func_state))

    def generate(env_, action, model, data, carry, backend):
        old = carry.control_func_state
        tq, carry = gen(env_, action, model, data, carry.replace(control_func_state=old.ctrl), backend)
        w = jnp.abs(data.qvel[cf._qvel_ids])
        return tq, carry.replace(control_func_state=old.replace(
            ctrl=carry.control_func_state, t2=old.t2 + tq ** 2, pico=old.pico + (jnp.abs(tq) >= 0.999 * peak),
            wmax=jnp.maximum(old.wmax, w)))
    cf.init_state, cf.reset, cf.generate_action = init_state, reset_, generate

    pre, dv = env._mjx_simulation_pre_step, p.get("push", 0.0)

    def pre_step(model, data, carry):
        model, data, carry = pre(model, data, carry)
        s = carry.control_func_state
        z = jnp.zeros(N_ACT)                                   # contadores del paso de control que empieza
        carry = carry.replace(control_func_state=s.replace(t2=z, pico=z, wmax=z))
        if dv:
            t = carry.cur_step_in_episode
            ang = jax.random.uniform(jax.random.fold_in(carry.key, t), maxval=2 * jnp.pi)
            kick = jnp.where(t % 200 == 100, dv, 0.0) * jnp.array([jnp.cos(ang), jnp.sin(ang)])
            data = data.replace(qvel=data.qvel.at[:2].add(kick))
        return model, data, carry
    env._mjx_simulation_pre_step = pre_step


def ruido_fn(env, nivel, solo=None):
    """obs = [z, quat(4), q(8), v(3), w(3), dq(8)] + [sitios simulados respecto al tronco: pos, ángulo, vel(6)] + [referencia].
    Los sitios no se miden: se calculan con cinemática directa, así que su ruido es el de las articulaciones por el
    jacobiano (en la primera pose de la referencia). Ruido independiente en ellos tocaría valores que en el robot son
    constantes (los sitios fijos al torso), que el normalizador amplifica sin límite."""
    r = {k: v if solo is None or k in solo else 0.0 for k, v in RUIDO[nivel].items()}
    s = np.concatenate([[r["z"]], [r["quat"]] * 4, [r["q"]] * 8, [r["v"]] * 3, [r["w"]] * 3, [r["dq"]] * 8])
    m, g = env._model, env._goal
    ids = np.asarray(g._rel_site_ids)
    q0 = np.asarray(env.th.traj.data.qpos[0], dtype=float)
    jn = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{j}_joint") for l in LEGS for j in ("knee", "ankle")]

    def sitios(dq=None, k=None, vel=None):
        d = mujoco.MjData(m)
        d.qpos[:] = q0
        if k is not None:
            d.qpos[m.jnt_qposadr[jn[k]]] += dq
        if vel is not None:
            d.qvel[m.jnt_dofadr[jn[vel]]] = 1.0
        mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d), mujoco.mj_comVel(m, d)
        a, b, c = calculate_relative_site_quatities(d, ids, g._site_bodyid[ids], g._body_rootid, np)
        return np.concatenate([np.ravel(a), np.ravel(b)]), np.ravel(c)
    h, base = 1e-4, sitios()
    jq = np.stack([(sitios(h, k)[0] - base[0]) / h for k in range(8)], 1)
    jv = np.stack([sitios(vel=k)[1] - base[1] for k in range(8)], 1)
    assert np.abs(jq).max() < 5 and np.abs(jv).max() < 5, "jacobiano de los sitios fuera de rango"
    s, jq, jv = (jnp.asarray(x, jnp.float32) for x in (s, jq, jv))

    def f(obs, key):
        n = s * jax.random.normal(key, (obs.shape[0], len(s)))
        n = jnp.concatenate([n, n[:, 5:13] @ jq.T, n[:, 19:27] @ jv.T], axis=1)
        return obs.at[:, :n.shape[1]].add(n)
    return f


def evaluar(path, p, n_envs=32, n_steps=1000, post_reset=20):
    conf, st0 = PPOJax.load_agent(str(path))
    config = conf.config
    if "tau" in p and "kp" not in p and config.experiment.env_params.control_params.get("motion_interp"):
        return None                                            # agente con el lazo 0x400: no tiene tau de G(s) que variar
    env = hacer_env(config, n_envs, p)
    instrumentar(env, p)
    m = env.model
    adr = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    names = [f"{l}_{j}" for l in LEGS for j in ("knee", "ankle")]
    cols = np.array([adr(f"{n}_joint") for n in names])
    feet = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{l}_foot_mimic") for l in LEGS])
    ruido = ruido_fn(env, p["ruido"], p.get("solo")) if "ruido" in p and getattr(env._domain_randomizer, "_gain", None) is None else None

    wenv = PPOJax._wrap_env(env, config.experiment)
    ts = st0.train_state
    q_ref, v_ref, split = env.th.traj.data.qpos, env.th.traj.data.qvel, env.th.traj.data.split_points
    sub = int(env._n_intermediate_steps) * int(env._n_substeps)

    @jax.jit
    def step(obs, st, key):
        o = ruido(obs, key) if ruido else obs
        (pi, _), _ = conf.network.apply({"params": ts.params, "run_stats": ts.run_stats}, o, mutable=["run_stats"])
        obs, _, ab, done, _, st = wenv.step(st, pi.mean())
        s = eval_rr._inner(st)
        tr, c = s.additional_carry.traj_state, s.additional_carry.control_func_state
        i = split[tr.traj_no] + tr.subtraj_step_no
        qw = s.data.qpos[:, 3:7]
        return obs, st, dict(ab=ab, done=done, q=s.data.qpos[:, cols], qr=q_ref[i][:, cols], vx=s.data.qvel[:, 0], vr=v_ref[i][:, 0],
                             z=s.data.qpos[:, 2], incl=jnp.degrees(jnp.arccos(jnp.clip(1 - 2 * (qw[:, 1] ** 2 + qw[:, 2] ** 2), -1, 1))),
                             pie=s.data.site_xpos[:, feet, 2], t2=c.t2, pico=c.pico, w=c.wmax)

    key = jax.random.key(p.get("seed", 0))
    key, *ks = jax.random.split(key, n_envs + 1)
    obs, st = wenv.reset(jnp.stack(ks))
    d0, ob = eval_rr._inner(st).data, np.asarray(obs)          # el orden que supone ruido_fn
    vcols = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_joint")] for n in names])
    tol = 1.0 if "ruido" in p and ruido is None else 0.0       # con filtro la observación ya trae el ruido
    assert np.allclose(ob[:, 0], d0.qpos[:, 2], atol=1e-4 + tol) and np.allclose(ob[:, 5:13], d0.qpos[:, cols], atol=1e-4 + tol)
    assert np.allclose(ob[:, 13:16], d0.qvel[:, :3], atol=1e-3 + 2 * tol) and np.allclose(ob[:, 19:27], d0.qvel[:, vcols], atol=1e-3 + 4 * tol)
    out = []
    for k in jax.random.split(key, n_steps):
        obs, st, o = step(obs, st, k)
        out.append(jax.device_get(o))
    o = {k: np.stack([x[k] for x in out]) for k in out[0]}

    ab = o["ab"].astype(bool)
    vivo = np.cumprod(~ab, axis=0).astype(bool)                # hasta la primera caída de cada robot
    desde = np.zeros_like(ab, int)
    for t in range(1, n_steps):
        desde[t] = np.where(o["done"][t - 1].astype(bool), 0, desde[t - 1] + 1)
    ok = vivo & (desde >= post_reset) & ~o["done"].astype(bool)
    err = np.degrees(o["q"] - o["qr"])
    nan = lambda x, k: np.where(k.reshape(k.shape + (1,) * (x.ndim - 2)), x, np.nan)
    acts = [f"{l}_rr{i}" for l in LEGS for i in (1, 2)]
    assert acts == [env.mjspec.actuators[i].name for i in env._action_indices]
    t_rms = np.sqrt(np.nanmean(nan(o["t2"], ok) / sub, axis=(0, 1)))
    caido = ~vivo[-1]
    ult = [(o["z"][np.argmax(ab[:, e]) - 1, e], o["incl"][np.argmax(ab[:, e]) - 1, e]) for e in np.where(caido)[0]
           if np.argmax(ab[:, e]) > 0]
    dt = float(env.dt)
    return dict(
        params=p, n_envs=n_envs, n_steps=n_steps, paso_s=float(m.opt.timestep), subpasos=sub, masa_kg=float(m.body_mass.sum()),
        caidos=int(caido.sum()), t_medio_s=float(vivo.sum(0).mean() * dt),
        antes_de_caer=dict(z=[round(float(a), 3) for a, _ in ult], incl=[round(float(b), 1) for _, b in ult]),
        v=float(np.nanmean(nan(o["vx"], vivo))), v_ref=float(o["vr"].mean()),
        rms=float(np.mean(np.sqrt(np.nanmean(nan(err, vivo) ** 2, axis=(0, 1))))),
        rms_art={n: float(x) for n, x in zip(names, np.sqrt(np.nanmean(nan(err, vivo) ** 2, axis=(0, 1))))},
        z_min=float(np.nanmin(nan(o["z"], vivo))), z=float(np.nanmean(nan(o["z"], vivo))),
        toques={l: float(((np.diff((o["pie"][..., k] < 0.037).astype(int), axis=0) == 1) & vivo[1:]).sum() / (vivo.sum() * dt))
                for k, l in enumerate(LEGS)},
        par_rms={a: float(x) for a, x in zip(acts, t_rms)}, par_rms_max=float(t_rms.max()),
        pico_pct={a: float(x) for a, x in zip(acts, 100 * np.nanmean(nan(o["pico"], ok) / sub, axis=(0, 1)))},
        rpm_max=float(np.nanmax(nan(o["w"], ok)) * RPM), rpm_p99=float(np.nanpercentile(nan(o["w"], ok), 99) * RPM))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="2026-11-23/15-53-56")
    ap.add_argument("--grupos", nargs="+", default=None)
    ap.add_argument("--rehacer", action="store_true")
    ap.add_argument("--sufijo", default="", help="se añade al nombre de la condición (p. ej. ' (10 s)' con --n_steps 1000)")
    ap.add_argument("--solo", nargs="+", default=None, help="nombres exactos de condiciones")
    ap.add_argument("--n_envs", type=int, default=64)
    ap.add_argument("--n_steps", type=int, default=500)
    a = ap.parse_args()
    out = HERE / "datos" / f"{a.agent.replace('/', '_')}.json"
    out.parent.mkdir(exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    for grupo, nombre, p in condiciones():
        if a.solo and nombre not in a.solo:
            continue
        nombre += a.sufijo
        if (a.grupos and grupo not in a.grupos) or (nombre in res and not a.rehacer):
            continue
        if not a.solo:                                         # un proceso por condición: MJWarp no libera la GPU
            subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:], "--solo", nombre.removesuffix(a.sufijo) if a.sufijo else nombre])
            continue
        t0 = time.time()
        r = evaluar(ART / a.agent / "PPOJax_final.pkl", p, a.n_envs, a.n_steps)
        if r is None:
            print(f"{nombre:32s} no aplica a este agente")
            continue
        res[nombre] = dict(grupo=grupo, **r)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"{nombre:32s} caídos {r['caidos']:2d}/{r['n_envs']}  v {r['v']:.3f}  RMS {r['rms']:5.2f}°  par RMS máx "
              f"{r['par_rms_max']:5.1f}  pico {max(r['pico_pct'].values()):4.1f} %  rpm {r['rpm_max']:4.0f}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
