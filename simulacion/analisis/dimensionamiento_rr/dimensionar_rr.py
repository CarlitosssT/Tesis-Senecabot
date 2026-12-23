"""
Dimensionamiento de los motores de la pata RR "al estilo RRR" (geometry_opt): dinámica inversa sobre la marcha
grabada, cinemática fija, y lazo masa de motores <-> selección hasta converger (sin re-simular la política).

    python analisis/dimensionamiento_rr/dimensionar_rr.py [--agents 2026-11-11/20-50-08 2026-11-04/17-37-28]
                                                          [--no-cache]

Desde simulacion/ (con SENECA_HOME). La grabación usa GPU (MJWarp); el resto es CPU.

1. Marcha (como geometry_opt/simulation.py): rollout determinista de la política en el modelo RR con el que se
   entrenó (16 entornos x 900 pasos, sin los 50 primeros; se descartan los entornos que terminan) y repetición en
   CPU de cada estado con el par grabado: qacc, contactos con el suelo (fuerza, torque condim 6, fricción) y
   fuerzas de límites articulares y fricción seca. Caché en results/gait_<tag>.npz.

2. Dinámica inversa en el modelo RR (lazos cerrados). Por muestra:
     qinv = M a + c - qfrc_passive            (mj_inverse sin restricciones; amortiguamiento incluido)
     fuerzas de suelo f: re-resueltas para equilibrar la base flotante (NNLS en la pirámide de fricción, cerca de
       las grabadas), igual que geometry_opt/inverse_dynamics.py;
     r = qinv - (límites + fricción seca + torques de contacto) - J_c^T f
     filas no-base: r = B tau + J_eq^T lambda   (B = manivelas actuadas, J_eq = las 8 restricciones `connect`)
   resuelto por mínimos cuadrados. tau = par del actuador (lo que hace actuator_force); el par en la SALIDA del
   motor descuenta el amortiguamiento y la fricción seca de la manivela del XML (1.5 N·m·s/rad, 0.2 N·m; ver
   analisis/energia_rr/hallazgos.ipynb, hallazgo 5): tau_salida = tau + qfrc_passive + fricción seca (manivela).
   r en la rodilla y el tobillo es el par que el mecanismo entrega a esas articulaciones (= el de un motor
   directo en la rodilla/tobillo; las barras no están en ese subárbol).

3. Dos variantes de la demanda de las manivelas:
     "simulada": las manivelas como se mueven en la marcha grabada (tau_salida, omega de la manivela);
     "diseño":   el par y la velocidad de rodilla y tobillo de la marcha, llevados a las manivelas por el Jacobiano
                 del mecanismo tal como se diseñó (geometry_opt/linkage.py, rama de codo de diseño;
                 results/linkage_v140.csv, que es la geometría del XML RR): tau_act = G^-T A^-T tau_q,
                 omega_act = G A omega_q. Es la demanda si la manivela no cruzara el punto muerto del RR 1.
   Para comparar se lee también el resultado de septiembre: la marcha RRR v140 llevada por el mismo mecanismo
   (geometry_opt/results/linkage_actuators_v140_PLA.csv).

4. Selección (geometry_opt/motor_selection.py, mismos criterios que el RRR): pico >= 1.2 |tau|max,
   nominal >= 1.2 tau_RMS, velocidad del catálogo >= |omega|max; motor más liviano; izquierda = derecha.
   Lazo: motores como masas puntuales en el torso, en el eje de su manivela -> dinámica inversa -> selección,
   hasta que los motores no cambien y la masa cambie <= 1 % (máx. 10 iteraciones). Como en geometry_opt, desde la
   iteración 1 la tibia y el metatarso son tubos de PLA (radios del diseño RRR v140, no se re-dimensionan) en vez
   de las cápsulas macizas de la tesis; la iteración 0 es el modelo entrenado y sirve de validación.
   Cerca del punto muerto de un RR el sistema [B, J_eq^T] es casi singular: se regulariza (RIDGE).

Salidas en analisis/dimensionamiento_rr/results/: gait_<tag>.npz, lazo_<tag>_<variante>.csv,
seleccion_<tag>_<variante>.csv, demanda_<tag>.npz y resumen.md.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / "seneca_loco"))
sys.path.insert(0, str(SIM / "analisis" / "energia_rr"))

from geometry_opt import catalog as CAT                      # noqa: E402
from geometry_opt import config as GC                         # noqa: E402
from geometry_opt import linkage as LK                        # noqa: E402
from geometry_opt import motor_selection as MS                # noqa: E402

OUT = HERE / "results"
XML = SIM / "seneca_loco/simulation/assets/xml/senecabot_loco_rr.xml"
ART = SIM / "seneca_loco/artifacts/trained_agents_rr"
LEGS = ("fr", "fl", "br", "bl")
ACTS = [f"{l}_rr{k}" for l in LEGS for k in (1, 2)]
JOINTS = [f"{l}_{j}" for l in LEGS for j in ("knee", "ankle")]   # mismo orden: rr1 <-> rodilla, rr2 <-> tobillo
MIRROR = {"fr": "fl", "fl": "fr", "br": "bl", "bl": "br"}
N_ENVS, N_STEPS, WARMUP = 16, 900, 50
MAX_CONTACTS = 12
RPM = 60 / (2 * np.pi)
_CT = mujoco.mjtConstraint
RIDGE = 1e-6      # regularización de [tau, lambda] (cerca del punto muerto de un RR); validado: corr >= 0.988


# ------------------------------------------------------------------------------------------------
# 1. Marcha grabada
# ------------------------------------------------------------------------------------------------
def record_gait(agent, tag, use_cache=True):
    cache = OUT / f"gait_{tag}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    from loco_mujoco.algorithms import PPOJax
    import rollout as R

    conf, state = PPOJax.load_agent(str(ART / agent / "PPOJax_final.pkl"))
    env = R.make_env(conf.config, N_ENVS, R.build_spec(None))
    m = env.model
    act_ids = np.array([m.actuator(a).id for a in ACTS])
    wenv = PPOJax._wrap_env(env, conf.config.experiment)
    ts = state.train_state

    @jax.jit
    def step(carry, _):
        ts, obs, st = carry
        (pi, _), upd = conf.network.apply({"params": ts.params, "run_stats": ts.run_stats}, obs, mutable=["run_stats"])
        ts = ts.replace(run_stats=upd["run_stats"])
        obs, rew, absorbing, done, info, st = wenv.step(st, pi.mean())
        s = R._inner(st)
        return (ts, obs, st), dict(qpos=s.data.qpos, qvel=s.data.qvel, tau=s.data.actuator_force[:, act_ids],
                                   done=done | absorbing)

    rng = jax.random.key(0)
    rng, *keys = jax.random.split(rng, N_ENVS + 1)
    obs, st = wenv.reset(jnp.stack(keys))
    carry, outs = (ts, obs, st), []
    for _ in range(N_STEPS):
        carry, o = step(carry, None)
        outs.append(jax.device_get(o))
    d = {k: np.stack([x[k] for x in outs]) for k in outs[0]}
    envs = np.where(~d["done"][WARMUP:].any(0))[0]
    sl = slice(WARMUP, N_STEPS)
    qpos = d["qpos"][sl][:, envs].reshape(-1, m.nq).astype(float)
    qvel = d["qvel"][sl][:, envs].reshape(-1, m.nv).astype(float)
    tau_sim = d["tau"][sl][:, envs].reshape(-1, len(ACTS)).astype(float)
    dt = float(env.dt)
    n_per = N_STEPS - WARMUP
    vx = (d["qpos"][N_STEPS - 1, envs, 0] - d["qpos"][WARMUP, envs, 0]) / ((n_per - 1) * dt)

    # ---- repetición en CPU (modelo del XML, mismo que el del entrenamiento) ----
    mc = mujoco.MjModel.from_xml_path(str(XML))
    dd = mujoco.MjData(mc)
    floor = mc.geom("floor").id
    act_c = np.array([mc.actuator(a).id for a in ACTS])
    S = len(qpos)
    out = dict(qacc=np.zeros((S, mc.nv)), q_limit=np.zeros((S, mc.nv)), q_dryfric=np.zeros((S, mc.nv)),
               c_body=-np.ones((S, MAX_CONTACTS), np.int32), c_pos=np.zeros((S, MAX_CONTACTS, 3)),
               c_force=np.zeros((S, MAX_CONTACTS, 3)), c_torque=np.zeros((S, MAX_CONTACTS, 3)),
               c_mu=np.zeros((S, MAX_CONTACTS)))
    res, f6, skipped = np.zeros(mc.nv), np.zeros(6), 0
    for s in range(S):
        dd.qpos[:], dd.qvel[:] = qpos[s], qvel[s]
        dd.ctrl[:] = 0
        dd.ctrl[act_c] = tau_sim[s]
        mujoco.mj_forward(mc, dd)
        out["qacc"][s] = dd.qacc
        ne = dd.nefc
        for typ, key in ((_CT.mjCNSTR_LIMIT_JOINT, "q_limit"), (_CT.mjCNSTR_FRICTION_DOF, "q_dryfric")):
            vec = np.where(dd.efc_type[:ne] == typ, dd.efc_force[:ne], 0.0)
            mujoco.mj_mulJacTVec(mc, dd, res, vec)
            out[key][s] = res
        k = 0
        for i in range(dd.ncon):
            con = dd.contact[i]
            if con.efc_address < 0 or floor not in (con.geom1, con.geom2):
                continue
            if k >= MAX_CONTACTS:
                skipped += 1
                continue
            mujoco.mj_contactForce(mc, dd, i, f6)
            Rw = con.frame.reshape(3, 3).T
            fw, tw = Rw @ f6[:3], Rw @ f6[3:]
            other = con.geom2 if con.geom1 == floor else con.geom1
            if con.geom1 != floor:
                fw, tw = -fw, -tw
            out["c_body"][s, k] = mc.geom_bodyid[other]
            out["c_pos"][s, k], out["c_force"][s, k], out["c_torque"][s, k] = con.pos, fw, tw
            out["c_mu"][s, k] = con.friction[0]
            k += 1
    if skipped:
        print(f"[marcha] {skipped} contactos de más descartados")
    g = dict(qpos=qpos, qvel=qvel, tau_sim=tau_sim, dt=dt, n_envs=len(envs), n_per_env=n_per, speed=float(vx.mean()),
             agent=agent, mass_trained=float(mc.body_subtreemass[0]), **out)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **g)
    return g


# ------------------------------------------------------------------------------------------------
# 2. Modelo con motores y dinámica inversa
# ------------------------------------------------------------------------------------------------
def tube_radii():
    """Radio exterior de los tubos de PLA de tibia y metatarso del diseño RRR v140 (geometry_opt, criterio combinado).
    Copia congelada del 2026-09-27: es la de los modelos RR entrenados (make_rr_xml --pla-legs)."""
    df = pd.read_csv(GC.RESULTS_DIR / "structure_v140_PLA_modelo_rr.csv", index_col=0)
    return {k: float(df.loc[k, "R_combined"]) for k in df.index if k.endswith(("_lower", "_foot"))}


def build_model(motor_mass=None, tubes=False):
    """Modelo RR con cada motor como masa puntual (cilindro) en el torso, en el eje de su manivela. Con tubes=True
    la tibia y el metatarso pasan de cápsulas macizas a densidad de agua (modelo de la tesis, 2.3 kg) a tubos de
    PLA (pared 4 mm, radios del diseño RRR v140) con la esfera del pie maciza, como en geometry_opt desde la
    iteración 1 (model_builder.build_spec). La geometría de contacto no cambia."""
    spec = mujoco.MjSpec.from_file(str(XML))
    if tubes:
        rho, t = GC.MATERIALS["PLA"]["density_kg_m3"], GC.MIN_WALL_THICKNESS_MM / 1000.0
        for link, ro in tube_radii().items():
            body = spec.body(link)
            cap = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_CAPSULE][0]
            ft = np.asarray(cap.fromto, dtype=float)
            L = float(np.linalg.norm(ft[3:] - ft[:3]))
            cap.mass = 0.0
            body.add_geom(name=f"{link}_tube", type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=ft, size=[ro, 0, 0],
                          mass=rho * np.pi * (ro ** 2 - max(ro - t, 0) ** 2) * L, contype=0, conaffinity=0)
            if link.endswith("_foot"):
                sph = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_SPHERE and g.name == link][0]
                sph.mass = rho * 4.0 / 3.0 * np.pi * float(sph.size[0]) ** 3 * GC.FOOT_SPHERE_INFILL
    if motor_mass:
        base = spec.body("base")
        for leg in LEGS:
            for k, body in ((1, f"{leg}_rr1_l1"), (2, f"{leg}_rr2_l3")):
                a = f"{leg}_rr{k}"
                base.add_geom(name=f"{a}_motor", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.025, 0.02, 0],
                              pos=spec.body(body).pos, quat=[0.7071068, 0.7071068, 0, 0], mass=motor_mass[a],
                              contype=0, conaffinity=0)
    return spec.compile()


_EDGE_T = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=float)


def inverse(m, g, stride=1, ridge=RIDGE):
    """Dinámica inversa de la marcha g en el modelo m (lazos cerrados). Devuelve un dict de series (S, 8)."""
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    d = mujoco.MjData(m)
    jdof = lambda n: m.jnt_dofadr[m.joint(n).id]
    cd = np.array([jdof(f"{a}_joint") for a in ACTS])
    kd = np.array([jdof(f"{j}_joint") for j in JOINTS])
    eq = [(m.eq_obj1id[i], m.eq_obj2id[i], m.eq_data[i, :3].copy()) for i in range(m.neq)]
    idx = np.arange(0, len(g["qpos"]), stride)
    S, nv = len(idx), m.nv
    tau, tau_q, resid_base, resid_loop = (np.zeros((S, 8)), np.zeros((S, 8)), np.zeros((S, 6)), np.zeros(S))
    passive_c, passive_k = np.zeros((S, 8)), np.zeros((S, 8))
    jacp, jacr, j2 = np.zeros((3, nv)), np.zeros((3, nv)), np.zeros((3, nv))
    B = np.zeros((nv - 6, 8))
    B[cd - 6, np.arange(8)] = 1.0
    for n, s in enumerate(idx):
        d.qpos[:], d.qvel[:], d.qacc[:] = g["qpos"][s], g["qvel"][s], g["qacc"][s]
        mujoco.mj_inverse(m, d)
        qinv = d.qfrc_inverse.copy()
        known = g["q_dryfric"][s] + g["q_limit"][s]
        ks = np.where(g["c_body"][s] >= 0)[0]
        Js = []
        for k in ks:
            b = int(g["c_body"][s, k])
            mujoco.mj_jac(m, d, None, jacr, d.xpos[b], b)
            known = known + jacr.T @ g["c_torque"][s, k]
            mujoco.mj_jac(m, d, jacp, None, g["c_pos"][s, k], b)
            Js.append(jacp.copy())
        if len(ks):
            A = np.hstack([J[:, :6].T for J in Js])
            E = np.zeros((3 * len(ks), 4 * len(ks)))
            for i, k in enumerate(ks):
                mu = g["c_mu"][s, k]
                E[3 * i:3 * i + 3, 4 * i:4 * i + 4] = np.column_stack([[mu * tx, mu * ty, 1.0] for tx, ty in _EDGE_T])
            lam = np.sqrt(GC.CONTACT_REG_LAMBDA)
            Mls = np.vstack([GC.ROOT_EQ_WEIGHT * A @ E, lam * E])
            yls = np.concatenate([GC.ROOT_EQ_WEIGHT * (qinv[:6] - known[:6]), lam * g["c_force"][s, ks].ravel()])
            beta, _ = nnls(Mls, yls, maxiter=2000)
            f = (E @ beta).reshape(-1, 3)
            gen = sum(J.T @ fk for J, fk in zip(Js, f))
        else:
            gen = np.zeros(nv)
        r = qinv - known - gen
        resid_base[n] = r[:6]
        # restricciones connect: J_eq = jac(b1, p) - jac(b2, p), p = ancla en el cuerpo 1
        Jeq = []
        for b1, b2, anc in eq:
            p = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ anc
            mujoco.mj_jac(m, d, jacp, None, p, b1)
            mujoco.mj_jac(m, d, j2, None, p, b2)
            Jeq.append(jacp - j2)
        Jeq = np.vstack(Jeq)
        Aeq = np.hstack([B, Jeq[:, 6:].T])
        if ridge:   # cerca del punto muerto de un RR (codo estirado) el sistema es casi singular
            x = np.linalg.solve(Aeq.T @ Aeq + ridge * np.eye(Aeq.shape[1]), Aeq.T @ r[6:])
        else:
            x, *_ = np.linalg.lstsq(Aeq, r[6:], rcond=None)
        tau[n] = x[:8]
        resid_loop[n] = np.linalg.norm(Aeq @ x - r[6:])
        tau_q[n] = r[kd]
        passive_c[n] = d.qfrc_passive[cd]
        passive_k[n] = d.qfrc_passive[kd]
    q_dry_c = g["q_dryfric"][idx][:, cd]
    # tau_q_out: par de rodilla/tobillo sin el amortiguamiento y la fricción seca del XML en esas articulaciones
    tau_q_out = tau_q + passive_k + g["q_dryfric"][idx][:, kd]
    return dict(tau=tau, tau_out=tau + passive_c + q_dry_c, omega=g["qvel"][idx][:, cd], tau_q=tau_q, tau_q_out=tau_q_out,
                omega_q=g["qvel"][idx][:, kd], resid_base=resid_base, resid_loop=resid_loop, idx=idx)


# ------------------------------------------------------------------------------------------------
# 3. Mecanismo de diseño
# ------------------------------------------------------------------------------------------------
def design_linkage(csv=None):
    """res de linkage.py por pata a partir de un CSV de diseño (por defecto geometry_opt/results/linkage_v140.csv, la
    geometría del XML RR actual). Las patas izquierdas copian las derechas."""
    df = pd.read_csv(csv or GC.RESULTS_DIR / "linkage_v140.csv")
    out = {}
    for _, r in df.iterrows():
        ref = np.radians([0.5 * (r["theta1_min_deg"] + r["theta1_max_deg"]), 0.5 * (r["theta2_min_deg"] + r["theta2_max_deg"])])
        prob = dict(R1=r["r1"], R2=r["r2"], ref=ref, p=dict(GC.linkage_params(), l3_angle=None, x_forward=True))
        x = np.array([r["l1"], r["l2"], r["l3"], r["dx"], r["dy"], np.radians(r["a3_deg"])])
        out[r["leg"].lower()] = dict(prob=prob, best=dict(x=x, f1=r["f1"], f2=r["f2"], branch=int(r["rr1_branch"])))
    out["fl"], out["bl"] = out["fr"], out["br"]
    return out


def plane_angles(g, m0):
    return {leg: LK.plane_angles(m0, g["qpos"], leg, True) for leg in LEGS}


def design_demand(ID, theta, lk):
    """Demanda de las manivelas por el mecanismo de diseño (par y velocidad de rodilla/tobillo de la marcha).
    ok (S,): muestras en que el mecanismo alcanza la pose de las 4 patas sin que se crucen las barras (fuera de
    eso la cinemática inversa no tiene sentido y la muestra no cuenta para los requisitos)."""
    tau, om, det = np.zeros_like(ID["tau_q"]), np.zeros_like(ID["omega_q"]), np.zeros((len(ID["tau_q"]), 4))
    ok = np.ones(len(ID["tau_q"]), bool)
    for i, leg in enumerate(LEGS):
        c = [2 * i, 2 * i + 1]
        th = theta[leg][ID["idx"]]
        t, w, dg = LK.actuator_loads(lk[leg], th, ID["tau_q"][:, c], ID["omega_q"][:, c], True)
        tau[:, c], om[:, c], det[:, i] = t, w, dg
        b = lk[leg]["best"]
        reach, free, _, _ = LK.evaluate(lk[leg]["prob"], b["x"], b["f1"], b["f2"], (th[:, 0], th[:, 1]), b["branch"],
                                        detail=True)
        ok &= reach & free
    return tau, om, det, ok


# ------------------------------------------------------------------------------------------------
# 4. Selección y lazo de masas
# ------------------------------------------------------------------------------------------------
def requirements(tau, om):
    tmax, trms, wmax = np.abs(tau).max(0), np.sqrt((tau ** 2).mean(0)), np.abs(om).max(0) * RPM
    if True:                                             # izquierda = derecha (como energia_rr)
        mir = np.array([ACTS.index(MIRROR[a[:2]] + a[2:]) for a in ACTS])
        tmax, trms, wmax = (np.maximum(x, x[mir]) for x in (tmax, trms, wmax))
    return tmax, trms, wmax


def loop(g, variant, catalog, lk, theta, stride, log=print, max_iter=10, tol=0.01):
    mass = None
    hist, prev = [], None
    for it in range(max_iter):
        m = build_model(mass, tubes=it >= 1)
        ID = inverse(m, g, stride)
        if variant == "simulada":
            tau, om = ID["tau_out"], ID["omega"]
        else:
            tau, om, _, ok = design_demand(ID, theta, lk)
            tau, om = tau[ok], om[ok]
        tmax, trms, wmax = requirements(tau, om)
        sel = MS.select_requirements(catalog, ACTS, tmax, trms, wmax)
        new_mass = {x["joint"]: x["mass"] for x in sel}
        names = tuple(x["model"] for x in sel)
        M0 = float(m.body_subtreemass[0])
        M1 = float(build_model(new_mass, tubes=True).body_subtreemass[0])
        dm = abs(M1 - M0) / M0
        w = M0 * 9.81
        hist.append(dict(iter=it, estructura="tesis" if it == 0 else "tubos PLA", masa_kg=M0, masa_siguiente_kg=M1, dm=dm, motores=" | ".join(n.split(" ")[0] for n in names),
                         residuo_base_max_pct=100 * np.linalg.norm(ID["resid_base"][:, :3], axis=1).max() / w,
                         residuo_base_medio_pct=100 * np.linalg.norm(ID["resid_base"][:, :3], axis=1).mean() / w,
                         infactibles=",".join(x["joint"] for x in sel if not x["feasible"])))
        log(f"    [{variant}] iter {it}: masa {M0:.2f} kg -> {M1:.2f} kg | |tau|max {np.round(tmax[::2], 1).tolist()} "
            f"{np.round(tmax[1::2], 1).tolist()} | rpm {np.round(wmax, 0).tolist()} | {hist[-1]['motores']}")
        if it >= 1 and names == prev and dm <= tol:
            break
        prev, mass = names, new_mass
    return dict(hist=pd.DataFrame(hist), sel=pd.DataFrame(sel), tau=tau, om=om, ID=ID, converged=(names == prev and dm <= tol))


def validate(g, stride):
    ID = inverse(build_model(None), g, stride)
    ts = g["tau_sim"][ID["idx"]]
    err = ID["tau"] - ts
    return pd.DataFrame({"RMS error [N·m]": np.sqrt((err ** 2).mean(0)), "RMS tau_sim [N·m]": np.sqrt((ts ** 2).mean(0)),
                         "corr": [np.corrcoef(ID["tau"][:, i], ts[:, i])[0, 1] for i in range(8)],
                         "residuo lazo medio [N·m]": [ID["resid_loop"].mean()] * 8}, index=ACTS), ID


def demand_table(tau, om, g, idx):
    pm = tau * om
    v, M = g["speed"], g["mass_trained"]
    return pd.DataFrame({"|tau|max": np.abs(tau).max(0), "|tau|p99.9": np.percentile(np.abs(tau), 99.9, 0),
                         "tau_RMS": np.sqrt((tau ** 2).mean(0)), "|w|max rpm": np.abs(om).max(0) * RPM,
                         "|w|p99.9 rpm": np.percentile(np.abs(om), 99.9, 0) * RPM,
                         "|w|p50 rpm": np.percentile(np.abs(om), 50, 0) * RPM,
                         "P mec + [W]": np.maximum(pm, 0).mean(0)}, index=ACTS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=["2026-11-11/20-50-08", "2026-11-04/17-37-28"])
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--stride", type=int, default=2, help="usar 1 de cada N muestras en la dinámica inversa")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = CAT.load()
    lk = design_linkage()
    m0 = mujoco.MjModel.from_xml_path(str(XML))
    resumen = {}
    for agent in a.agents:
        tag = agent[-8:]
        print(f"== {agent}")
        g = record_gait(agent, tag, not a.no_cache)
        print(f"  marcha: {g['n_envs']} entornos x {g['n_per_env']} pasos, v {g['speed']:.3f} m/s, masa {g['mass_trained']:.2f} kg")
        val, ID0 = validate(g, a.stride)
        print("  validación (iteración 0: dinámica inversa vs par simulado)\n" + val.round(3).to_string())
        theta = plane_angles(g, m0)
        # rama: ¿la manivela de la marcha está en la rama de diseño? (ángulo de diseño vs ángulo real)
        rama = {}
        for leg in LEGS:
            ang_d = LK.actuator_angles(lk[leg], theta[leg])
            q = np.stack([g["qpos"][:, m0.jnt_qposadr[m0.joint(f"{leg}_rr{k}_joint").id]] for k in (1, 2)], 1)
            # qpos de la manivela = ángulo absoluto de la barra motriz de linkage.py (verificado en la referencia)
            rama[leg] = np.mean(np.abs(np.angle(np.exp(1j * (ang_d - q)))) < np.radians(3), 0)
        tau_d0, om_d0, det0, ok0 = design_demand(ID0, theta, lk)
        print(f"  muestras alcanzables por el mecanismo de diseño: {ok0.mean():.1%}")
        tau_d0, om_d0, det0 = tau_d0[ok0], om_d0[ok0], det0[ok0]
        dem = {"simulada (iter 0)": demand_table(ID0["tau_out"], ID0["omega"], g, ID0["idx"]),
               "diseño (iter 0)": demand_table(tau_d0, om_d0, g, ID0["idx"])}
        np.savez_compressed(OUT / f"demanda_{tag}.npz", tau_sim=ID0["tau_out"], om_sim=ID0["omega"], tau_act=ID0["tau"],
                            tau_dis=tau_d0, om_dis=om_d0, det_G=det0, tau_q=ID0["tau_q"], omega_q=ID0["omega_q"],
                            acts=np.array(ACTS), joints=np.array(JOINTS), dt=g["dt"] * a.stride,
                            n_envs=g["n_envs"], speed=g["speed"], mass=g["mass_trained"])
        res = {}
        for variant in ("simulada", "diseño"):
            r = loop(g, variant, catalog, lk, theta, a.stride)
            r["hist"].to_csv(OUT / f"lazo_{tag}_{variant}.csv", index=False)
            r["sel"].to_csv(OUT / f"seleccion_{tag}_{variant}.csv", index=False)
            res[variant] = r
        resumen[tag] = dict(g=g, val=val, rama=rama, dem=dem, res=res, det=det0)
    escribir_resumen(resumen)


def md(df, index=True):
    """Tabla markdown sin depender de tabulate."""
    df = df.reset_index() if index else df
    fmt = lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
    rows = [" | ".join(map(str, df.columns))] + [" | ".join("---" for _ in df.columns)]
    rows += [" | ".join(fmt(v) for v in r) for r in df.itertuples(index=False)]
    return "\n".join(f"| {r} |" for r in rows)


def escribir_resumen(resumen):
    L = ["# Dimensionamiento de la pata RR al estilo RRR", "",
         "Generado por `dimensionar_rr.py`. Dinámica inversa sobre la marcha grabada (cinemática fija) y lazo masa de "
         "motores <-> selección (criterios de geometry_opt: pico >= 1.2 |tau|max, nominal >= 1.2 tau_RMS, velocidad "
         ">= |omega|max; izquierda = derecha). Par en la salida del motor (sin el amortiguamiento de manivela del XML).",
         ""]
    old = pd.read_csv(GC.RESULTS_DIR / "linkage_actuators_v140_PLA.csv")
    L += ["## Referencia: marcha RRR v140 llevada por el mismo mecanismo (septiembre)", "",
          old[["actuator", "tau_max", "tau_rms", "omega_max_rpm", "joint", "joint_tau_max", "joint_omega_max_rpm",
               "model"]].round(1).pipe(md, False), ""]
    for tag, R in resumen.items():
        g = R["g"]
        L += [f"## Agente {g['agent']}", "",
              f"Marcha: {g['n_envs']} entornos x {g['n_per_env']} pasos, {g['speed']:.3f} m/s, modelo de {g['mass_trained']:.2f} kg.", "",
              "**Validación** (iteración 0, sin motores: dinámica inversa vs par del actuador simulado)", "",
              R["val"].round(3).pipe(md), "",
              "**Fracción del tiempo con la manivela en la rama de diseño** (RR 1, RR 2): " +
              ", ".join(f"{l} {v[0]:.0%} / {v[1]:.0%}" for l, v in R["rama"].items()), "",
              f"**|det G| mínimo del mecanismo de diseño en la marcha:** {np.abs(R['det']).min():.3f}", ""]
        for k, d in R["dem"].items():
            L += [f"**Demanda, {k}**", "", d.round(1).pipe(md), ""]
        for variant, r in R["res"].items():
            L += [f"### Variante {variant} ({'convergió' if r['converged'] else 'NO convergió'})", "",
                  r["hist"].round(3).pipe(md, False), "",
                  r["sel"][["joint", "model", "mass", "peak", "nominal", "speed", "req_peak", "req_nominal", "req_speed",
                            "feasible", "binding"]].round(1).pipe(md, False), ""]
    (OUT / "resumen.md").write_text("\n".join(L))
    print("escrito", OUT / "resumen.md")


if __name__ == "__main__":
    main()
