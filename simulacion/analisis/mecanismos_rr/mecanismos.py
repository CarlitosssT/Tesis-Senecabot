"""
Arquitecturas de transmisión de la pata RR (tibia r1 + metatarso r2, el "RR principal") y su evaluación sin política:
la marcha grabada (movimiento de rodilla y tobillo y contactos con el suelo) es la misma para todas; cada
arquitectura solo cambia cómo llegan los dos actuadores de la pata a esas dos articulaciones.

    A  Dos RR secundarios (el mecanismo actual): RR 1 (motor en B, manivela l1 + biela l2 a la tibia en f1) y RR 2
       (motor en O = pivote de la rodilla, manivela l3 + biela l4 al metatarso en f2). Los motores mueven los RR
       secundarios, no las articulaciones. Variantes: "A actual" (geometry_opt/results/linkage_v140.csv, la del XML) y
       "A par" (rediseño con prioridad al par, analisis/dimensionamiento_rr/results/mecanismo/linkage_combo_5_10.csv).
    B  Un RR secundario al metatarso: motor 1 directo en la rodilla (en O, mueve la tibia); motor 2 en B != O (O ya
       lo ocupa el motor 1), manivela l3 + biela l4 al metatarso en f2. Se optimiza aquí (design_b).
    C  Solo el RR principal: motor 1 en la rodilla (en O, en el torso) y motor 2 en el tobillo (sobre la tibia, masa
       que la rodilla tiene que mover).

Convenciones de linkage.py: plano del mecanismo con x hacia adelante e y hacia arriba (= x, z del torso); B en el
origen y O = (dx, -dy); ángulos absolutos de tibia y metatarso theta (N, 2). Cargas por trabajo virtual:
tau_theta = A^-T tau_q, tau_act = G^-T tau_theta, omega_act = G A omega_q, con G = d(ángulos de actuador)/d(theta).

Cargas de la pata: dinámica inversa (analisis/dimensionamiento_rr/dimensionar_rr.inverse) en el modelo RR con tubos de
PLA, las barras sin masa propia (su masa, como tubos de PLA, va al torso en B) y los motores como masas puntuales
(A, B: en el torso; C: el del tobillo en la tibia). tau_q = par que la transmisión entrega a rodilla y tobillo, sin
el amortiguamiento ni la fricción seca del XML en esas articulaciones (regularizadores de la tesis; la fricción
del motor está en su curva). Lazo masa <-> selección como geometry_opt.
"""
import functools
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
for p in (SIM, SIM / "seneca_loco", SIM / "analisis" / "energia_rr", SIM / "analisis" / "dimensionamiento_rr"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import dimensionar_rr as D                                   # noqa: E402
import motores as M                                          # noqa: E402
from geometry_opt import config as GC                         # noqa: E402
from geometry_opt import linkage as LK                        # noqa: E402
from geometry_opt.make_rr_xml import _bar_mass                # noqa: E402

DATOS = HERE / "datos"
LEGS = D.LEGS
GROUPS = {"fr": ("fr", "fl"), "br": ("br", "bl")}
A_MAT = LK.joint_to_plane_matrix(True)
STRIDE = 2
FS = GC.FS_TORQUE
MAX_OVER = 0.01                       # fracción admitida de la marcha fuera de la envolvente par-velocidad del motor
u = LK.u


# ------------------------------------------------------------------------------------------------
# Arquitectura B: un RR al metatarso con base en B, motor directo en la rodilla (O)
# ------------------------------------------------------------------------------------------------
def b_geom(prob, x, f2):
    """l4 y rama del codo para x = (l3, dx, dy, a3): l3 sale de B (origen) con ángulo a3 en la pose de referencia."""
    l3, dx, dy, a3 = x
    ref = prob["ref"]
    O = np.array([dx, -dy])
    Q = O + prob["R1"] * u(ref[0]) + f2 * prob["R2"] * u(ref[1])
    K0 = l3 * u(a3)
    l4 = float(np.linalg.norm(K0 - Q))
    br = min((+1, -1), key=lambda b: np.linalg.norm(LK._ik(np.zeros((1, 2)), Q[None], l3, l4, b)[0] - K0))
    return l4, br


def b_eval(prob, x, f2, grid, br=None, detail=False):
    l3, dx, dy, a3 = x
    l4, b0 = b_geom(prob, x, f2)
    br = b0 if br is None else br
    th1, th2 = grid
    n = len(th1)
    O = np.broadcast_to(np.array([dx, -dy]), (n, 2))
    J = O + prob["R1"] * u(th1)
    P = J + prob["R2"] * u(th2)
    Q = J + f2 * prob["R2"] * u(th2)
    Dq = np.linalg.norm(Q, axis=1)
    k = 1 + prob["p"]["reach_margin"]
    reach = (Dq >= abs(l3 - l4)) & (Dq <= (l3 + l4) / k)
    Bz = np.zeros((n, 2))
    K = LK._ik(Bz, Q, l3, l4, br)
    bars = [(O, J), (J, P), (Bz, K), (K, Q)]
    pairs = [(0, 2), (0, 3), (1, 2)]                 # r1-l3, r1-l4, r2-l3 (r2-l4 comparten Q, l3-l4 comparten K)
    d = np.stack([LK._seg_dist(bars[i][0], bars[i][1], bars[j][0], bars[j][1]) for i, j in pairs])
    free = (d > prob["p"]["clearance"]).all(0)
    if detail:
        return reach, free, l4, bars
    return reach & free, l4


def b_act_angles(prob, x, f2, br, theta):
    l3, dx, dy, a3 = x
    l4, _ = b_geom(prob, x, f2)
    O = np.array([dx, -dy])
    Q = O + prob["R1"] * u(theta[:, 0]) + f2 * prob["R2"] * u(theta[:, 1])
    K = LK._ik(np.zeros_like(Q), Q, l3, l4, br)
    return np.stack([theta[:, 0], np.arctan2(K[:, 1], K[:, 0])], 1)


def jacobian(fn, theta, eps=1e-6):
    G = np.zeros((len(theta), 2, 2))
    for j in range(2):
        dp, dm = theta.copy(), theta.copy()
        dp[:, j] += eps
        dm[:, j] -= eps
        G[:, :, j] = np.angle(np.exp(1j * (fn(dp) - fn(dm)))) / (2 * eps)
    return G


def torque_ratio_fn(fn, t):
    """Media sobre los dos actuadores de |tau_act|max / |tau_articulación|max con los pares de la marcha (t = tau_ref)."""
    G = jacobian(fn, t["theta"])
    try:
        tau_th = np.linalg.solve(A_MAT.T, t["tau"].T).T
        tau_a = np.linalg.solve(np.transpose(G, (0, 2, 1)), tau_th[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        return LK.RATIO_CAP
    r = np.abs(tau_a).max(0) / np.maximum(t["peak"], 1e-9)
    return float(min(np.mean(r), LK.RATIO_CAP)) if np.all(np.isfinite(r)) else LK.RATIO_CAP


def b_cost(x, prob, f2):
    p, w = prob["p"], prob["p"]["weights"]
    l4, br = b_geom(prob, x, f2)
    base = w["l4"] * l4 / 0.1 + w["length"] * x[0] / 0.3 + w["offset"] * (x[1] - p["dx_min"] + x[2] - p["dy_min"]) / 0.05
    ok_n, _ = b_eval(prob, x, f2, prob["g_nom"], br)
    if not ok_n.all():
        return base + w["range"] + 50 * (1 - ok_n.mean()) + w["torque"] * LK.RATIO_CAP
    ok_e, _ = b_eval(prob, x, f2, prob["g_ext"], br)
    c = base + w["range"] * (1 - ok_e.mean())
    return c + w["torque"] * torque_ratio_fn(lambda th: b_act_angles(prob, x, f2, br, th), prob["tau_ref"])


def _b_cell(args):
    prob, f2 = args
    r = differential_evolution(b_cost, prob["bounds_b"], args=(prob, f2), polish=False, **prob["p"]["de"])
    l4, br = b_geom(prob, r.x, f2)
    cn = b_eval(prob, r.x, f2, prob["g_nom"], br)[0].mean()
    ce = b_eval(prob, r.x, f2, prob["g_ext"], br)[0].mean()
    ratio = torque_ratio_fn(lambda th: b_act_angles(prob, r.x, f2, br, th), prob["tau_ref"])
    return dict(f2=f2, x=r.x.tolist(), l4=l4, branch=br, cov_nom=float(cn), cov_ext=float(ce), cost=float(r.fun),
                ratio=ratio)


def b_problem(group, w, m0):
    import redisenar_mecanismo as RM
    ang, tau = RM.datos_pata(m0, group)
    p = GC.linkage_params()
    p["weights"]["torque"] = float(w)
    R1, R2 = LK.leg_lengths(m0, group)
    lmax = p["l_max"]["front" if group[0] == "f" else "back"]
    prob = LK.make_problem(group.upper(), R1, R2, ang, lmax, p, tau)
    prob["bounds_b"] = [(0.01, lmax), (p["dx_min"], p["dx_min"] + p["d_extra"]),
                        (p["dy_min"], p["dy_min"] + p["d_extra"]), (-np.pi, np.pi)]
    return prob


def design_b(w, m0, workers=16, use_cache=True):
    """Diseño B (por grupo de patas) para el peso de par w; caché en datos/diseno_b_w<w>.json."""
    cache = DATOS / f"diseno_b_w{w:g}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for group in GROUPS:
        prob = b_problem(group, w, m0)
        cells = [(prob, f) for f in prob["p"]["f_values"] if f >= prob["p"]["f_min"]]
        with ProcessPoolExecutor(max_workers=min(workers, len(cells)), mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_b_cell, cells))
        ok = [r for r in res if r["cov_nom"] >= 1.0]
        best = dict(min(ok or res, key=lambda r: r["cost"]))
        best.update(R1=prob["R1"], R2=prob["R2"], ref=prob["ref"].tolist(), w=float(w), celdas=[dict(r) for r in res],
                    rng_nom_deg=np.degrees(prob["rng_nom"]).tolist())
        out[group] = best
        print(f"    [B w={w:g} {group}] f2={best['f2']:.1f} l3={best['x'][0]*1000:.1f} l4={best['l4']*1000:.1f} mm "
              f"dx={best['x'][1]*1000:.1f} dy={best['x'][2]*1000:.1f} mm a3={np.degrees(best['x'][3]):.0f} deg | "
              f"rango ext {100*best['cov_ext']:.0f} % | amplificación {best['ratio']:.2f}", flush=True)
    DATOS.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def _b_prob_min(d):
    """prob mínimo para evaluar un diseño B guardado."""
    p = GC.linkage_params()
    return dict(R1=d["R1"], R2=d["R2"], ref=np.array(d["ref"]), p=p)


# ------------------------------------------------------------------------------------------------
# Arquitecturas
# ------------------------------------------------------------------------------------------------
class Arch:
    """Arquitectura: ángulos de actuador (o transmisión directa), alcance, masa de barras y posición de los motores."""
    direct = False

    def __init__(self, name, label, act_labels):
        self.name, self.label, self.act_labels = name, label, act_labels

    def loads(self, leg, theta, tau_q, om_q):
        if self.direct:
            return tau_q.copy(), om_q.copy(), np.ones(len(theta), bool), np.ones(len(theta))
        G = jacobian(lambda th: self.act_angles(leg, th), theta)
        tau_th = np.linalg.solve(A_MAT.T, tau_q.T).T
        tau_a = np.linalg.solve(np.transpose(G, (0, 2, 1)), tau_th[:, :, None])[:, :, 0]
        om_a = np.einsum("sij,jk,sk->si", G, A_MAT, om_q)
        return tau_a, om_a, self.reach(leg, theta), np.linalg.det(G)


class ArchA(Arch):
    def __init__(self, name, label, csv):
        super().__init__(name, label, ("RR 1 (B)", "RR 2 (O)"))
        self.csv = Path(csv)
        self.lk = D.design_linkage(self.csv)
        self.row = pd.read_csv(self.csv).set_index("leg")

    def act_angles(self, leg, theta):
        return LK.actuator_angles(self.lk[leg], theta)

    def reach(self, leg, theta):
        b = self.lk[leg]["best"]
        r, f, _, _ = LK.evaluate(self.lk[leg]["prob"], b["x"], b["f1"], b["f2"], (theta[:, 0], theta[:, 1]), b["branch"],
                                 detail=True)
        return r & f

    def bar_mass(self, leg):
        r = self.row.loc[GROUPS_INV[leg].upper()]
        return sum(_bar_mass(r[k]) for k in ("l1", "l2", "l3", "l4"))

    def motor_sites(self, leg):
        return [("base", "B"), ("base", "O")]


class ArchB(Arch):
    def __init__(self, name, label, design):
        super().__init__(name, label, ("rodilla directo (O)", "RR al metatarso (B)"))
        self.design = design

    def _d(self, leg):
        d = self.design[GROUPS_INV[leg]]
        return _b_prob_min(d), np.array(d["x"]), d["f2"], d["branch"], d

    def act_angles(self, leg, theta):
        prob, x, f2, br, _ = self._d(leg)
        return b_act_angles(prob, x, f2, br, theta)

    def reach(self, leg, theta):
        prob, x, f2, br, _ = self._d(leg)
        r, f, _, _ = b_eval(prob, x, f2, (theta[:, 0], theta[:, 1]), br, detail=True)
        return r & f

    def bar_mass(self, leg):
        _, x, _, _, d = self._d(leg)
        return _bar_mass(x[0]) + _bar_mass(d["l4"])

    def motor_sites(self, leg):
        return [("base", "O"), ("base", "B")]


class ArchC(Arch):
    direct = True

    def __init__(self):
        super().__init__("C", "C: solo RR principal (motores en rodilla y tobillo)", ("rodilla (O)", "tobillo (J, sobre la tibia)"))

    def bar_mass(self, leg):
        return 0.0

    def motor_sites(self, leg):
        return [("base", "O"), ("lower", "J")]


GROUPS_INV = {l: g for g, ls in GROUPS.items() for l in ls}


# ------------------------------------------------------------------------------------------------
# Modelo para la dinámica inversa
# ------------------------------------------------------------------------------------------------
BARS = ("rr1_l1", "rr1_l2", "rr2_l3", "rr2_l4")


def build_model(arch, motor_mass=None):
    """Modelo RR: tibia y metatarso como tubos de PLA (como dimensionar_rr con tubes=True), barras del XML sin masa
    (1e-5 kg; quedan solo para cerrar los lazos), su masa como tubos de PLA en el torso (en B) y los motores como
    masas puntuales: en el torso en B u O, o en la tibia en el tobillo J (arquitectura C)."""
    spec = mujoco.MjSpec.from_file(str(D.XML))
    rho, t = GC.MATERIALS["PLA"]["density_kg_m3"], GC.MIN_WALL_THICKNESS_MM / 1000.0
    for link, ro in D.tube_radii().items():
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
    base = spec.body("base")
    for leg in LEGS:
        for b in BARS:
            for g in spec.body(f"{leg}_{b}").geoms:
                g.mass = 1e-5
        pos = dict(B=np.array(spec.body(f"{leg}_rr1_l1").pos), O=np.array(spec.body(f"{leg}_lower").pos),
                   J=np.array(spec.body(f"{leg}_foot").pos))
        bm = arch.bar_mass(leg)
        if bm > 0:
            base.add_geom(name=f"{leg}_barras", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], pos=pos["B"],
                          mass=bm, contype=0, conaffinity=0)
        if motor_mass:
            for k, (body, site) in enumerate(arch.motor_sites(leg)):
                parent = base if body == "base" else spec.body(f"{leg}_{body}")
                parent.add_geom(name=f"{leg}_a{k + 1}_motor", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.025, 0.02, 0],
                                pos=pos[site], quat=[0.7071068, 0.7071068, 0, 0], mass=motor_mass[f"{leg}_a{k + 1}"],
                                contype=0, conaffinity=0)
    return spec.compile()


def masa_desglose(m, arch, motor_mass):
    total = float(m.body_subtreemass[0])
    motors = float(sum(motor_mass.values())) if motor_mass else 0.0
    bars = float(sum(arch.bar_mass(l) for l in LEGS))
    return dict(total=total, torso=3.0, motores=motors, barras=bars, estructura=total - 3.0 - motors - bars)


# ------------------------------------------------------------------------------------------------
# Demanda, selección con curvas, lazo de masas y energía
# ------------------------------------------------------------------------------------------------
ACTS = [f"{l}_a{k}" for l in LEGS for k in (1, 2)]


def demand(arch, ID, theta):
    tau, om = np.zeros_like(ID["tau_q_out"]), np.zeros_like(ID["omega_q"])
    ok, det = np.ones(len(tau), bool), np.zeros((len(tau), 4))
    for i, leg in enumerate(LEGS):
        c = [2 * i, 2 * i + 1]
        t, w, r, dg = arch.loads(leg, theta[leg][ID["idx"]], ID["tau_q_out"][:, c], ID["omega_q"][:, c])
        tau[:, c], om[:, c], det[:, i] = t, w, dg
        ok &= r
    return tau, om, ok, det


@functools.lru_cache(maxsize=None)
def motor(model):
    return M.load_motor(model)


@functools.lru_cache(maxsize=None)
def catalogo_curvas():
    return tuple(motor(m) for m in M.motores_con_curva())


def fuera_envolvente(t, w, mot):
    return float(np.mean((t * w > 0) & (np.abs(w) > mot.omega_max(t))))


def seleccionar_par(t, w):
    """Motor más liviano del catálogo con curva (vigente) que cumple pico >= FS |tau|max, nominal >= FS tau_RMS y deja
    <= 1 % de la marcha fuera de su envolvente (empate: mayor pico, como geometry_opt); si ninguno cumple, el de menor
    violación (fuera + déficit de pico y nominal)."""
    req_pk, req_nom = FS * np.abs(t).max(), FS * np.sqrt(np.mean(t ** 2))
    rows = []
    for mot in catalogo_curvas():
        out = fuera_envolvente(t, w, mot)
        feas = mot.peak >= req_pk and mot.nominal >= req_nom and out <= MAX_OVER
        viol = out + max(0.0, req_pk / mot.peak - 1) + max(0.0, req_nom / mot.nominal - 1)
        rows.append(dict(model=mot.model, mass=mot.mass, peak=mot.peak, nominal=mot.nominal, no_load_rpm=mot.no_load_rpm,
                         fuera=out, feasible=feas, viol=viol))
    df = pd.DataFrame(rows)
    if df["feasible"].any():
        best = df[df["feasible"]].sort_values(["mass", "peak"], ascending=[True, False]).iloc[0]
    else:
        best = df.sort_values(["viol", "mass"]).iloc[0]
    return dict(best, req_peak=req_pk, req_nominal=req_nom, req_rpm=float(np.abs(w).max() / M.RPM))


def seleccionar(tau, om):
    sel = {}
    for group, legs in GROUPS.items():
        for k in (1, 2):
            cols = [ACTS.index(f"{l}_a{k}") for l in legs]
            s = seleccionar_par(np.concatenate([tau[:, c] for c in cols]), np.concatenate([om[:, c] for c in cols]))
            for l in legs:
                sel[f"{l}_a{k}"] = s
    return sel


def run(arch, g, theta, speed=1.0, max_iter=10, tol=0.01, log=print):
    """Lazo masa <-> selección. speed escala las velocidades de la marcha (aprox. de una marcha más lenta: mismo par)."""
    mass, prev, hist = None, None, []
    for it in range(max_iter):
        m = build_model(arch, mass)
        ID = D.inverse(m, g, STRIDE)
        tau, om, ok, det = demand(arch, ID, theta)
        om = om * speed
        tau, om = tau[ok], om[ok]
        sel = seleccionar(tau, om)
        new_mass = {a: sel[a]["mass"] for a in ACTS}
        names = tuple(sel[a]["model"] for a in ACTS)
        mb = masa_desglose(m, arch, mass)
        M1 = float(build_model(arch, new_mass).body_subtreemass[0])
        dm = abs(M1 - mb["total"]) / mb["total"]
        res_b = np.linalg.norm(ID["resid_base"][:, :3], axis=1) / (mb["total"] * 9.81)
        hist.append(dict(iter=it, masa_kg=mb["total"], masa_siguiente_kg=M1, dm=dm,
                         motores=" | ".join(names[0::2][:1] + names[1::2][:1] + names[4:5] + names[5:6]),
                         infactibles=",".join(sorted({a[:2] + "_a" + a[-1] for a in ACTS if not sel[a]["feasible"]})),
                         alcanzable=float(ok.mean()), residuo_base_medio=float(res_b.mean())))
        log(f"    [{arch.name} v×{speed:g}] iter {it}: {mb['total']:.2f} -> {M1:.2f} kg | "
            f"|tau|max {np.round(np.abs(tau).max(0)[[0, 1, 4, 5]], 1).tolist()} | rpm "
            f"{np.round(np.abs(om).max(0)[[0, 1, 4, 5]] / M.RPM).tolist()} | {hist[-1]['motores']}"
            + (f" | infactibles {hist[-1]['infactibles']}" if hist[-1]["infactibles"] else ""))
        if it >= 1 and names == prev and dm <= tol:
            break
        prev, mass = names, new_mass
    converged = names == prev and dm <= tol
    # energía con las curvas, sobre la última demanda (masa = la de los motores elegidos)
    dt = float(g["dt"]) * STRIDE
    en = []
    for i, a in enumerate(ACTS):
        r = M.analizar(tau[:, i:i + 1], om[:, i:i + 1], motor(sel[a]["model"]), dt)
        en.append(dict(actuador=a, **r))
    en = pd.DataFrame(en).set_index("actuador")
    v = float(g["speed"]) * speed
    mfin = mb["total"]
    tot = dict(masa_kg=mfin, v_m_s=v, P_mec_pos_W=en["P_mech_pos"].sum(), P_cobre_W=en["P_cu"].sum(),
               P_vacio_W=en["P_noload"].sum(), P_el_W=en["P_el_noregen"].sum(), P_el_regen_W=en["P_el_regen"].sum())
    tot.update(COT_mec=tot["P_mec_pos_W"] / (mfin * 9.81 * v), COT_el=tot["P_el_W"] / (mfin * 9.81 * v),
               Wh_km=tot["P_el_W"] / v * 1000 / 3600, convergio=bool(converged), **{f"masa_{k}": v_ for k, v_ in
                                                                                     masa_desglose(m, arch, mass).items()})
    return dict(hist=pd.DataFrame(hist), sel=pd.DataFrame(sel).T, tau=tau, om=om, det=det[ok], energia=en, totales=tot,
                alcanzable=float(ok.mean()))


# ------------------------------------------------------------------------------------------------
# Medidas normalizadas (para escalar los mecanismos)
# ------------------------------------------------------------------------------------------------
def _ang_entre(a, b):
    """Ángulo [deg] entre los vectores a y b (N, 2), en [0, 180]."""
    c = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _nodos(arch, leg, theta):
    """Nodos del mecanismo (dict de arrays (N, 2), B en el origen) y las barras de cada RR secundario como
    (base, codo, punta, eslabón movido (inicio, fin)) para los ángulos absolutos theta (N, 2)."""
    t = (theta[:, 0], theta[:, 1])
    if isinstance(arch, ArchA):
        lk = arch.lk[leg]; b = lk["best"]
        _, _, _, bars = LK.evaluate(lk["prob"], b["x"], b["f1"], b["f2"], t, b["branch"], detail=True)
        (O, J), (_, P), (B, K1), (_, Q1), (_, K2), (_, Q2) = bars
        n = dict(B=B, O=O, J=J, P=P, K1=K1, Q1=Q1, K2=K2, Q2=Q2)
        rr = {"RR 1": (B, K1, Q1, (O, J)), "RR 2": (O, K2, Q2, (J, P))}
    else:
        prob, x, f2, br, _ = arch._d(leg)
        _, _, _, bars = b_eval(prob, x, f2, t, br, detail=True)
        (O, J), (_, P), (B, K), (_, Q) = bars
        n = dict(B=B, O=O, J=J, P=P, K2=K, Q2=Q)
        rr = {"RR 2": (B, K, Q, (J, P))}
    return n, rr


def _params(arch, leg):
    """r1, r2, f1, f2, barras, dx, dy, a3, rama, rango nominal [deg] y amplificación de par del diseño."""
    g = GROUPS_INV[leg].upper()
    if isinstance(arch, ArchA):
        r = arch.row.loc[g]
        lk = arch.lk[leg]
        l4 = LK.l4_of(lk["prob"], r["l3"], r["f2"], np.radians(r["a3_deg"]))
        return dict(r1=r["r1"], r2=r["r2"], f1=r["f1"], f2=r["f2"], l1=r["l1"], l2=r["l2"], l3=r["l3"], l4=l4,
                    dx=r["dx"], dy=r["dy"], a3=r["a3_deg"], rama=int(r["rr1_branch"]),
                    rng=[(r["theta1_min_deg"], r["theta1_max_deg"]), (r["theta2_min_deg"], r["theta2_max_deg"])],
                    amp=r["torque_amplification"])
    _, x, f2, br, d = arch._d(leg)
    return dict(r1=d["R1"], r2=d["R2"], f1=np.nan, f2=f2, l1=np.nan, l2=np.nan, l3=x[0], l4=d["l4"], dx=x[1], dy=x[2],
                a3=np.degrees(x[3]), rama=int(br), rng=[tuple(v) for v in d["rng_nom_deg"]], amp=d["ratio"])


def medidas_normalizadas(archs, n_grid=25):
    """Medidas adimensionales de cada diseño (dict nombre -> ArchA/ArchB), patas FR y BR. Bajo un escalado
    geométrico (todas las longitudes × s) son invariantes; para escalar basta multiplicarlas por el nuevo largo.

    Devuelve tres tablas:
      longitudes: barras, offsets y |BO| divididos por L = r1 + r2 (largo de la pata) y por r1; f1, f2, a3, rama.
      nodos:      coordenadas de los nodos en la pose de referencia (centro del rango nominal), / L, con O en el
                  origen (x adelante, z arriba).
      cinematica: ángulos de las barras en la referencia, arco de cada manivela en el rango nominal, relación de
                  transmisión dθ_manivela/dq en la referencia (q = rodilla, tobillo), ángulo de transmisión mínimo
                  (biela–eslabón movido, ideal 90°) y distancia mínima al punto muerto (manivela–biela, 0° = muerto)
                  en el rango nominal, y la amplificación de par del diseño."""
    long_, nod, cin = [], [], []
    for name, arch in archs.items():
        for leg in ("fr", "br"):
            p = _params(arch, leg)
            L, r1 = p["r1"] + p["r2"], p["r1"]
            bo = float(np.hypot(p["dx"], p["dy"]))
            f = {"diseño": name, "pata": leg.upper(), "L = r1+r2 [mm]": 1000 * L, "r1/L": p["r1"] / L,
                 "r2/L": p["r2"] / L}
            for k in ("l1", "l2", "l3", "l4", "dx", "dy"):
                f[f"{k}/L"] = p[k] / L
            f["|BO|/L"] = bo / L
            for k in ("l1", "l2", "l3", "l4", "dx", "dy"):
                f[f"{k}/r1"] = p[k] / r1
            f["l1/l2"] = p["l1"] / p["l2"]
            f["l3/l4"] = p["l3"] / p["l4"]
            f.update(f1=p["f1"], f2=p["f2"], **{"a3 [°]": p["a3"], "rama": p["rama"]})
            long_.append(f)

            ref = np.radians([[np.mean(p["rng"][0]), np.mean(p["rng"][1])]])
            n, rr = _nodos(arch, leg, ref)
            O = n["O"][0]
            g = {"diseño": name, "pata": leg.upper()}
            for k, v in n.items():
                g[f"{k} x/L"], g[f"{k} z/L"] = (v[0] - O) / L
            nod.append(g)

            # rango nominal
            a, b = np.radians(p["rng"][0]), np.radians(p["rng"][1])
            t1, t2 = np.meshgrid(np.linspace(*a, n_grid), np.linspace(*b, n_grid))
            grid = np.c_[t1.ravel(), t2.ravel()]
            ng, rrg = _nodos(arch, leg, grid)
            fn = lambda th: arch.act_angles(leg, th)
            act = fn(grid)
            G = jacobian(fn, ref)[0] @ A_MAT                          # d(manivela)/d(rodilla, tobillo)
            c = {"diseño": name, "pata": leg.upper(), "θ1 ref [°]": np.degrees(ref[0, 0]),
                 "θ2 ref [°]": np.degrees(ref[0, 1]), "Δθ1 nominal [°]": np.ptp(p["rng"][0]),
                 "Δθ2 nominal [°]": np.ptp(p["rng"][1])}
            for j, (rrn, (B0, K, Q, (s0, s1))) in enumerate(sorted(rrg.items())):
                k = 0 if rrn == "RR 1" else 1
                ma = np.angle(np.exp(1j * (act[:, k] - np.angle(np.mean(np.exp(1j * act[:, k]))))))
                mu = _ang_entre(B0 - K, Q - K)                       # manivela–biela en el codo
                gam = _ang_entre(Q - K, s1 - s0)
                gam = np.minimum(gam, 180 - gam)                     # biela–eslabón movido, en [0, 90]
                nr = _nodos(arch, leg, ref)[1][rrn]
                c[f"{rrn}: manivela ref [°]"] = np.degrees(np.arctan2(*(nr[1] - nr[0])[0][::-1]))
                c[f"{rrn}: arco manivela [°]"] = np.degrees(np.ptp(ma))
                c[f"{rrn}: dψ/d rodilla"] = G[k, 0]
                c[f"{rrn}: dψ/d tobillo"] = G[k, 1]
                c[f"{rrn}: transmisión mín [°]"] = gam.min()
                c[f"{rrn}: al punto muerto mín [°]"] = np.minimum(mu, 180 - mu).min()
            c["amplificación de par"] = p["amp"]
            cin.append(c)
    idx = ["diseño", "pata"]
    return (pd.DataFrame(long_).set_index(idx), pd.DataFrame(nod).set_index(idx), pd.DataFrame(cin).set_index(idx))
