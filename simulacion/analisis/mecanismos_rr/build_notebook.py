"""
Genera comparacion_mecanismos.ipynb a partir de datos/ (comparar.py).

    python analisis/mecanismos_rr/build_notebook.py [--execute]
"""
import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB = HERE / "comparacion_mecanismos.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Pata RR: comparación de arquitecturas de transmisión (sin política)

¿Cómo conviene llevar los dos motores de cada pata a la rodilla y al tobillo para que el par y el consumo sean
bajos? Se comparan tres arquitecturas, con los motores MyActuator elegidos para cada una y sus curvas características.

| | Arquitectura | Motor 1 | Motor 2 |
|---|---|---|---|
| **A** | Dos RR secundarios acoplados al RR principal (el mecanismo del modelo actual) | en B (torso), mueve la tibia por RR 1 (l1 + l2) | en O (torso, eje de la rodilla), mueve el metatarso por RR 2 (l3 + l4) |
| **B** | Un RR secundario, acoplado al segundo eslabón | directo en la rodilla (O), mueve la tibia | en B ≠ O (torso), mueve el metatarso por un RR (l3 + l4) |
| **C** | Solo el RR principal | directo en la rodilla (O, torso) | directo en el tobillo (J, **sobre la tibia**) |

De A hay dos versiones: **A actual** (la geometría del XML, `geometry_opt/results/linkage_v140.csv`) y **A par** (el
rediseño con prioridad al par, `analisis/dimensionamiento_rr/results/mecanismo/linkage_combo_5_10.csv`). B se
optimiza aquí con el mismo optimizador y los mismos criterios que A (`mecanismos.design_b`). C no tiene mecanismo
que optimizar.

**Sin política.** Las tres se evalúan con **la misma marcha**: el movimiento de rodilla y tobillo y los contactos con
el suelo de la marcha grabada del agente `trained_agents_rr/2026-11-11/20-50-08` (1.13 m/s; 15 entornos × 850
pasos). No se entrena ni se re-simula ninguna política: cada arquitectura solo cambia cómo llegan los motores a las
articulaciones, y las cargas salen por dinámica inversa con la cinemática fija (el método de `geometry_opt`).

**Cómo se calcula** (`mecanismos.py`, `comparar.py`):

1. **Par de rodilla y tobillo.** Dinámica inversa del modelo RR con la masa de cada iteración. La pata es de tubos
   de PLA, las barras van como tubos de PLA en el torso y los motores como masas puntuales: en A y B en el torso, en C
   el del tobillo sobre la tibia. Las fuerzas de suelo se re-resuelven para la masa nueva. Se descuentan el
   amortiguamiento y la fricción del XML en rodilla y tobillo (regularizadores de la tesis; la fricción del motor ya
   está en su curva).
2. **Par y velocidad de cada motor** por trabajo virtual con el Jacobiano de la transmisión: τ_motor = G⁻ᵀ A⁻ᵀ τ_q,
   ω_motor = G A ω_q. En C, G A = I.
3. **Selección** entre los 11 motores MyActuator **vigentes** con curva característica (los descontinuados X6-7, X6-40,
   X8-25 y X10-100 no se consideran; columna `discontinued` del catálogo). Para cada par izquierda/derecha se elige
   el más liviano que cumple pico ≥ 1.2·|τ|máx y nominal ≥ 1.2·τ_RMS, y que deja ≤ 1 % de la marcha fuera de su
   envolvente par-velocidad. Si ninguno cumple, se toma el de menor violación y se marca **infactible**. Se itera
   masa ↔ selección hasta que los motores no cambian y la masa varía ≤ 1 %.
4. **Energía** con la curva de cada motor elegido (`analisis/energia_rr/motores.py`): pérdidas de cobre c·τ² y en
   vacío P0(ω), y potencia eléctrica sin regeneración. Con eso se calculan el COT y los Wh/km.

Además se repite todo con la **marcha a la mitad de velocidad** (aproximación: mismas trayectorias y pares, ω/2).
""")

code(r"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display, Markdown

HERE = Path.cwd().resolve()                   # abrir desde simulacion/analisis/mecanismos_rr/
sys.path.insert(0, str(HERE))
import mecanismos as K
LK, M, D = K.LK, K.M, K.D
DATOS = K.DATOS
RPM = M.RPM

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8.5})
pd.options.display.float_format = "{:.3g}".format

ARQ = ["A_actual", "A_par", "B", "C"]
COL = dict(zip(ARQ, (INK2, C1, C2, C3)))      # un color fijo por arquitectura

def cargar(nombre, v=1):
    r = json.loads((DATOS / f"resultados_{nombre}_v{v:g}.json").read_text())
    d = np.load(DATOS / f"demanda_{nombre}_v{v:g}.npz")
    r["tau"], r["om"] = d["tau"].astype(float), d["om"].astype(float)
    r["sel"] = pd.DataFrame(r["sel"]).set_index("actuador")
    r["energia"] = pd.DataFrame(r["energia"]).set_index("actuador")
    r["hist"] = pd.DataFrame(r["hist"])
    return r

R = {a: cargar(a) for a in ARQ}
R05 = {a: cargar(a, 0.5) for a in ARQ if (DATOS / f"resultados_{a}_v0.5.json").exists()}
ETQ = {a: R[a]["etiqueta"] for a in ARQ}
corto = {"A_actual": "A actual", "A_par": "A par", "B": "B", "C": "C"}
ACTS = K.ACTS
""")

md(r"""
## 1. Las arquitecturas

Plano sagital de la pata (x hacia adelante, z hacia arriba), en la pose de referencia (trazo grueso) y en las
cuatro esquinas del rango nominal de movimiento (tenue). Los cuadrados negros son los motores fijos al torso; en C,
el círculo es el motor del tobillo, que va sobre la tibia.
""")

code(r"""
arch = {"A_actual": K.ArchA("A_actual", "", D.GC.RESULTS_DIR / "linkage_v140.csv"),
        "A_par": K.ArchA("A_par", "", D.OUT / "mecanismo" / "linkage_combo_5_10.csv"),
        "B": K.ArchB("B", "", json.loads((DATOS / f"diseno_b_w{pd.read_csv(DATOS / 'seleccion_b.csv').query('elegido')['w'].iloc[0]:g}.json").read_text())),
        "C": K.ArchC()}
rng = {g: np.radians(pd.read_csv(D.GC.RESULTS_DIR / "linkage_v140.csv").set_index("leg").loc[g.upper(),
       ["theta1_min_deg", "theta1_max_deg", "theta2_min_deg", "theta2_max_deg"]].to_numpy(float)) for g in ("fr", "br")}

def barras(a, leg, th1, th2):
    t = (np.array([th1]), np.array([th2]))
    if a.startswith("A"):
        lk = arch[a].lk[leg]; b = lk["best"]
        _, _, _, bars = LK.evaluate(lk["prob"], b["x"], b["f1"], b["f2"], t, b["branch"], detail=True)
        O = np.array([b["x"][3], -b["x"][4]])
        return [(s[0], e[0]) for s, e in bars], [np.zeros(2), O], []
    if a == "B":
        prob, x, f2, br, _ = arch["B"]._d(leg)
        _, _, _, bars = K.b_eval(prob, x, f2, t, br, detail=True)
        O = np.array([x[1], -x[2]])
        segs = [(s[0], e[0]) for s, e in bars]
        return segs[:2] + [None, None] + segs[2:], [np.zeros(2), O], []
    # C: mismo O que A actual
    b = arch["A_actual"].lk[leg]["best"]; O = np.array([b["x"][3], -b["x"][4]])
    R1, R2 = arch["A_actual"].lk[leg]["prob"]["R1"], arch["A_actual"].lk[leg]["prob"]["R2"]
    J = O + R1 * K.u(th1); P = J + R2 * K.u(th2)
    return [(O, J), (J, P), None, None, None, None], [O], [J]

cbar = [INK2, INK2, C2, C2, C1, C1]
fig, axs = plt.subplots(2, 4, figsize=(15, 8.2))
for j, a in enumerate(ARQ):
    for i, leg in enumerate(("fr", "br")):
        ax = axs[i, j]
        ref = (arch["A_actual"].lk[leg]["prob"]["ref"])
        r = rng[leg]
        poses = [(t1, t2, 0.22) for t1 in r[:2] for t2 in r[2:]] + [(ref[0], ref[1], 1.0)]
        for t1, t2, al in poses:
            segs, mot_t, mot_l = barras(a, leg, t1, t2)
            for k, s in enumerate(segs):
                if s is not None:
                    ax.plot([s[0][0], s[1][0]], [s[0][1], s[1][1]], "-", color=cbar[k], alpha=al, lw=3 if al == 1 else 1.3,
                            solid_capstyle="round")
            if al == 1:
                for p in mot_t:
                    ax.plot(*p, "s", color=INK, ms=9)
                for p in mot_l:
                    ax.plot(*p, "o", color=INK, ms=9)
        ax.set_aspect("equal"); ax.set_title(f"{corto[a]}: pata {leg.upper()}")
        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
h = [plt.Line2D([], [], color=INK2, lw=3, label="tibia + metatarso (RR principal)"),
     plt.Line2D([], [], color=C2, lw=3, label="RR secundario de la tibia (l1 + l2)"),
     plt.Line2D([], [], color=C1, lw=3, label="RR secundario del metatarso (l3 + l4)"),
     plt.Line2D([], [], color=INK, marker="s", ls="", ms=8, label="motor en el torso"),
     plt.Line2D([], [], color=INK, marker="o", ls="", ms=8, label="motor sobre la tibia")]
fig.legend(handles=h, loc="lower center", ncol=5)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()
""")

code(r"""
filas = []
for a in ("A_actual", "A_par"):
    df = arch[a].row
    for g in ("FR", "BR"):
        r = df.loc[g]
        filas.append(dict(arquitectura=corto[a], pata=g, **{k: 1000 * r[k] for k in ("l1", "l2", "l3", "l4", "dx", "dy")},
                          f1=r["f1"], f2=r["f2"]))
for g, d in arch["B"].design.items():
    filas.append(dict(arquitectura="B", pata=g.upper(), l1=np.nan, l2=np.nan, l3=1000 * d["x"][0], l4=1000 * d["l4"],
                      dx=1000 * d["x"][1], dy=1000 * d["x"][2], f1=np.nan, f2=d["f2"]))
display(Markdown("**Geometría de los mecanismos** (mm; f = fracción del eslabón donde se une la biela; B–O = (dx, dy))"))
display(pd.DataFrame(filas).set_index(["arquitectura", "pata"]))
display(Markdown("**Elección del peso de par del diseño B**: carga sin motores, mismo criterio que en A (todas las "
                 "poses alcanzables y la menor suma de picos con FS). Velocidades en rpm, picos en N·m."))
display(pd.read_csv(DATOS / "seleccion_b.csv").set_index("w"))
""")

md(r"""
### 1.0 Medidas normalizadas (para escalar)

Todas son adimensionales: si se escalan todas las longitudes por el mismo factor s, no cambian. Para llevar un diseño
a otro tamaño se multiplican por el nuevo largo de pata L = r1 + r2 (o por r1). Los ángulos, f1, f2, la rama, la
relación de transmisión y la amplificación de par se conservan tal cual.

- **Longitudes**: barras y offsets B–O divididos por L y por r1 (r1 = tibia, r2 = metatarso); l1/l2 y l3/l4.
- **Nodos**: coordenadas en la pose de referencia (centro del rango nominal) divididas por L, con O (pivote de la
  rodilla) en el origen, x hacia adelante y z hacia arriba. B = motor del RR 1 en A, y del RR al metatarso en la
  arquitectura B (allí los nodos de ese RR se llaman K2 y Q2); K = codo (punta de la manivela); Q = unión de la biela al eslabón movido; J = tobillo; P = pie.
- **Cinemática**: ángulo absoluto de la manivela en la referencia, arco que recorre en el rango nominal, relación de
  transmisión dψ/dq (ψ = manivela, q = rodilla o tobillo; |dψ/dq| > 1 = reductor), y sobre toda la caja nominal el
  ángulo de transmisión mínimo (biela–eslabón movido; ideal 90°, malo < ~20°) y la distancia mínima al punto muerto
  (manivela–biela alineadas = 0°). Esos mínimos están en las esquinas de la caja, no necesariamente en la marcha.

**Lo que no escala.** El optimizador tiene dos límites absolutos: la holgura entre barras (5 mm) y el offset mínimo
dx, dy ≥ 34 mm (48 mm a 45°, por el diámetro del motor). A actual y B quedaron en ese mínimo. Si la pata se achica,
|BO|/L tiene que crecer, porque el motor no se achica con ella, y el diseño deja de ser semejante. Con densidad
constante y semejanza geométrica, la masa escala como s³ y los pares como s⁴. A igual número de Froude, las
velocidades angulares escalan como s^-1/2.
""")

code(r"""
pd.options.display.float_format = "{:.3f}".format
NORM = {corto[a]: arch[a] for a in ("A_actual", "A_par", "B")}
T_LONG, T_NODOS, T_CIN = K.medidas_normalizadas(NORM)
display(Markdown("**Longitudes normalizadas**")); display(T_LONG.T)
display(Markdown("**Nodos en la pose de referencia** (/ L, O en el origen)")); display(T_NODOS.T)
display(Markdown("**Cinemática adimensional**")); display(T_CIN.T)
pd.options.display.float_format = "{:.3g}".format
""")

md(r"""
### 1.1 Rango de movimiento: A actual frente a A par

El rango nominal es la caja de ángulos de tibia (θ1) y metatarso (θ2) que el optimizador exige cubrir entera, sin que
las barras se crucen y sin estirar ningún RR más del 95 %. Fuera de esa caja, cada diseño alcanza una región que no
estaba obligado a cubrir.

- **A actual:** la caja va de los extremos de la marcha RRR v140.
- **A par:** la caja va de los extremos de la referencia RR y de las marchas de 20-50-08 y 17-37-28 que caen dentro
  de la unión de la caja de la referencia y la de A actual. Esa unión solo sirvió para descartar las poses de los
  agentes muy lejos de la referencia. Por eso la caja de A par **es más chica** que la de A actual, no más grande.

La figura muestra el espacio de trabajo del pie de cada diseño: las posiciones del pie, respecto al pivote de la
rodilla O (x hacia adelante, z hacia arriba), que el mecanismo alcanza sin cruzar barras ni estirar un RR más del
95 %. Encima van la marcha de 20-50-08 (patas de los dos lados) y la referencia RR.
""")

code(r"""
import mujoco
from loco_mujoco.trajectory.dataclasses import Trajectory
m0 = mujoco.MjModel.from_xml_path(str(D.XML))
qg = np.load(D.OUT / "gait_20-50-08.npz")["qpos"][::4]
qr = np.asarray(Trajectory.load(str(D.SIM / "seneca_loco/data/processed_data/trajectory_adapted_rr_1p40.npz")).data.qpos)[::5]
TH_G = {g: np.vstack([LK.plane_angles(m0, qg, l, True) for l in K.GROUPS[g]]) for g in ("fr", "br")}
TH_R = {g: LK.plane_angles(m0, qr, g, True) for g in ("fr", "br")}

def alcanza(a, leg, th):
    lk = arch[a].lk[leg]; b = lk["best"]
    r, f, _, _ = LK.evaluate(lk["prob"], b["x"], b["f1"], b["f2"], (th[:, 0], th[:, 1]), b["branch"], detail=True)
    return r & f

def arco(ang):
    c = np.angle(np.mean(np.exp(1j * ang)))                       # arco recorrido, sin saltos de ±180°
    d = np.angle(np.exp(1j * (ang - c)))
    return np.degrees(d.max() - d.min())

filas = []
for a in ("A_actual", "A_par"):
    row = arch[a].row
    for g in ("fr", "br"):
        r = row.loc[g.upper()]
        okg, okr = alcanza(a, g, TH_G[g]), alcanza(a, g, TH_R[g])
        act_r = LK.actuator_angles(arch[a].lk[g], TH_R[g][okr])
        act_g = LK.actuator_angles(arch[a].lk[g], TH_G[g][okg])
        filas.append({"diseño": corto[a], "pata": g.upper(),
                      "θ1 nominal [°]": f"{r.theta1_min_deg:.0f} … {r.theta1_max_deg:.0f} ({r.theta1_max_deg - r.theta1_min_deg:.0f})",
                      "θ2 nominal [°]": f"{r.theta2_min_deg:.0f} … {r.theta2_max_deg:.0f} ({r.theta2_max_deg - r.theta2_min_deg:.0f})",
                      "rango extendido (±20°) alcanzado": r.extended_range_pct / 100,
                      "marcha 20-50-08 alcanzada": okg.mean(), "referencia alcanzada": okr.mean(),
                      "arco manivela RR 1, ref. [°]": arco(act_r[:, 0]), "arco manivela RR 2, ref. [°]": arco(act_r[:, 1]),
                      "arco manivela RR 1, marcha [°]": arco(act_g[:, 0]), "arco manivela RR 2, marcha [°]": arco(act_g[:, 1])})
display(pd.DataFrame(filas).set_index(["diseño", "pata"]))
""")

code(r"""
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6))
for ax, g in zip(axs, ("fr", "br")):
    rows = {a: arch[a].row.loc[g.upper()] for a in ("A_actual", "A_par")}
    lo = np.radians([min(r.theta1_min_deg for r in rows.values()), min(r.theta2_min_deg for r in rows.values())]) - np.radians(45)
    hi = np.radians([max(r.theta1_max_deg for r in rows.values()), max(r.theta2_max_deg for r in rows.values())]) + np.radians(45)
    t1, t2 = np.meshgrid(np.linspace(lo[0], hi[0], 220), np.linspace(lo[1], hi[1], 220))
    grid = np.c_[t1.ravel(), t2.ravel()]
    R1, R2 = arch["A_actual"].lk[g]["prob"]["R1"], arch["A_actual"].lk[g]["prob"]["R2"]
    foot = lambda th: R1 * K.u(th[:, 0]) + R2 * K.u(th[:, 1])            # pie respecto a O
    for a, col in (("A_actual", INK2), ("A_par", C1)):
        P = foot(grid[alcanza(a, g, grid)])
        ax.scatter(P[:, 0], P[:, 1], s=2, color=col, alpha=0.25, lw=0)
    Pg, Pr = foot(TH_G[g][::3]), foot(TH_R[g])
    ax.scatter(Pg[:, 0], Pg[:, 1], s=2, color=C2, alpha=0.4, lw=0)
    ax.plot(Pr[:, 0], Pr[:, 1], color=INK, lw=1.0)
    ax.plot(0, 0, "s", color=INK, ms=8)
    ax.set(title=f"Pata {g.upper()}: espacio de trabajo del pie (respecto a O)", xlabel="x [m]", ylabel="z [m]")
    ax.set_aspect("equal")
h = [plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.35, label="alcanzable A actual"),
     plt.Rectangle((0, 0), 1, 1, color=C1, alpha=0.35, label="alcanzable A par"),
     plt.Line2D([], [], color=C2, marker="o", ls="", ms=4, label="marcha 20-50-08"),
     plt.Line2D([], [], color=INK, label="referencia RR"),
     plt.Line2D([], [], color=INK, marker="s", ls="", ms=7, label="pivote de la rodilla O")]
fig.legend(handles=h, loc="lower center", ncol=5)
plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.show()
""")


md(r"""
**Lectura.**

- **Rango nominal.** El de A par es más chico:
  - tibia delantera, 28° frente a 42°;
  - metatarso trasero, 54° frente a 78°;
  - tibia trasera, 27° frente a 30°;
  - metatarso delantero, igual (89° frente a 88°).
- **Región alcanzable.** La de A actual es mucho mayor; la de A par se ciñe a lo que la pata necesita. El margen fuera
  del rango nominal también es menor: 76 % del rango extendido (±20°) delante y 64 % detrás, frente a 82 % y 100 %.
- **Marchas.** Los dos alcanzan toda la marcha de 20-50-08 y toda la referencia. Delante, la marcha llega a θ1 ≈ +5°,
  fuera de la caja de A par pero dentro de su región alcanzable.
- **Arco de las manivelas.** Para el mismo movimiento de la pata, la manivela de A par recorre un arco mayor:

  | Manivela | Arco en la referencia (A par / A actual) |
  |---|---|
  | RR 1 delantera | 27.5° / 15.9° |
  | RR 1 trasera | 33.5° / 13.7° |
  | RR 2 delantera | 91° / 78° |
  | RR 2 trasera | 54° / 30° |

  Es la reducción que baja el par, pagada en velocidad.
- **Consecuencia.** A par baja el par en parte porque se le pidió cubrir menos rango. Un agente reentrenado con este
  mecanismo tiene menos margen para salirse de la referencia que con A actual. Si se quiere el mismo rango que A
  actual, hay que rediseñar A par exigiendo esa caja, y probablemente el par suba algo.
""")

md(r"""
## 2. Par y velocidad que pide cada motor

Demanda de la última iteración (con la masa de los motores elegidos). Motor 1 / motor 2 según la tabla de arriba;
izquierda = derecha.
""")

code(r"""
def demanda(r):
    t, w = r["tau"], r["om"]
    sel = {"del. motor 1": 0, "del. motor 2": 1, "tras. motor 1": 4, "tras. motor 2": 5}
    return pd.DataFrame({k: {"|τ| máx [N·m]": np.abs(t[:, i]).max(), "τ RMS [N·m]": np.sqrt((t[:, i] ** 2).mean()),
                             "|ω| máx [rpm]": np.abs(w[:, i]).max() / RPM, "|ω| p50 [rpm]": np.median(np.abs(w[:, i])) / RPM}
                         for k, i in sel.items()}).T

dem = pd.concat({corto[a]: demanda(R[a]) for a in ARQ}, axis=0)
display(dem.unstack(0).swaplevel(0, 1, axis=1).sort_index(axis=1, level=0, sort_remaining=False).round(1))

fig, axs = plt.subplots(1, 3, figsize=(14, 3.4))
x = np.arange(4); wb = 0.2
lab = ["del. 1", "del. 2", "tras. 1", "tras. 2"]
for k, a in enumerate(ARQ):
    d = demanda(R[a])
    for ax, c in zip(axs, ["|τ| máx [N·m]", "τ RMS [N·m]", "|ω| máx [rpm]"]):
        ax.bar(x + (k - 1.5) * wb, d[c], wb * 0.92, color=COL[a], label=corto[a])
for ax, c in zip(axs, ["|τ| máx [N·m]", "τ RMS [N·m]", "|ω| máx [rpm]"]):
    ax.set_xticks(x, lab); ax.set_title(c); ax.grid(axis="x", visible=False)
axs[0].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Motores elegidos y masa del robot
""")

code(r"""
filas = {}
for a in ARQ:
    s = R[a]["sel"]; t = R[a]["totales"]
    f = {}
    for nombre, act in (("del. motor 1", "fr_a1"), ("del. motor 2", "fr_a2"), ("tras. motor 1", "br_a1"), ("tras. motor 2", "br_a2")):
        f[nombre] = s.loc[act, "model"] + ("" if s.loc[act, "feasible"] else " (infactible)")
    f.update({"masa motores [kg]": t["masa_motores"], "masa barras [kg]": t["masa_barras"],
              "masa estructura [kg]": t["masa_estructura"], "masa total [kg]": t["masa_total"],
              "iteraciones": len(R[a]["hist"]), "convergió": t["convergio"], "poses alcanzables": R[a]["alcanzable"]})
    filas[corto[a]] = f
display(pd.DataFrame(filas))

fig, ax = plt.subplots(figsize=(8, 2.8))
partes = [("masa_torso", "torso", INK2), ("masa_estructura", "pata (tubos PLA)", C4), ("masa_barras", "barras", C2),
          ("masa_motores", "motores", C1)]
left = np.zeros(len(ARQ))
for k, nombre, c in partes:
    v = np.array([R[a]["totales"][k] for a in ARQ])
    ax.barh(range(len(ARQ)), v, left=left, color=c, height=0.6, label=nombre, edgecolor="white", lw=2)
    left += v
for i, a in enumerate(ARQ):
    ax.text(left[i] + 0.1, i, f"{left[i]:.2f} kg", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(ARQ)), [corto[a] for a in ARQ]); ax.invert_yaxis(); ax.set_xlabel("masa [kg]")
ax.grid(axis="y", visible=False); ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
plt.tight_layout(); plt.show()

display(Markdown("**Requisitos y motor elegido por par de actuadores** (FS 1.2 incluido en los requisitos)"))
cols = ["model", "mass", "peak", "nominal", "no_load_rpm", "req_peak", "req_nominal", "req_rpm", "fuera", "feasible"]
display(pd.concat({corto[a]: R[a]["sel"].loc[["fr_a1", "fr_a2", "br_a1", "br_a2"], cols] for a in ARQ}).round(3))
display(Markdown("**Lazo masa ↔ selección**"))
display(pd.concat({corto[a]: R[a]["hist"] for a in ARQ}).round(3))
""")

md(r"""
## 4. Puntos de operación sobre la envolvente de cada motor elegido

Cada punto es una muestra de la marcha (|ω|, |τ|) del motor 1 y 2 de la pata delantera y de la trasera. Azul:
cuadrante motor; naranja: frenado. La línea negra es la envolvente par-velocidad de la curva del fabricante, la
discontinua el par de pico y la punteada el nominal.
""")

code(r"""
def envolventes(a, n=3000, seed=0):
    r = R[a]; rs = np.random.default_rng(seed)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
    for ax, (nombre, act) in zip(axs, (("del. motor 1", "fr_a1"), ("del. motor 2", "fr_a2"), ("tras. motor 1", "br_a1"),
                                       ("tras. motor 2", "br_a2"))):
        i = ACTS.index(act); mot = K.motor(r["sel"].loc[act, "model"])
        t, w = r["tau"][:, i], r["om"][:, i]
        idx = rs.choice(len(t), min(n, len(t)), replace=False); t, w = t[idx], w[idx]
        mo = t * w > 0
        ax.scatter(np.abs(w[mo]) / RPM, np.abs(t[mo]), s=4, color=C1, alpha=0.35, lw=0)
        ax.scatter(np.abs(w[~mo]) / RPM, np.abs(t[~mo]), s=4, color=C2, alpha=0.35, lw=0)
        tt = np.linspace(0, mot.peak, 50)
        ax.plot(mot.omega_max(tt) / RPM, tt, color=INK, lw=1.3)
        ax.axhline(mot.peak, color=INK, lw=1, ls="--"); ax.axhline(mot.nominal, color=INK2, lw=1, ls=":")
        ax.set(title=f"{nombre}: {mot.model}", xlabel="|ω| [rpm]", ylabel="|τ| [N·m]",
               xlim=(0, max(mot.no_load_rpm, np.abs(w).max() / RPM) * 1.05), ylim=(0, max(mot.peak, np.abs(t).max()) * 1.08))
    fig.suptitle(ETQ[a], y=1.02); plt.tight_layout(); plt.show()

for a in ARQ:
    envolventes(a)
""")

md(r"""
## 5. Energía y costo de transporte

Con las curvas de cada motor elegido, sobre la marcha a 1.13 m/s con la masa final de cada arquitectura.
COT = P / (m g v); "eléctrica" sin regeneración (la energía de frenado se disipa). En la primera gráfica las barras
son los promedios de potencia mecánica positiva, pérdidas de cobre y pérdidas en vacío; el rombo es la potencia
eléctrica sin regeneración, algo menor que su suma porque en el frenado la potencia eléctrica se recorta a 0.
""")

code(r"""
tot = pd.DataFrame({corto[a]: R[a]["totales"] for a in ARQ}).T
cols = ["masa_kg", "P_mec_pos_W", "P_cobre_W", "P_vacio_W", "P_el_W", "P_el_regen_W", "COT_mec", "COT_el", "Wh_km"]
display(tot[cols].astype(float).round(3))

fig, axs = plt.subplots(1, 3, figsize=(14, 3.3))
lab = [corto[a] for a in ARQ]
bottom = np.zeros(len(ARQ))
for k, nombre, c in (("P_mec_pos_W", "mecánica (+)", C1), ("P_cobre_W", "cobre", C2), ("P_vacio_W", "vacío", C4)):
    v = tot[k].astype(float).to_numpy()
    axs[0].bar(lab, v, bottom=bottom, color=c, label=nombre, width=0.6, edgecolor="white", lw=1.5); bottom += v
pel = tot["P_el_W"].astype(float).to_numpy()
axs[0].plot(lab, pel, "D", color=INK, ms=7, label="eléctrica sin regen.")
axs[0].set_title("Componentes de la potencia media [W]"); axs[0].legend(fontsize=8)
for ax, k, t in ((axs[1], "COT_el", "COT eléctrico"), (axs[2], "Wh_km", "Energía [Wh/km]")):
    v = tot[k].astype(float).to_numpy()
    ax.bar(lab, v, color=[COL[a] for a in ARQ], width=0.6)
    for i, y in enumerate(v):
        ax.text(i, y, f"{y:.3g}", ha="center", va="bottom", fontsize=8.5)
    ax.set_title(t)
for ax in axs:
    ax.grid(axis="x", visible=False)
plt.tight_layout(); plt.show()

display(Markdown("**Por motor** (pata delantera y trasera derechas; potencias en W)"))
ec = ["motor", "tau_max", "tau_rms", "rms_over_nominal", "peak_util", "frac_over_speed", "P_mech_pos", "P_cu", "P_noload",
      "P_el_noregen", "eff_motoring"]
display(pd.concat({corto[a]: R[a]["energia"].loc[["fr_a1", "fr_a2", "br_a1", "br_a2"], ec] for a in ARQ}).round(3))
""")

md(r"""
## 6. Con la marcha a la mitad de velocidad

Aproximación: las mismas trayectorias recorridas a la mitad de velocidad, con los mismos pares y ω/2. Es
conservadora para el par, porque en una marcha más lenta bajan las cargas de inercia. Sirve para ver qué motores
alcanzarían si la velocidad deja de ser la restricción.
""")

code(r"""
if R05:
    f = {}
    for a in R05:
        s = R05[a]["sel"]; t = R05[a]["totales"]
        f[corto[a]] = {"del. motor 1": s.loc["fr_a1", "model"] + ("" if s.loc["fr_a1", "feasible"] else " (inf.)"),
                       "del. motor 2": s.loc["fr_a2", "model"] + ("" if s.loc["fr_a2", "feasible"] else " (inf.)"),
                       "tras. motor 1": s.loc["br_a1", "model"] + ("" if s.loc["br_a1", "feasible"] else " (inf.)"),
                       "tras. motor 2": s.loc["br_a2", "model"] + ("" if s.loc["br_a2", "feasible"] else " (inf.)"),
                       "masa motores [kg]": t["masa_motores"], "masa total [kg]": t["masa_total"],
                       "P eléctrica [W]": t["P_el_W"], "COT eléctrico": t["COT_el"], "Wh/km": t["Wh_km"]}
    display(pd.DataFrame(f))
""")

md(r"""
## 7. Conclusiones

CONCLUSIONES
""")

CONCLUSIONES = r"""Catálogo: 11 motores vigentes con curva (sin los descontinuados X6-7, X6-40, X8-25 y X10-100).

**1. Ranking a 1.13 m/s** (lazo de masas convergido; * = infactible):

| | Masa final | Motores (del. 1 / del. 2 / tras. 1 / tras. 2) | P eléctrica | COT eléctrico | Wh/km |
|---|---|---|---|---|---|
| **A par** | **10.03 kg** | X10-40* / X6-50-L / X4-36-L / X6-50-L | **134 W** | **1.21** | **32.9** |
| C | 13.13 kg | X8-150 / X6-50-L / X8-150 / X8-150 | 216 W | 1.49 | 53.2 |
| B | 14.52 kg | X8-150 ×4 | 258 W | 1.61 | 63.6 |
| A actual | 15.77 kg | X8-150 / X8-150 / X10-200* / X10-200* | 297 W | 1.70 | 73.1 |

**2. A par gana porque su mecanismo es un reductor.** En todo el rango la manivela gira más que la articulación
(|det G| ≥ 1). Pide menos par a cambio de más velocidad: con la masa inicial (3.9 kg, sin motores), 5.5–11.8 N·m
frente a 7.6–18.9 N·m de la transmisión directa (C). Menos par da motores más livianos, y el lazo de masas se
detiene pronto.

**3. Sin el X8-25, el motor 1 delantero de A par queda infactible.** Ese motor pide ~12 N·m con FS a 200 rpm. El X8-25
(254 rpm) era el único que lo cumplía; ahora el más cercano es el X10-40 (186 rpm, 1.15 kg), que deja el 2.1 % de la
marcha fuera de su envolvente. Por eso A par sube de 9.15 a 10.03 kg. Con la marcha más lenta el problema
desaparece (punto 6). Sin el X6-40, C sube de 12.75 a 13.13 kg.

**4. C (solo el RR principal) es la más simple, pero no aprovecha la velocidad de los motores.** Con transmisión
directa la rodilla y el tobillo piden 45–62 N·m a 13 kg y giran a ≤ 103 rpm. Además el motor del tobillo va sobre la
tibia.

**5. B no mejora a C.** El motor de la rodilla carga también con el acoplamiento del RR. Detrás, el RR del metatarso
amplifica el par 1.23× (81 N·m), con la base B restringida a 34–84 mm detrás y arriba de O. Otras posiciones de B no
se exploraron. **A actual** amplifica el par trasero 2–4×: ni el X10-200 alcanza.

**6. Marcha a la mitad de velocidad:** solo ayuda a A par, que queda con **8 × X4-36-L, 6.77 kg y 67 W**. B y C no cambian, porque los limita el par y no la velocidad.

**7. Energía.** En todas, las pérdidas en vacío (proporcionales a la velocidad, β = 0) son el término mayor. El COT
eléctrico de 1.2–1.7 es muy inferior a los 12–14 de `energia_rr.ipynb`. Allí la marcha era la del agente, con la
manivela RR 1 cruzando el punto muerto, y la pata era de cápsulas macizas. Aquí las manivelas siguen la rama de diseño
y se descuenta el amortiguamiento del XML.

**8. Límites.**
- La marcha es la de 20-50-08 para todas.
- Criterio |τ|máx con FS 1.2.
- Solo motores con curva (X4-36-L: pico 30 N·m).
- Motores y barras como masas puntuales; tubos sin redimensionar.
- Desequilibrio medio de la base de 3.5–8.4 % del peso.
- La marcha más lenta es una aproximación.

**9. Recomendación:** seguir con **A par** y una **marcha más lenta**, para que los 8 motores sean X4-36-L (6.8 kg).
A la velocidad actual, el motor 1 delantero no tiene un motor vigente que lo cubra."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    for c in nb.cells:
        c.source = c.source.replace("CONCLUSIONES", CONCLUSIONES)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, NB)
    print("escrito", NB)


if __name__ == "__main__":
    main()
