"""
Genera hallazgos.ipynb: los hallazgos del fine-tune RR con la G(s) del MyActuator y del análisis de par y energía,
cada uno con su evidencia. El análisis completo está en energia_rr.ipynb (build_notebook.py).

    python analisis/energia_rr/diag_pies.py              # GPU, una vez: datos/pies.npz
    python analisis/energia_rr/build_hallazgos.py --execute

Lee datos/ (preparar_datos.py y diag_pies.py) y los eval_rr.json de los agentes; no necesita GPU.
"""
import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB = HERE / "hallazgos.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Hallazgos: pata RR con la función de transferencia del MyActuator

Este notebook resume **qué se aprendió** al hacer el fine-tune del agente RR con control por posición a través de
la G(s) identificada en el MyActuator (G(s) = 1.013 / (0.0146 s + 1) · e^(−0.0053 s)) y al evaluar su par y su
consumo con las curvas de los motores. Cada hallazgo trae su evidencia. El análisis completo, con todas las tablas
por motor, está en [`energia_rr.ipynb`](energia_rr.ipynb).

| # | Hallazgo | Consecuencia |
|---|---|---|
| 1 | Los dos primeros agentes con G(s) **caminaban hacia atrás**: copiaban los ángulos, pero el pie apoyado avanzaba respecto al tronco. La referencia no fija el sentido y el peso de velocidad no era la causa. | Hay que arrancar de una marcha que ya avanza. |
| 2 | 17-37-28 mueve las manivelas RR 1 en **arcos de 60–120°** (la referencia, 14–16°), con ramas distintas a izquierda y derecha. El 34 % de su marcha caía fuera del rango de acción. | Rango de acción ampliado a la unión de 17-37-28 y la referencia. |
| 3 | Un servo de posición **no reproduce el equilibrio** del control por par: copiar la marcha de 17-37-28 (R² ≥ 0.993) no basta para no caerse. | La copia es solo el punto de partida; PPO aprende el equilibrio. |
| 4 | Con la capa de salida copiada de 17-37-28 y el rango ampliado, **20-50-08 camina a 1.125 m/s sin caídas**. | Agente RR con G(s) disponible. |
| 5 | El **amortiguamiento de las manivelas del XML** (1.5 N·m·s/rad) se lleva el **61 % de la potencia** de la marcha. | Revisar ese valor antes de reentrenar. |
| 6 | Las RR 1 piden **65–78 N·m y 250–316 rpm** a la vez: **ningún motor MyActuator** da eso. | El límite es la velocidad, y viene de la marcha. |
| 7 | X4-36 no alcanza; `geometry_opt` encuentra motores para las RR 2, no para las RR 1. Con la masa de cualquier juego realista el agente **se cae**. | Reentrenar con la masa de los motores. |
| 8 | La marcha es **muy cara**: COT mecánico ≈ 6.9 (un cuadrúpedo eficiente: 0.2–1). | Penalizar velocidad o potencia de las manivelas. |

**Datos.** `datos/pies.npz` (`diag_pies.py`, GPU): pies respecto al tronco de 4 agentes. `datos/rollout_*.npz` y
`datos/lazo_go*.json` (`preparar_datos.py`, GPU): rollouts de 32 entornos × 1000 pasos y lazo de selección de
motores. Las tablas del hallazgo 3 vienen de diagnósticos puntuales del 2026-11-11 (ver allí).
""")

code(r"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display, Markdown

HERE = Path.cwd().resolve()                       # abrir desde simulacion/analisis/energia_rr/
sys.path.insert(0, str(HERE))
import motores as M

SENECA = HERE.parents[1] / "seneca_loco"
DATOS = HERE / "datos"
RPM, G = M.RPM, 9.81

# paleta categórica validada (skill dataviz, modo claro); un color fijo por agente en todo el notebook
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8.5,
})
pd.options.display.float_format = "{:.3g}".format

AGENTES = {  # etiqueta en pies.npz -> (carpeta, nombre, color)
    "b1737": ("2026-11-04/17-37-28", "17-37-28 (par)", C1),
    "t0643": ("2026-11-11/06-43-54", "06-43-54 (G(s), cabeza en 0, rootvel 20)", C4),
    "t0821": ("2026-11-11/08-21-19", "08-21-19 (G(s), cabeza en 0, rootvel 4)", C2),
    "t2050": ("2026-11-11/20-50-08", "20-50-08 (G(s), cabeza copiada)", C3),
}
REF_COL = INK2
P = dict(np.load(DATOS / "pies.npz"))
LEGS = list(P["legs"]); ACTS = list(P["acts"])


def load(name):
    d = np.load(DATOS / name, allow_pickle=True)
    o = {k: d[k] for k in d.files}
    for k in ("dt", "total_mass"):
        o[k] = float(o[k])
    return M.par_salida(o)          # o["tau"] = par en la salida del motor; o["tau_sim"] = actuator_force


def velocidad(o):
    return float(np.nanmean(np.where(o["alive"], o["vx"], np.nan)))


def eval_json(run):
    p = SENECA / "artifacts/trained_agents_rr" / run / "eval_rr.json"
    return json.loads(p.read_text())
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Hallazgo 1. La marcha hacia atrás: el pie apoyado avanzaba respecto al tronco

Las corridas 06-43-54 y 08-21-19 arrancaron con la capa de salida del actor en cero (pose central de las
manivelas). Las dos imitaban bien las articulaciones (RMS de rodilla/tobillo 5.4°, mejor que 17-37-28) y no se
caían, pero **avanzaban a −0.36 m/s** con una referencia de +1.40 m/s. Bajar el peso de la velocidad del tronco de
20 a 4 no cambió nada.

Para entender por qué, se mide la velocidad del pie respecto al tronco **mientras el pie está en el suelo** (altura
del pie menor que su percentil 2 + 3 mm). Para empujar el cuerpo hacia adelante sin deslizar, el pie apoyado tiene
que ir hacia atrás respecto al tronco, a la velocidad del tronco.
""")

code(r"""
def apoyo(tag):
    dt = float(P[f"{tag}_dt"])
    fx, fz = P[f"{tag}_fx"], P[f"{tag}_fz"]
    v = np.gradient(fx, dt, axis=0)
    filas = {}
    for i, l in enumerate(LEGS):
        c = fz[..., i] < np.quantile(fz[..., i], 0.02) + 0.003
        filas[l] = v[..., i][c].mean()
    return filas

def apoyo_ref():
    dt = float(P["b1737_dt"])
    rfx, rfz = P["b1737_rfx"], P["b1737_rfz"]
    v = np.gradient(rfx, dt, axis=0)
    return {l: v[..., i][rfz[..., i] < rfz[..., i].min() + 0.003].mean() for i, l in enumerate(LEGS)}

tab = {nombre: {"v tronco [m/s]": P[f"{t}_vx"].mean(), "caídas": int(P[f"{t}_absorbing"].sum()),
                **{f"pie {l} apoyado − tronco [m/s]": v for l, v in apoyo(t).items()}}
       for t, (_, nombre, _) in AGENTES.items()}
tab["referencia (pie en su punto más bajo)"] = {"v tronco [m/s]": P["b1737_ref_vx"].mean(), "caídas": np.nan,
                                               **{f"pie {l} apoyado − tronco [m/s]": v for l, v in apoyo_ref().items()}}
display(pd.DataFrame(tab).T)

fig, ax = plt.subplots(figsize=(8.5, 3.2))
x = np.arange(4); wb = 0.2
for k, (t, (_, nombre, col)) in enumerate(AGENTES.items()):
    ax.bar(x + (k - 1.5) * wb, list(apoyo(t).values()), wb * 0.9, color=col, label=nombre)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x, [f"pie {l.upper()}" for l in LEGS])
ax.set(ylabel="v pie − v tronco en apoyo [m/s]",
       title="Pie apoyado respecto al tronco: < 0 empuja hacia adelante, > 0 hacia atrás")
ax.grid(axis="x", visible=False); ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.08))
plt.tight_layout(); plt.show()
""")

code(r"""
# lazo que describe el pie respecto al tronco (un entorno, 2 s); la flecha marca el sentido en el apoyo
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
sl = slice(100, 300)
for ax, (i, l) in zip(axs, [(0, "delantero derecho (FR)"), (2, "trasero derecho (BR)")]):
    ax.plot(P["b1737_rfx"][sl, 0, i], P["b1737_rfz"][sl, 0, i] * 1000, color=REF_COL, ls="--", lw=1.2,
            label="referencia")
    for t in ("b1737", "t0821", "t2050"):
        _, nombre, col = AGENTES[t]
        fx, fz = P[f"{t}_fx"][sl, 0, i], P[f"{t}_fz"][sl, 0, i] * 1000
        ax.plot(fx, fz, color=col, lw=1.2, label=nombre)
        k = int(np.argmin(fz[:60])); k = max(min(k, 57), 1)
        ax.annotate("", xy=(fx[k + 2], fz[k + 2]), xytext=(fx[k - 1], fz[k - 1]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, mutation_scale=14))
    ax.set(title=f"Pie {l}", xlabel="x pie − x tronco [m]   (adelante →)")
axs[0].set_ylabel("z pie [mm]")
axs[0].legend(loc="upper left", fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Lectura.**

- Los agentes que avanzan (17-37-28 y 20-50-08) barren el pie apoyado hacia atrás a −0.5…−0.7 m/s respecto al
  tronco. Los que retroceden (06-43-54 y 08-21-19) lo llevan hacia adelante a +0.2…+0.5 m/s: el pie apoyado empuja el
  cuerpo hacia atrás.
- Los lazos de los agentes ocupan aproximadamente la misma zona que el de la referencia (mismo ancho, algo más
  bajos): por eso la recompensa de imitación (ángulos y posiciones de los pies relativas al tronco) es casi igual en
  las corridas buenas y en las malas. La diferencia está en **en qué tramo del lazo el pie toca el suelo**, y la recompensa no la mide.
- **La referencia no fija ese tramo.** En su punto más bajo los pies delanteros de la referencia van hacia atrás a
  solo −0.3…−0.4 m/s respecto al tronco mientras el tronco va a 1.40 m/s: es decir, en la referencia el pie delantero
  "apoyado" desliza hacia adelante a ~1 m/s. La referencia es cinemática; el contacto lo elige la política.
- El peso de la velocidad del tronco no lo corrige: con `rootvel_w_exp` 20 y con 4 el resultado es el mismo
  (−0.36 m/s). El término de velocidad vale ~0.5 de ~3.4 de recompensa por paso, y la política encontró antes el
  óptimo local de imitar bien hacia atrás.
- **Corrección:** arrancar el fine-tune desde una marcha que ya avanza, copiando en la capa de salida la marcha de
  17-37-28 (`finetune.actor_head_from_init`, hallazgo 3).
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Hallazgo 2. 17-37-28 usa arcos de manivela mucho mayores que la referencia

Para copiar la marcha de 17-37-28 en un control por posición hay que expresar sus ángulos de manivela como
acciones a ∈ [−1, 1]: ángulo = centro + K · a · semirrango. El primer rango de acción (centro ± 1.5 × el semirrango
de la referencia) resultó demasiado estrecho.
""")

code(r"""
o_base = load("rollout_1737_nominal.npz")
o_nom = load("rollout_tf_nominal.npz")
cfg = yaml.safe_load((SENECA / "simulation/training/conf_rr_finetune_tf.yaml").read_text())
cp = cfg["finetune"]["experiment"]["env_params"]["control_params"]
NEW_C, NEW_H, K = np.array(cp["action_center_deg"]), np.array(cp["action_half_range_deg"]), cp["tf_gain"]
# primer rango (06-43-54 y 08-21-19): extremos de la referencia, centro ± 1.5 × semirrango
OLD_C = np.array([-4.17, -136.08, -4.17, -136.08, -34.84, -119.29, -34.84, -119.29])
OLD_H = np.array([11.9, 58.1, 11.9, 58.1, 10.2, 22.3, 10.2, 22.3])
REF = P["ref_crank_deg"]

def ang(o):   # ángulo de manivela sin vueltas, centrado en el rango nuevo
    q = NEW_C + np.degrees(np.angle(np.exp(1j * (o["qc"].astype(float) - np.radians(NEW_C)))))
    return q[o["alive"]]
q17, q20 = ang(o_base), ang(o_nom)
ref = NEW_C + ((REF - NEW_C + 180) % 360 - 180)

fuera = np.abs((q17 - OLD_C) / (K * OLD_H)) > 1
filas = {}
for i, a in enumerate(ACTS):
    filas[a] = {"referencia: arco [°]": np.ptp(ref[:, i]),
                "17-37-28: arco p1–p99 [°]": np.subtract(*np.percentile(q17[:, i], [99, 1])),
                "17-37-28: mediana [°]": np.median(q17[:, i]),
                "20-50-08: arco p1–p99 [°]": np.subtract(*np.percentile(q20[:, i], [99, 1])),
                "17-37-28 fuera del primer rango": fuera[:, i].mean()}
display(pd.DataFrame(filas).T)
display(Markdown(f"Fracción de la marcha de 17-37-28 (muestras × manivelas) fuera del primer rango de acción: "
                 f"**{fuera.mean():.0%}**."))
""")

code(r"""
fig, axs = plt.subplots(2, 4, figsize=(13, 5.2))
for i, a in enumerate(ACTS):
    ax = axs[i % 2, i // 2]
    lo = min(q17[:, i].min(), NEW_C[i] - NEW_H[i]) - 5; hi = max(q17[:, i].max(), NEW_C[i] + NEW_H[i]) + 5
    bins = np.linspace(lo, hi, 70)
    ax.axvspan(OLD_C[i] - K * OLD_H[i], OLD_C[i] + K * OLD_H[i], color=GRID, lw=0, label="primer rango de acción")
    for x in (NEW_C[i] - K * NEW_H[i], NEW_C[i] + K * NEW_H[i]):
        ax.axvline(x, color=INK, lw=1, ls=":")
    ax.hist(ref[:, i], bins, density=True, histtype="step", color=REF_COL, ls="--", lw=1.3, label="referencia")
    ax.hist(q17[:, i], bins, density=True, histtype="step", color=C1, lw=1.4, label="17-37-28 (par)")
    ax.hist(q20[:, i], bins, density=True, histtype="step", color=C3, lw=1.4, label="20-50-08 (G(s))")
    ax.set(title=a, yticks=[]); ax.grid(axis="y", visible=False)
    if i % 2:
        ax.set_xlabel("ángulo de manivela [°]")
h, l = axs[0, 0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color=INK, lw=1, ls=":")); l.append("rango nuevo")
fig.legend(h, l, loc="lower center", ncol=5)
fig.suptitle("Distribución del ángulo de cada manivela (fila de arriba RR 1, abajo RR 2)", y=1.0)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()
""")

md(r"""
**Lectura.**

- Las RR 1 de 17-37-28 recorren **60–120°** donde la referencia recorre 14–16°, y lo hacen sin alejarse de la
  referencia en la rodilla: lejos de la pose de referencia el mecanismo RR 1 es poco sensible (mucho giro de
  manivela para poco giro de rodilla).
- Las RR 1 delanteras izquierda y derecha usan **ramas distintas** del mecanismo (medianas de fr_rr1 y fl_rr1
  separadas ~35°, y fl_rr1 recorre el doble de arco): la marcha no es simétrica en las manivelas aunque lo sea en las
  rodillas. Las RR 2 sí se quedan en el rango de la referencia.
- Con el primer rango, el 34 % de la marcha de 17-37-28 necesitaba |a| > 1: la copia de la marcha no se podía
  representar. El rango nuevo es la unión de los rangos de 17-37-28 (p0.2–p99.8) y de la referencia, simétrico entre
  izquierda y derecha, +10 % (`conf_rr_finetune_tf.yaml`).
- 20-50-08 conserva esos arcos grandes. Ese es el origen de las 250–316 rpm de las RR 1 (hallazgo 6).
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Hallazgo 3. Un servo de posición no reproduce el equilibrio del control por par

**La copia.** `finetune.actor_head_from_init` corre 17-37-28 en su entorno de par (512 entornos × 300 pasos), toma
las 256 activaciones de la última capa oculta y ajusta por mínimos cuadrados (ridge 1e-3) la capa de salida nueva
para que comande el ángulo que tendrá la manivela L pasos de control después. El ajuste es casi perfecto, con
cualquier adelanto L.

**El lazo cerrado.** Esa política copiada, puesta a caminar con G(s) + PD, **se cae en todos los entornos**. Lo mismo
pasa con una G(s) casi ideal (τ = 1 ms, sin retardo), así que no es el retardo de G(s) sino el tipo de control: el PD
rígido impone el ángulo y no deja que la pata ceda como con el control por par. A la inversa, 17-37-28 con su acción
retrasada 2 pasos (20 ms) en su propio entorno de par ya se cae 123 veces: la marcha de par vive cerca del borde de
estabilidad.

Valores medidos el 2026-11-11 con los prototipos del diagnóstico (32 entornos × 600 pasos, política determinista);
no se regeneran aquí.
""")

code(r"""
r2 = pd.DataFrame({"adelanto L [pasos]": [0, 1, 2, 3, 4],
                   "R² mínimo (8 manivelas)": [0.993, 0.993, 0.993, 0.993, 0.993],
                   "R² máximo": [0.999, 0.999, 1.0, 0.999, 0.999]}).set_index("adelanto L [pasos]")
display(Markdown("**Ajuste de la capa de salida a la marcha de 17-37-28** (rango nuevo: 0 % de |a| > 1)"))
display(r2)

lazo = pd.DataFrame([
    ("G(s) del MyActuator", 1, 543, 32), ("G(s) del MyActuator", 2, 484, 32), ("G(s) del MyActuator", 3, 518, 32),
    ("G(s) ideal (τ 1 ms, sin retardo)", 0, 616, 32), ("G(s) ideal (τ 1 ms, sin retardo)", 1, 445, 32),
], columns=["control", "adelanto L", "caídas en 600 pasos", "entornos caídos (de 32)"]).set_index(["control", "adelanto L"])
display(Markdown("**Política copiada en lazo cerrado, sin entrenar**")); display(lazo)

ret = pd.DataFrame({"retardo de la acción [ms]": [0, 10, 20, 30], "caídas en 600 pasos": [0, 8, 123, 182],
                    "v tronco [m/s]": [1.158, 0.969, 0.555, 0.475]}).set_index("retardo de la acción [ms]")
display(Markdown("**17-37-28 en su entorno de par con la acción retrasada**")); display(ret)
""")

md(r"""
**Lectura.** Copiar la marcha da el **sentido de avance y la forma del ciclo**, no el equilibrio. Por eso la copia
es solo el punto de partida del fine-tune: en las primeras iteraciones los episodios duran ~0.4 s, y PPO aprende el
equilibrio con el servo de posición conservando la marcha hacia adelante (hallazgo 4).
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Hallazgo 4. Resultado: 20-50-08 camina hacia adelante con G(s)

Fine-tune de 100 M pasos desde 17-37-28 con la capa de salida copiada (L = 2), el rango ampliado,
`rootvel_w_exp` 4 y `init_std` 0.15. Evaluación con `eval_rr.py` (32 entornos × 1000 pasos, política determinista).
""")

code(r"""
filas = {}
for t, (run, nombre, _) in AGENTES.items():
    e = eval_json(run)
    filas[nombre] = {"caídas": e["falls"], "v [m/s]": e["speed_mean"], "v / referencia": e["speed_mean"] / e["speed_ref"],
                     "RMS rodilla+tobillo [°]": e["rms_deg_mean"], "altura tronco [m]": e["z_mean"],
                     "toques/s FR, FL, BR, BL": ", ".join(f"{v:.2f}" for v in e["touchdowns_per_s"].values())}
display(pd.DataFrame(filas).T)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.2))
for t in ("t0643", "t0821", "t2050"):
    run, nombre, col = AGENTES[t]
    h = pd.read_csv(DATOS / f"wandb_{run[-8:]}.csv")
    h = h[h["Mean Episode Length"].notna()]
    axs[0].plot(h["_step"] / 1e6, h["Mean Episode Length"], color=col, label=nombre)
    axs[1].plot(h["_step"] / 1e6, h["Mean Episode Return"], color=col, label=nombre)
axs[0].set(title="Longitud media de episodio [pasos]", xlabel="pasos de entorno [M]")
axs[1].set(title="Retorno medio por episodio", xlabel="pasos de entorno [M]")
axs[0].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
**Lectura.**

- 20-50-08: **1.125 m/s (80 % de la referencia), 0 caídas, RMS 8.3°**, al nivel de 17-37-28 (1.156 m/s, 9.6°), con
  control por posición a través de la G(s) del motor real. Cada manivela sigue la salida de G(s) con 1.3–4.5° RMS
  (`energia_rr.ipynb`, sección 1).
- Las tres corridas arrancan con episodios cortos (el cambio de control por par a control por posición las
  desestabiliza, hallazgo 3) y aprenden a no caerse en 10–15 M pasos; 20-50-08 tarda un poco más, pero conserva la
  marcha hacia adelante. Las otras dos se estabilizan en la marcha hacia atrás.
- El retorno final es parecido en las tres: **el retorno no distingue las marchas buenas de las malas** (solo el
  término de velocidad cambia). Hay que juzgar con `eval_rr.py`.
- Queda el rebote de la pata trasera: BR toca el suelo 2.4 veces por segundo frente a 1.7 en las demás.
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Hallazgo 5. El amortiguamiento de las manivelas del XML se lleva el 61 % de la potencia

Las articulaciones de las manivelas del XML RR heredan del modelo RRR **1.5 N·m·s/rad de amortiguamiento y 0.2 N·m
de fricción** (clase `senecabot`, `make_rr_xml.py`). No es un parámetro medido: en el MyActuator real esa fricción ya
está dentro de la G(s) identificada y de las pérdidas en vacío de su curva. El análisis de motores usa por eso el par
en la salida del motor, τ_salida = τ_actuador − (b·ω + f·sign ω).
""")

code(r"""
def balance(o):
    al = o["alive"]
    P_sim = (o["tau_sim"] * o["omega"]).sum(-1)[al].mean()
    P_out = (o["tau"] * o["omega"]).sum(-1)[al].mean()
    wk = np.gradient(o["q"].astype(float), o["dt"], axis=0)
    P_pas = (np.array([1.5, 0.05] * 4) * wk ** 2).sum(-1)[al].mean()
    return {"amortiguamiento + fricción de manivelas [W]": P_sim - P_out,
            "rodillas y tobillos pasivos [W]": P_pas,
            "resto (cuerpo, contactos) [W]": P_out - P_pas,
            "total en las manivelas, τ_actuador [W]": P_sim}
bal = pd.DataFrame({"20-50-08 (G(s))": balance(o_nom), "17-37-28 (par)": balance(o_base)})
display(bal)
fr = bal.loc["amortiguamiento + fricción de manivelas [W]"] / bal.loc["total en las manivelas, τ_actuador [W]"]
display(Markdown(f"Fracción en el amortiguamiento de las manivelas: **{fr.iloc[0]:.0%}** (20-50-08), "
                 f"{fr.iloc[1]:.0%} (17-37-28)."))

fig, ax = plt.subplots(figsize=(8.5, 1.9))
partes = bal.index[:3]; cols = (C2, C4, C1); left = np.zeros(2)
for p, c in zip(partes, cols):
    v = bal.loc[p].to_numpy()
    ax.barh([0, 1], v, left=left, color=c, height=0.55, label=p.replace(" [W]", ""), edgecolor="white", lw=2)
    for k in range(2):
        if v[k] > 60:
            ax.text(left[k] + v[k] / 2, k, f"{v[k]:.0f} W", ha="center", va="center", color="white", fontsize=8.5)
    left += v
ax.set_yticks([0, 1], bal.columns); ax.invert_yaxis(); ax.set_xlabel("potencia neta media [W]")
ax.grid(axis="y", visible=False); ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Lectura.** Con el modelo tal como está, la política aprende a mover 6 kg venciendo un freno viscoso en cada
manivela (a 300 rpm son 47 N·m solo de amortiguamiento). Eso infla el par RMS de las RR 1 al doble y puede estar
empujando la marcha hacia soluciones raras. **Antes del próximo entrenamiento conviene revisar ese valor** (por
ejemplo, poner en el XML solo la fricción que no está ya en G(s)).
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Hallazgo 6. Ningún motor MyActuator da el par y la velocidad de las RR 1

Requisito por manivela según `geometry_opt` (par de pico ≥ 1.2 · |τ|_p99.9, velocidad ≥ |ω|_p99.9, simétrico
izquierda/derecha), sobre la marcha nominal de 20-50-08, frente a los 36 motores del catálogo. El catálogo se
dibuja con su **par de pico y su velocidad en vacío**: es una cota optimista, porque la velocidad cae con la carga y un
motor solo sirve si queda arriba y a la derecha del requisito.
""")

code(r"""
cat = M._catalogo_crudo()
cat = cat[cat["model"].str.startswith("X")]
con_curva = set(M.motores_con_curva())
h_go = json.loads((DATOS / "lazo_go.json").read_text())
sel0 = pd.DataFrame(h_go[0]["seleccion"]).set_index("joint")

fig, ax = plt.subplots(figsize=(8.5, 4.6))
cc = cat["model"].isin(con_curva)
ax.scatter(cat.loc[~cc, "no_load_speed_rpm"], cat.loc[~cc, "peak_torque_Nm"], s=26, facecolor="none",
           edgecolor=INK2, lw=1, label="motor X (sin curva)")
ax.scatter(cat.loc[cc, "no_load_speed_rpm"], cat.loc[cc, "peak_torque_Nm"], s=26, color=INK2, label="motor X (con curva)")
for (w, t), g in cat.groupby(["no_load_speed_rpm", "peak_torque_Nm"]):   # motores con los mismos datos: una etiqueta
    ax.annotate(" / ".join(g["model"]), (w, t), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK2)
grupos = [(["fr_rr1", "fl_rr1"], "RR 1 delanteras", C1), (["br_rr1", "bl_rr1"], "RR 1 traseras", C1),
          (["fr_rr2", "fl_rr2"], "RR 2 delanteras", C2), (["br_rr2", "bl_rr2"], "RR 2 traseras", C3)]
for js, nombre, col in grupos:
    r = sel0.loc[js[0]]
    mk = "s" if "traseras" in nombre else "o"
    ax.scatter(r["req_speed"], r["req_peak"], s=90, marker=mk, color=col, edgecolor="white", lw=2, zorder=5,
               label=f"requisito {nombre}")
    ax.plot([r["req_speed"], 1e4], [r["req_peak"]] * 2, color=col, lw=0.8, ls=":")
    ax.plot([r["req_speed"]] * 2, [r["req_peak"], 1e4], color=col, lw=0.8, ls=":")
ax.set(xscale="log", yscale="log", xlim=(35, 800), ylim=(2.5, 600), xlabel="velocidad en vacío [rpm]",
       ylabel="par de pico [N·m]", title="Requisito de cada manivela frente al catálogo MyActuator (serie X)")
ax.set_xticks([50, 100, 200, 300, 500], ["50", "100", "200", "300", "500"]); ax.minorticks_off()
ax.set_yticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
ax.legend(loc="upper right", fontsize=7.5, ncol=2)
plt.tight_layout(); plt.show()

d = sel0.loc[["fr_rr1", "fr_rr2", "br_rr1", "br_rr2"], ["req_peak", "req_nominal", "req_speed", "model", "feasible",
                                                      "fuera_envolvente"]]
d.index = ["RR 1 delanteras", "RR 2 delanteras", "RR 1 traseras", "RR 2 traseras"]
display(d.rename(columns={"req_peak": "pico pedido [N·m]", "req_nominal": "nominal pedido [N·m]",
                          "req_speed": "velocidad pedida [rpm]", "model": "motor elegido", "feasible": "factible",
                          "fuera_envolvente": "t fuera de su envolvente"}))
""")

md(r"""
**Lectura.**

- Las RR 2 tienen motores factibles: X6-50-L delante y X8-150 detrás (los dos limitados por el par de pico).
- Las **RR 1 caen en una zona vacía del catálogo**: piden 65–78 N·m y 246–316 rpm. Ni siquiera con la cota
  optimista hay un motor X que tenga a la vez ese par de pico y esa velocidad en vacío; los motores con ≥ 65 N·m
  (X8-150, X10-100, X10-200, X12-320, X15-450) no pasan de 158 rpm en vacío.
- `seleccion.py` elige para las RR 1 el motor que deja menos marcha fuera de su envolvente (X8-25 y X10-40): 6.5–8 %
  de la marcha queda fuera y además pasan su par nominal.
- El problema no es el catálogo sino la velocidad de las manivelas RR 1, que viene de los arcos de 60–120° del
  hallazgo 2. Reducir esa velocidad (recompensa, rango o mecanismo) es la palanca más grande.
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Hallazgo 7. X4-36 no alcanza, y con la masa real de los motores el agente se cae

Dos juegos de motores sobre la **misma marcha nominal** de 20-50-08 (6.05 kg simulados, motores sin masa), pasada
por la envolvente y el modelo eléctrico de cada motor (A0, B0), y la misma política **re-simulada** con los motores
como masas en el torso y el PD saturado a su par de pico (A1, B1), sin reentrenar.
""")

code(r"""
def tabla_motores(o, motors):
    rows = []
    for i, a in enumerate(o["acts"]):
        mot = motors[a] if isinstance(motors, dict) else motors
        r = M.analizar(o["tau"][..., i].astype(float), o["omega"][..., i].astype(float), M.load_motor(mot),
                       o["dt"], o["alive"])
        rows.append(dict(manivela=a, **r))
    return pd.DataFrame(rows).set_index("manivela")

def caidas(o):
    return int((~o["alive"][-1]).sum()), float(o["alive"].sum(0).mean() * o["dt"])

o_x, o_B1 = load("rollout_tf_x436.npz"), load(h_go[1]["rollout"])
mot_B = dict(zip(sel0.index, sel0["model"]))
A0, B0 = tabla_motores(o_nom, "X4-36-L"), tabla_motores(o_nom, mot_B)
v, m = velocidad(o_nom), o_nom["total_mass"]
comp = {}
for nombre, d, o_r in [("A: 8 × X4-36-L", A0, o_x), ("B: geometry_opt", B0, o_B1)]:
    mm = sum(M.load_motor(x).mass for x in d["motor"])
    cae, tv = caidas(o_r)
    Pel = d["P_el_noregen"].sum()
    comp[nombre] = {"masa de los 8 motores [kg]": mm, "masa del robot con motores [kg]": m + mm,
                    "peor τ RMS / nominal": d["rms_over_nominal"].max(), "peor |τ| máx / pico": d["peak_util"].max(),
                    "peor t fuera de envolvente": d["frac_over_speed"].max(),
                    "P eléctrica (marcha nominal) [W]": Pel, "  de ella, cobre [W]": d["P_cu"].sum(),
                    "COT eléctrico": Pel / (m * G * v), "Wh/km": Pel / v * 1000 / 3600,
                    "re-simulado: entornos caídos (de 32)": cae, "re-simulado: t vivo medio [s]": tv}
display(pd.DataFrame(comp))
""")

code(r"""
fig, axs = plt.subplots(1, 3, figsize=(13, 3.3))
x = np.arange(8); wb = 0.38
for k, (d, n, col) in enumerate([(A0, "A: 8 × X4-36-L", C1), (B0, "B: geometry_opt", C2)]):
    for ax, c in zip(axs, ["peak_util", "rms_over_nominal", "frac_over_speed"]):
        ax.bar(x + (k - 0.5) * wb, d[c], wb * 0.9, color=col, label=n)
for ax, tit in zip(axs, ["|τ| máx / par de pico", "τ RMS / par nominal (térmico)", "t fuera de la envolvente"]):
    if "fuera" not in tit:
        ax.axhline(1, color=INK, lw=1, ls="--")
    ax.set_xticks(x, ACTS, rotation=45); ax.set_title(tit); ax.grid(axis="x", visible=False)
axs[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Lectura.**

- **X4-36-L (A):** las RR 1 y las RR 2 traseras pasan su par nominal (hasta 1.55 veces), se exceden del par de pico
  hasta el 8 % del tiempo y hasta el 32 % de la marcha queda fuera de su envolvente. En las RR 1 la velocidad pedida
  es 1.8–2.8 veces su velocidad en vacío (111 rpm).
- **`geometry_opt` (B):** mejora todo, pero no resuelve las RR 1 (hallazgo 6), y los motores pesan 7.9 kg: el robot
  pasa de 6 a 14 kg.
- **Re-simulados, los dos se caen en los 32 entornos** (en 0.9 s con X4-36, en 0.35 s con B). El agente se entrenó
  con motores sin masa y hasta 120 N·m. El lazo de selección de `geometry_opt` no se puede cerrar sin **reentrenar
  con la masa de los motores**.
- Si los motores pudieran dar la marcha, B consumiría menos (794 frente a 914 W): los motores grandes tienen menos
  pérdidas de cobre por N·m².
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Hallazgo 8. La marcha es muy cara

Costo de transporte COT = P / (m · g · v), con la masa simulada (6.05 kg) y la velocidad media del tronco.
COT mecánico: trabajo positivo en la salida de los motores (ya sin el amortiguamiento del XML). COT eléctrico: con
las curvas de cada escenario, sin regeneración.
""")

code(r"""
Pm = np.maximum(o_nom["tau"] * o_nom["omega"], 0).sum(-1)[o_nom["alive"]].mean()
cot = pd.DataFrame({"P [W]": [Pm, A0["P_el_noregen"].sum(), B0["P_el_noregen"].sum()]},
                   index=["mecánica positiva (salida de los motores)", "eléctrica, A: X4-36-L", "eléctrica, B: geometry_opt"])
cot["COT"] = cot["P [W]"] / (m * G * v)
display(Markdown(f"Marcha nominal de 20-50-08: m = {m:.2f} kg, v = {v:.3f} m/s.")); display(cot)
""")

md(r"""
**Lectura.** Un COT mecánico de ~7 es un orden de magnitud mayor que el de un cuadrúpedo eficiente (0.2–1). Mover
manivelas RR 1 a 250–316 rpm en arcos de 60–120° para dar un paso de rodilla mucho menor gasta potencia que no va al
avance. Es el mismo problema que el de la velocidad del hallazgo 6, visto desde la energía.

## Próximos pasos (en orden de impacto esperado)

1. **Penalizar la velocidad o la potencia de las manivelas** en la recompensa, o acotar su rango. Ahora la capa de
   salida copiada evita la marcha hacia atrás, así que restringir la marcha ya no la empuja a retroceder.
2. **Revisar el amortiguamiento de las manivelas del XML** (`make_rr_xml.py`, hallazgo 5).
3. **Reentrenar con la masa de los motores** en el torso para cerrar el lazo de selección de `geometry_opt`
   (hallazgo 7).
4. Si las RR 1 siguen pidiendo más de 200 rpm, **rediseñar el mecanismo RR 1** para que la rodilla gire más por grado
   de manivela (`geometry_opt/linkage.py`).
5. Juzgar las corridas con `eval_rr.py` (velocidad, caídas), no con el retorno de entrenamiento (hallazgo 4).
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, NB)
    print("escrito", NB)


if __name__ == "__main__":
    main()
