"""
Genera requerimientos_agente_apar.ipynb: requerimientos de los motores de la pata RR con mecanismo A par estimados
SIN política entrenada (comparar.py: marcha de 20-50-08 con las velocidades x0.5) frente a los de la marcha del
agente entrenado en A par a 0.70 m/s (agente_apar.py: 2026-11-20/02-59-27).

    python analisis/mecanismos_rr/build_requerimientos_agente.py [--execute]       # desde simulacion/

Necesita datos/resultados_A_par_v0.5.json (comparar.py), datos/resultados_A_par_agente_*.json (agente_apar.py) y
las marchas analisis/dimensionamiento_rr/results/gait_*.npz. Solo CPU (~5 min al ejecutar).
"""
import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB = HERE / "requerimientos_agente_apar.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Pata RR "A par": requerimientos de motores sin y con el agente entrenado

La comparación de mecanismos (`comparacion_mecanismos.ipynb`) concluyó que, con la marcha a la mitad de velocidad,
el mecanismo **A par** podía llevar **8 × X4-36-L (6.8 kg)**. Ese número se calculó **sin un agente lento**. Ahora
hay un agente entrenado en A par a 0.70 m/s, así que se rehace la selección con su marcha.

| | Estimación inicial | Con el agente entrenado |
|---|---|---|
| Marcha | 20-50-08 (fresh-salad-25): mecanismo A actual, 1.13 m/s | 02-59-27 (upbeat-elevator-34): mecanismo A par, 0.66 m/s, referencia de apoyo largo |
| Cómo se llega a 0.5× | mismos pares de rodilla y tobillo, **velocidades × 0.5** | marcha real del agente a media velocidad |
| Modelo de la dinámica inversa | `senecabot_loco_rr.xml` | `senecabot_loco_rr_apar.xml` |
| Script | `comparar.py --speeds 1 0.5` | `agente_apar.py` |

En los dos casos el procedimiento es el mismo (`mecanismos.run`): dinámica inversa sobre la marcha grabada (cinemática
fija), tibia y metatarso como tubos de PLA, barras sin masa propia (su masa va al torso), motores como masas puntuales
en el torso y **lazo masa ↔ selección**. El motor elegido es el más liviano del catálogo vigente con curva que cumple
pico ≥ 1.2 |τ|máx, nominal ≥ 1.2 τ_RMS y deja ≤ 1 % de la marcha fuera de su envolvente par–velocidad.

Dos variantes de la demanda con el agente:

- **diseño**: el par y la velocidad de rodilla y tobillo llevados a las manivelas por el Jacobiano de A par en su
  rama de diseño (igual que la estimación inicial);
- **simulada**: las manivelas tal como las mueve la política en la simulación.

Como apoyo se incluye también el agente A par entrenado con la referencia solo **estirada** ×2 (02-12-39,
driven-dream-33), para separar el efecto de la referencia del de la política.
""")

code(r"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from IPython.display import display, Markdown

HERE = Path.cwd().resolve()                   # abrir desde simulacion/analisis/mecanismos_rr/
sys.path.insert(0, str(HERE))
import mecanismos as K
import agente_apar as AA
M, D = K.M, K.D
DATOS, RPM, ACTS = K.DATOS, M.RPM, K.ACTS
XML_A_ACTUAL, XML_A_PAR = Path(D.XML), AA.XML_APAR

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8.5})
pd.options.display.float_format = "{:.3g}".format

def cargar(nombre):
    r = json.loads((DATOS / f"resultados_{nombre}.json").read_text())
    d = np.load(DATOS / f"demanda_{nombre}.npz")
    r["tau"], r["om"] = d["tau"].astype(float), d["om"].astype(float)
    r["sel"] = pd.DataFrame(r["sel"]).set_index("actuador")
    r["energia"] = pd.DataFrame(r["energia"]).set_index("actuador")
    r["hist"] = pd.DataFrame(r["hist"])
    return r

CASOS = {   # clave: (archivo de resultados, etiqueta corta, color)
    "inicial": ("A_par_v0.5", "Inicial: 20-50-08, vel. ×0.5", INK2),
    "agente": ("A_par_agente_11-20_02-59-27_diseno", "Agente 02-59-27 (diseño)", C1),
    "estirada": ("A_par_agente_11-20_02-12-39_diseno", "Agente 02-12-39, ref. estirada (diseño)", C4),
    "simulada": ("A_par_agente_11-20_02-59-27_simulada", "Agente 02-59-27 (manivelas simuladas)", C2),
}
R = {k: cargar(f) for k, (f, _, _) in CASOS.items()}
ETQ = {k: v[1] for k, v in CASOS.items()}
COL = {k: v[2] for k, v in CASOS.items()}
GRUPO = {"fr_a1": "delantera, RR 1", "fr_a2": "delantera, RR 2", "br_a1": "trasera, RR 1", "br_a2": "trasera, RR 2"}
X436 = K.motor("X4-36-L")
print(f"X4-36-L: {X436.mass} kg, pico {X436.peak} N·m, nominal {X436.nominal} N·m, {X436.no_load_rpm:.0f} rpm en vacío")
""")

md(r"""
## 1. Las marchas

Velocidad del tronco y tamaño de cada marcha grabada (entornos sin caídas, sin los primeros 50 pasos).
""")

code(r"""
GAITS = {"inicial": ("gait_20-50-08.npz", XML_A_ACTUAL, 0.5),
         "agente": ("gait_apar_11-20_02-59-27.npz", XML_A_PAR, 1.0),
         "estirada": ("gait_apar_11-20_02-12-39.npz", XML_A_PAR, 1.0)}
G = {k: dict(np.load(D.OUT / f, allow_pickle=True)) for k, (f, _, _) in GAITS.items()}
display(pd.DataFrame({ETQ[k]: {"velocidad [m/s]": float(G[k]["speed"]) * s, "entornos": int(G[k]["n_envs"]),
                               "pasos por entorno": int(G[k]["n_per_env"]), "masa entrenada [kg]": float(G[k]["mass_trained"])}
                      for k, (_, _, s) in GAITS.items()}).T)
""")

md(r"""
## 2. Misma masa: la configuración 8 × X4-36-L (6.8 kg)

Para comparar las demandas sin el efecto del lazo de masas, se calcula la demanda de cada marcha con los ocho
motores X4-36-L montados (la configuración que daba la estimación inicial). Columnas: par máximo, percentil 99.9 y
RMS de la manivela, velocidad máxima y percentil 99, y la fracción de la marcha fuera de la envolvente par–velocidad
del X4-36-L (se admite 1 %). "cumple" aplica los tres criterios de la selección.
""")

code(r"""
masa_x436 = {a: X436.mass for a in ACTS}
arch = K.ArchA("A_par", "", D.OUT / "mecanismo" / "linkage_combo_5_10.csv")

def demanda_misma_masa(k):
    _, xml, speed = GAITS[k]
    D.XML = xml
    m = K.build_model(arch, masa_x436)
    theta = D.plane_angles(G[k], mujoco.MjModel.from_xml_path(str(xml)))
    ID = D.inverse(m, G[k], K.STRIDE)
    tau, om, ok, _ = K.demand(arch, ID, theta)
    D.XML = XML_A_ACTUAL
    # las muestras de la marcha van en orden [paso, entorno]: el entorno 0 son las filas idx % n_envs == 0
    e0 = (ID["idx"] % int(G[k]["n_envs"]) == 0) & ok
    t0 = ID["idx"][e0] // int(G[k]["n_envs"]) * float(G[k]["dt"]) / speed
    return dict(tau=tau[ok], om=om[ok] * speed, masa=float(m.body_subtreemass[0]), t0=t0, om0=om[e0] * speed)

X = {k: demanda_misma_masa(k) for k in GAITS}

def tabla_x436(k):
    t, w = X[k]["tau"], X[k]["om"]
    filas = {}
    for act in GRUPO:
        i = ACTS.index(act); a = np.abs(t[:, i]); r = np.abs(w[:, i]) / RPM
        fuera = K.fuera_envolvente(t[:, i], w[:, i], X436)
        pk, nom = 1.2 * a.max() <= X436.peak, 1.2 * np.sqrt(np.mean(a ** 2)) <= X436.nominal
        filas[GRUPO[act]] = {"|τ| máx": a.max(), "|τ| p99.9": np.percentile(a, 99.9), "τ RMS": np.sqrt(np.mean(a ** 2)),
                             "rpm máx": r.max(), "rpm p99": np.percentile(r, 99), "fuera env. [%]": 100 * fuera,
                             "pico": "ok" if pk else "NO", "nominal": "ok" if nom else "NO",
                             "cumple": "sí" if (pk and nom and fuera <= K.MAX_OVER) else "no"}
    return pd.DataFrame(filas).T

for k in GAITS:
    display(Markdown(f"**{ETQ[k]}** — masa {X[k]['masa']:.2f} kg"))
    display(tabla_x436(k))
""")

md(r"""
### Puntos de operación sobre la envolvente del X4-36-L

Cada punto es una muestra (|ω|, |τ|) de la manivela; azul: cuadrante motor, naranja: frenado. Negro: envolvente
par–velocidad del X4-36-L; discontinua: par de pico; punteada: nominal; gris: 1.2 × par de pico admisible
(pico / 1.2). Fila superior: estimación inicial; inferior: agente entrenado (misma masa, 6.8 kg).
""")

code(r"""
def envolvente(ax, t, w, titulo, n=3000, seed=0):
    rs = np.random.default_rng(seed)
    idx = rs.choice(len(t), min(n, len(t)), replace=False); t, w = t[idx], w[idx]
    mo = t * w > 0
    ax.scatter(np.abs(w[mo]) / RPM, np.abs(t[mo]), s=4, color=C1, alpha=0.35, lw=0)
    ax.scatter(np.abs(w[~mo]) / RPM, np.abs(t[~mo]), s=4, color=C2, alpha=0.35, lw=0)
    tt = np.linspace(0, X436.peak, 50)
    ax.plot(X436.omega_max(tt) / RPM, tt, color=INK, lw=1.3)
    ax.axhline(X436.peak, color=INK, lw=1, ls="--"); ax.axhline(X436.nominal, color=INK2, lw=1, ls=":")
    ax.axhline(X436.peak / 1.2, color="#9a9994", lw=0.9)
    ax.set(title=titulo, xlabel="|ω| [rpm]", ylabel="|τ| [N·m]", xlim=(0, 200), ylim=(0, 34))

fig, axs = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True, sharey=True)
for fila, k in enumerate(("inicial", "agente")):
    for ax, act in zip(axs[fila], GRUPO):
        i = ACTS.index(act)
        envolvente(ax, X[k]["tau"][:, i], X[k]["om"][:, i], f"{ETQ[k]}\n{GRUPO[act]}")
plt.tight_layout(); plt.show()
""")

md(r"""
### Velocidad de las manivelas: distribución y un tramo de la marcha

Arriba, la fracción de la marcha por encima de cada velocidad (la línea vertical es la velocidad en vacío del
X4-36-L). Abajo, la velocidad de cada manivela durante 3 s de un mismo entorno (una muestra cada 0.02 s); en la
estimación inicial el tiempo se estira ×2 (es la marcha de 1.13 m/s recorrida a la mitad de velocidad).
""")

code(r"""
fig, axs = plt.subplots(2, 4, figsize=(15, 6))
for ax, act in zip(axs[0], GRUPO):
    i = ACTS.index(act)
    for k in GAITS:
        r = np.sort(np.abs(X[k]["om"][:, i]) / RPM)
        ax.plot(r, 1 - np.arange(len(r)) / len(r), color=COL[k], label=ETQ[k])
    ax.axvline(X436.no_load_rpm, color=INK, lw=1, ls="--")
    ax.set(yscale="log", ylim=(1e-3, 1), xlim=(0, 200), title=GRUPO[act], xlabel="|ω| [rpm]",
           ylabel="fracción de la marcha por encima")
axs[0, 0].legend(loc="lower left")
for ax, act in zip(axs[1], GRUPO):
    i = ACTS.index(act)
    for k in ("inicial", "agente"):
        t0 = X[k]["t0"] - X[k]["t0"][0]
        sel = t0 <= 3.0
        ax.plot(t0[sel], X[k]["om0"][sel, i] / RPM, color=COL[k], lw=1.2, label=ETQ[k])
    for s in (1, -1):
        ax.axhline(s * X436.no_load_rpm, color=INK, lw=1, ls="--")
    ax.set(title=GRUPO[act], xlabel="t [s]", ylabel="ω [rpm]", xlim=(0, 3))
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Lazo masa ↔ selección

La selección final de cada caso, cuando el lazo converge (la masa de los motores cambia ≤ 1 % y la selección no
cambia). "req." = lo que pide la marcha con el factor 1.2; "fuera" = fracción fuera de la envolvente del motor
elegido.
""")

code(r"""
def tabla_sel(k):
    s = R[k]["sel"].loc[list(GRUPO)]
    return pd.DataFrame({"motor": s["model"], "masa [kg]": s["mass"].astype(float),
                         "pico req. [N·m]": s["req_peak"].astype(float), "pico motor": s["peak"].astype(float),
                         "nominal req. [N·m]": s["req_nominal"].astype(float), "nominal motor": s["nominal"].astype(float),
                         "rpm req.": s["req_rpm"].astype(float), "rpm vacío motor": s["no_load_rpm"].astype(float),
                         "fuera [%]": 100 * s["fuera"].astype(float), "cumple": s["feasible"].map({True: "sí", False: "no"})
                         }).rename(index=GRUPO)

for k in CASOS:
    t = R[k]["totales"]
    display(Markdown(f"**{ETQ[k]}** — masa final **{t['masa_kg']:.2f} kg** (motores {t['masa_motores']:.2f} kg), "
                     f"{'convergió' if t['convergio'] else 'no convergió'}"))
    display(tabla_sel(k))
""")

md(r"""
### Cómo evoluciona la masa en el lazo

Masa del robot en cada iteración (motores del paso anterior montados). En la estimación inicial el lazo se
estabiliza en la primera selección; con el agente, cada motor más pesado sube el par y empuja al siguiente.
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 3.6))
for k in CASOS:
    h = R[k]["hist"]
    x = list(h["iter"]) + [int(h["iter"].iloc[-1]) + 1]
    y = list(h["masa_kg"]) + [float(h["masa_siguiente_kg"].iloc[-1])]
    ax.plot(x, y, "o-", color=COL[k], label=ETQ[k], ms=4)
ax.axhline(6.05, color=INK2, lw=1, ls=":")
ax.text(4.95, 5.7, "masa del modelo entrenado (6.05 kg)", color=INK2, fontsize=8, ha="right", va="top")
ax.set(xlabel="iteración del lazo", ylabel="masa del robot [kg]")
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5)); plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Energía

Con las curvas de los motores elegidos y la masa final de cada caso. COT = P / (m g v); eléctrica sin regeneración.
""")

code(r"""
cols = {"masa_kg": "masa [kg]", "v_m_s": "v [m/s]", "P_mec_pos_W": "P mec. + [W]", "P_cobre_W": "P cobre [W]",
        "P_vacio_W": "P vacío [W]", "P_el_W": "P eléctrica [W]", "Wh_km": "Wh/km", "COT_el": "COT eléctrico"}
display(pd.DataFrame({ETQ[k]: {v: R[k]["totales"][c] for c, v in cols.items()} for k in CASOS}).T)
""")

md(r"""
## 5. Las manivelas como las mueve la política

La variante "diseño" supone que cada manivela sigue la rama de diseño del mecanismo, la que da rodilla y tobillo con
el menor recorrido. La política no está obligada a eso: con control por posición puede llevar las manivelas por arcos
mayores o por la otra rama. Velocidad de cada manivela en la variante simulada frente a la de diseño, misma marcha.
""")

code(r"""
fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
for ax, act in zip(axs, GRUPO):
    i = ACTS.index(act)
    for k in ("agente", "simulada"):
        r = np.sort(np.abs(R[k]["om"][:, i]) / RPM)
        ax.plot(r, 1 - np.arange(len(r)) / len(r), color=COL[k], label=ETQ[k])
    ax.axvline(X436.no_load_rpm, color=INK, lw=1, ls="--")
    ax.set(yscale="log", ylim=(1e-3, 1), title=GRUPO[act], xlabel="|ω| [rpm]", ylabel="fracción por encima")
axs[0].legend(loc="lower left"); plt.tight_layout(); plt.show()
display(pd.DataFrame({GRUPO[a]: {"rpm máx diseño": np.abs(R["agente"]["om"][:, ACTS.index(a)]).max() / RPM,
                                 "rpm máx simulada": np.abs(R["simulada"]["om"][:, ACTS.index(a)]).max() / RPM,
                                 "|τ| máx diseño": np.abs(R["agente"]["tau"][:, ACTS.index(a)]).max(),
                                 "|τ| máx simulada": np.abs(R["simulada"]["tau"][:, ACTS.index(a)]).max()}
                      for a in GRUPO}).T)
""")

md(r"""
## 6. Conclusiones

CONCLUSIONES
""")

CONCLUSIONES = r"""1. **La estimación inicial era optimista.** Con la marcha real del agente a media velocidad ya no alcanzan
   8 × X4-36-L: con esa masa (6.8 kg) las manivelas RR 2 delantera y trasera giran hasta 130 y 147 rpm, por encima de
   los 111 rpm en vacío del X4-36-L, ~2 % de la marcha fuera de su envolvente (se admite 1 %). Escalar las
   velocidades de una marcha rápida por 0.5 no representa cómo camina un agente lento: las RR 2 dan un pico de
   ~125–145 rpm una vez por ciclo, en el balanceo, y oscilan a ~3–4 Hz durante todo el ciclo (sección 2, trazas).
2. **El limitante es la velocidad, no el par.** A 6.8 kg el par nominal sobra en todas las manivelas y el pico solo
   lo excede la RR 2 delantera por un impacto aislado (su percentil 99.9 queda muy por debajo).
3. **El lazo de masas amplifica el problema.** Al no servir el X4-36-L, el lazo elige motores más rápidos y pesados
   (X6-50-L, X8-150); con más masa sube el par y el lazo converge a ~12 kg en vez de 6.8 kg.
4. **No es por la referencia de apoyo largo.** El agente de la referencia solo estirada (02-12-39) pide aún más
   velocidad (RR 2 hasta 188 rpm) y converge a 11.2 kg sin un motor que cumpla para la RR 2 delantera.
5. **La política no usa la rama de diseño.** Con las manivelas como las mueve la simulación ningún motor del
   catálogo cumple (RR 1 delantera hasta ~400 rpm y al límite de 120 N·m del XML).

**Siguiente paso:** un fine-tune que penalice la velocidad de las manivelas y las mantenga en la rama de diseño
del mecanismo (o una referencia con el balanceo un poco más lento, `--swing-scale` 1.4–1.5), y rehacer esta
selección con la marcha resultante."""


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
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, NB)
    print("escrito", NB)


if __name__ == "__main__":
    main()
