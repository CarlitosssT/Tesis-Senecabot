"""
Genera energia_rr.ipynb (celdas markdown + código). Los datos los produce preparar_datos.py (GPU).

    python analisis/energia_rr/build_notebook.py [--execute]

--execute lo ejecuta en el kernel `python3` del .venv (necesita nbclient) y guarda las salidas en el .ipynb.
Las conclusiones (última celda) están en CONCLUSIONES, al final de este archivo.
"""
import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB = HERE / "energia_rr.ipynb"

AGENT_TF = "2026-11-11/RUN_TF"          # se reemplaza en main() por --agent_dir
AGENT_TF_FAIL = "2026-11-11/06-43-54"   # primera corrida (cabeza en cero, rootvel_w_exp 20): camina hacia atrás
AGENT_TF_FAIL2 = "2026-11-11/08-21-19"  # segunda (cabeza en cero, rootvel_w_exp 4): igual
AGENT_BASE = "2026-11-04/17-37-28"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Pata RR con la función de transferencia del MyActuator: entrenamiento, par y energía

Este notebook reúne los resultados del **fine-tune del agente RR elegido con control por posición a través de la
función de transferencia identificada en el MyActuator real**, y el **análisis de par y consumo energético** del
agente resultante con las **curvas características** de los motores MyActuator.

| | |
|---|---|
| Agente de partida | `trained_agents_rr/2026-11-04/17-37-28` (control por **par**, 1.156 m/s, 0 caídas) |
| Agente nuevo | `trained_agents_rr/AGENT_TF` (control por **posición**: G(s) + PD) |
| Referencia | `trajectory_adapted_rr_1p40.npz` (1.40 m/s) |
| Función de transferencia | G(s) = 1.013 / (0.0146 s + 1) · e^(−0.0053 s), modo 0x400 (`hardware/myactuator_esp32/sysid/tf_por_modo.json`) |
| Motores | catálogo `catalogo_myactuator/` (curvas en `curvas/`) |

**Contenido**

1. Entrenamiento y evaluación del agente con G(s).
2. Modelo eléctrico de los motores a partir de sus curvas características.
3. Demanda de par y velocidad de las 8 manivelas.
4. Escenario A: los 8 motores son **X4-36**.
5. Escenario B: motores elegidos con **`geometry_opt`** sobre la marcha, verificados en lazo cerrado con la
   simulación, y su análisis con sus propias curvas.
6. Comparación y conclusiones.

**Cómo se generan los datos.** `preparar_datos.py` (GPU, MJWarp) corre los rollouts y el lazo de selección y deja
todo en `datos/`; este notebook solo lee esos archivos (se puede re-ejecutar sin GPU). Código del análisis:
`motores.py` (modelo eléctrico), `rollout.py` (rollout con motores en el modelo), `seleccion.py` (lazo con
`geometry_opt`). Para regenerar: `python analisis/energia_rr/preparar_datos.py --agent <pkl> --force` desde
`simulacion/`, y luego `python analisis/energia_rr/build_notebook.py --execute`.
""".replace("AGENT_TF", AGENT_TF))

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
AGENT_TF = "AGENT_TF_ID"
AGENT_TF_FAIL = "AGENT_TF_FAIL_ID"
AGENT_TF_FAIL2 = "AGENT_TF_FAIL2_ID"
AGENT_BASE = "AGENT_BASE_ID"
RPM = M.RPM
G = 9.81

# paleta categórica validada (skill dataviz, modo claro); el texto va en tinta neutra
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8.5,
})
pd.options.display.float_format = "{:.3g}".format


def load(name):
    d = np.load(DATOS / name, allow_pickle=True)
    o = {k: d[k] for k in d.files}
    for k in ("dt", "total_mass"):
        o[k] = float(o[k])
    return M.par_salida(o)          # o["tau"] = par en la salida del motor; o["tau_sim"] = actuator_force


def velocidad(o):
    return float(np.nanmean(np.where(o["alive"], o["vx"], np.nan)))


def tabla_motores(o, motors, beta=0.0):
    # métricas por manivela (motores.analizar) con el motor de cada una
    rows = []
    for i, a in enumerate(o["acts"]):
        mot = motors[a] if isinstance(motors, dict) else motors
        r = M.analizar(o["tau"][..., i].astype(float), o["omega"][..., i].astype(float), M.load_motor(mot),
                       o["dt"], o["alive"], beta)
        rows.append(dict(manivela=a, **r))
    return pd.DataFrame(rows).set_index("manivela")


def totales(o, df, nombre):
    v, m = velocidad(o), o["total_mass"]
    P, Pr, Pm = df["P_el_noregen"].sum(), df["P_el_regen"].sum(), df["P_mech_pos"].sum()
    return dict(escenario=nombre, masa_kg=m, v_m_s=v, P_mec_pos_W=Pm, P_cobre_W=df["P_cu"].sum(),
                P_vacio_W=df["P_noload"].sum(), P_el_sin_regen_W=P, P_el_con_regen_W=Pr,
                COT_mec=Pm / (m * G * v), COT_el=P / (m * G * v), Wh_por_km=P / v * 1000 / 3600)


def resumen_rollout(o):
    al = o["alive"]
    err = np.where(al[..., None], o["q"] - o["ref"], np.nan)
    first = o["absorbing"] & np.vstack([np.ones((1, al.shape[1]), bool), al[:-1]])
    return dict(caidas=int(first.sum()), entornos_caidos=int((~al[-1]).sum()),
                t_vivo_medio_s=float(al.sum(0).mean() * o["dt"]), v_m_s=velocidad(o), v_ref=float(np.mean(o["ref_vx"])),
                z_tronco_m=float(np.nanmean(np.where(al, o["z"], np.nan))),
                rms_rodilla_tobillo_deg=float(np.degrees(np.sqrt(np.nanmean(err ** 2)))), masa_kg=o["total_mass"],
                frac_par_saturado=float(np.mean(np.abs(o["tau_sim"][al]) >= 0.999 * o["ctrlrange"][:, 1])))
""".replace("AGENT_TF_ID", AGENT_TF).replace("AGENT_TF_FAIL_ID", AGENT_TF_FAIL).replace("AGENT_TF_FAIL2_ID", AGENT_TF_FAIL2).replace("AGENT_BASE_ID", AGENT_BASE))

md(r"""
## 1. Entrenamiento y evaluación del agente con G(s)

**Qué cambia respecto al agente de partida.** El agente 17-37-28 comandaba directamente el **par** de las 8
manivelas. El nuevo comanda el **ángulo** de cada manivela (`TFPDControl`, en el fork):

1. acción a ∈ [−1, 1] → ángulo comandado = centro + a · semirrango (rango por manivela, ver abajo);
2. el comando pasa por la G(s) del MyActuator (retardo de 5.3 ms con interpolación + primer orden exacto, τ =
   14.6 ms, K = 1.013 sobre el desplazamiento desde el centro), a la frecuencia de simulación (500 Hz);
3. un PD rígido (kp 3200 N·m/rad, kd 25 N·m·s/rad), saturado al par de la `ctrlrange` del XML, hace que la manivela
   siga el ángulo filtrado.

Se reutilizan las capas ocultas, el crítico y la normalización de 17-37-28; la capa de salida del actor (que
producía pares) no sirve y hay que rehacerla. Hicieron falta tres intentos:

| Corrida | Capa de salida | Rango de acción | `rootvel_w_exp` | Resultado |
|---|---|---|---|---|
| 06-43-54 | en cero (pose central) | centro ± 1.5× semirrango de la referencia | 20 | 0 caídas, RMS 5.4°, **−0.34 m/s** |
| 08-21-19 | en cero | ídem | 4 | igual: **−0.34 m/s** |
| AGENT_TF_SHORT | **ajustada a la marcha de 17-37-28** | **unión de los rangos de 17-37-28 y la referencia** | 4 | ver tabla |

**Por qué caminaban hacia atrás.** Los dos primeros agentes copiaban muy bien los ángulos de rodilla y tobillo, pero
el lazo que describe cada pie respecto al tronco quedaba aplastado y el pie apoyado se movía *hacia adelante*
(+0.25…+0.34 m/s respecto al tronco), empujando el cuerpo hacia atrás; en 17-37-28 el pie apoyado barre hacia atrás
a −0.6 m/s. La referencia no fija el sentido: va a 7× la velocidad sin deslizamiento y su pie solo toca el suelo en
un punto del lazo. El peso de velocidad no era la causa (20 y 4 dan lo mismo).

**La corrección.** (i) La capa de salida se ajusta por mínimos cuadrados (`finetune.actor_head_from_init`) para que
la política inicial comande los ángulos de manivela que produce 17-37-28, adelantados 2 pasos de control (el retardo
de G(s)); R² 0.993–1.0. (ii) Al hacerlo apareció que **17-37-28 mueve las manivelas RR 1 entre 60° y 120°** (la
referencia, 14–16°) sin salirse de la referencia en rodilla: el 34 % de su marcha caía fuera del rango de acción
original, así que el rango pasó a la unión de ambos (+10 %). La política ajustada aún se cae a menudo al inicio
(un servo de posición rígido no equilibra como el control por par de 17-37-28), y PPO aprende el equilibrio.
""")

code(r"""
def eval_json(run):
    p = SENECA / "artifacts/trained_agents_rr" / run / "eval_rr.json"
    return json.loads(p.read_text()) if p.exists() else None

filas = {}
for nombre, run in [("17-37-28 (par)", AGENT_BASE), ("06-43-54 (G(s), cabeza en 0, rootvel 20)", AGENT_TF_FAIL),
                    ("08-21-19 (G(s), cabeza en 0, rootvel 4)", AGENT_TF_FAIL2),
                    (f"{AGENT_TF[-8:]} (G(s), cabeza ajustada)", AGENT_TF)]:
    e = eval_json(run)
    if e is None:
        continue
    filas[nombre] = {"caídas (32×1000 pasos)": e["falls"], "velocidad [m/s]": e["speed_mean"],
                     "velocidad / referencia": e["speed_mean"] / e["speed_ref"], "altura del tronco [m]": e["z_mean"],
                     "RMS rodilla+tobillo [°]": e["rms_deg_mean"],
                     "toques/s (FR, FL, BR, BL)": ", ".join(f"{v:.2f}" for v in e["touchdowns_per_s"].values()),
                     "action rate": e["action_rate"], "action jerk": e["action_jerk"],
                     "aceleración rodillas traseras RMS [rad/s²]": np.mean([e["qacc_rms"]["br_knee"], e["qacc_rms"]["bl_knee"]])}
tab_eval = pd.DataFrame(filas)
display(tab_eval)
""")

code(r"""
# curvas de entrenamiento (wandb, exportadas por preparar_datos.py)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
series = [(f"wandb_{AGENT_TF[-8:]}.csv", f"{AGENT_TF[-8:]} (cabeza ajustada)", C1),
          (f"wandb_{AGENT_TF_FAIL2[-8:]}.csv", f"{AGENT_TF_FAIL2[-8:]} (cabeza en 0, rootvel 4)", C2),
          (f"wandb_{AGENT_TF_FAIL[-8:]}.csv", f"{AGENT_TF_FAIL[-8:]} (cabeza en 0, rootvel 20)", C3)]
for f, lab, col in series:
    if not (DATOS / f).exists():
        continue
    h = pd.read_csv(DATOS / f)
    h = h[h["Mean Episode Length"].notna()]
    axs[0].plot(h["_step"] / 1e6, h["Mean Episode Return"], color=col, label=lab)
    axs[1].plot(h["_step"] / 1e6, h["Mean Episode Length"], color=col, label=lab)
axs[0].set(title="Retorno medio por episodio", xlabel="pasos de entorno [M]")
axs[1].set(title="Longitud media de episodio", xlabel="pasos de entorno [M]")
axs[0].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
El retorno de entrenamiento no distingue por sí solo las corridas buenas de las fallidas: las fallidas obtienen casi
toda la recompensa de imitación de articulaciones y pies y solo pierden el término de velocidad (peso 0.5 de ~3.4). Por eso los
agentes se juzgan con la evaluación (`eval_rr.py`, tabla de arriba), no con estas curvas.

### Seguimiento de la manivela con G(s)

Comando de la red, salida de G(s) calculada fuera de línea con el mismo comando (retenido 10 ms, filtro a 2 ms)
y ángulo real de la manivela en la simulación, para un entorno del rollout nominal. La diferencia entre la salida de
G(s) y la manivela es el error del PD bajo carga.
""")

code(r"""
o_nom = load("rollout_tf_nominal.npz")
cfg = yaml.safe_load((SENECA / "simulation/training/conf_rr_finetune_tf.yaml").read_text())
cp = cfg["finetune"]["experiment"]["env_params"]["control_params"]
center, half = np.deg2rad(cp["action_center_deg"]), np.deg2rad(cp["action_half_range_deg"])
K, tau_tf, Td = cp["tf_gain"], cp["tf_tau"], cp["tf_delay"]

def g_offline(cmd, dt_ctrl, c, sub=5):
    # G(s) a la frecuencia de simulación (dt_ctrl / sub) con el comando retenido durante cada paso de control
    dt = dt_ctrl / sub
    u = np.repeat(cmd, sub)
    d = Td / dt; di = int(d); fr = d - di
    a = np.exp(-dt / tau_tf)
    y = np.empty_like(u); yk = c + K * (u[0] - c)
    for k in range(len(u)):
        ud = (1 - fr) * u[max(k - di, 0)] + fr * u[max(k - di - 1, 0)]
        yk = a * yk + (1 - a) * (c + K * (ud - c))
        y[k] = yk
    return y[sub - 1::sub]

env, T0, N = 0, 200, 120                         # 1.2 s
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
for ax, i in zip(axs, [0, 1]):
    a = o_nom["a"][:, env, i]
    cmd = center[i] + a * half[i]
    y = g_offline(cmd, o_nom["dt"], center[i])
    t = np.arange(N) * o_nom["dt"]
    sl = slice(T0, T0 + N)
    ax.plot(t, np.degrees(cmd[sl]), color=INK2, lw=1.0, ls="--", label="comando de la red")
    ax.plot(t, np.degrees(y[sl]), color=C1, label="salida de G(s)")
    qc = center[i] + np.angle(np.exp(1j * (o_nom["qc"][:, env, i] - center[i])))   # manivela sin vueltas
    ax.plot(t, np.degrees(qc[sl]), color=C2, label="manivela (simulación)")
    ax.set(title=f"{o_nom['acts'][i]}", xlabel="t [s]", ylabel="ángulo [°]")
axs[0].legend()
plt.tight_layout(); plt.show()

err = []
for i in range(8):
    y = np.stack([g_offline(center[i] + o_nom["a"][:, e, i] * half[i], o_nom["dt"], center[i]) for e in range(4)], 1)
    err.append(np.degrees(np.sqrt(np.mean((y - o_nom["qc"][:, :4, i]) ** 2))))
display(pd.DataFrame({"RMS manivela − G(s) [°]": err}, index=o_nom["acts"]).T)
""")

md(r"""
## 2. Modelo eléctrico de los motores a partir de sus curvas características

Las curvas del fabricante (`catalogo_myactuator/curvas/`) dan, para cada punto del ensayo de carga, par y velocidad
de salida, tensión, corriente y potencias de entrada y salida. Con ellas (`motores.py`):

- **Pérdidas.** P_loss = P_in − P_out se ajusta por mínimos cuadrados a **P_loss = P0 + c_cu · τ²**. c_cu · τ² son las
  pérdidas de cobre (I ∝ τ), que valen a cualquier velocidad e incluso con el motor quieto sosteniendo carga. P0
  son las pérdidas en vacío a la velocidad del ensayo (fricción del reductor, hierro, electrónica).
- **Dependencia de P0 con la velocidad.** El ensayo es a velocidad casi constante y no separa la parte que depende
  de la velocidad de la parte fija. Se usa P0(ω) = P0 · (β + (1 − β) · |ω| / ω_ensayo): **β = 0** (caso base) supone
  que todo P0 es fricción proporcional a la velocidad, **β = 1** que es constante incluso en reposo (cota alta).
- **Potencia eléctrica.** P_el = τ·ω + c_cu·τ² + P0(ω). Si P_el < 0 el motor frena y devuelve energía: se
  reporta **sin regeneración** (P_el recortada a 0, la energía de frenado se disipa; caso habitual) y **con
  regeneración** (la energía vuelve al bus).
- **Envolvente par-velocidad** (cuadrante motor): recta desde la velocidad en vacío del catálogo (τ = 0) hasta el
  último punto de la curva (par máximo ensayado), prolongada hasta el par de pico. En frenado solo se exige el par de
  pico. **Límite térmico:** par RMS ≤ par nominal.

Solo 15 de los 36 motores del catálogo tienen curva completa con P_in (las V4 no -L de X4-36, X6-60, X8-32, X8-120,
X12-320, … solo traen la tabla de bloqueo). Para los X4-36 se usa la curva de su versión vigente **X4-36-L** (mismo
reductor 36:1, mismas dimensiones y masa; pico 30 N·m frente a 34 N·m del V4 descontinuado).
""")

code(r"""
fits = []
for m in M.motores_con_curva():
    x = M.load_motor(m)
    fits.append(dict(motor=m, masa_kg=x.mass, pico_Nm=x.peak, nominal_Nm=x.nominal, vacio_rpm=x.no_load_rpm,
                     tension_V=x.voltage, P0_W=x.P0, c_cu_W_por_Nm2=x.c_cu, rpm_ensayo=x.omega_test / RPM,
                     R2_ajuste=x.fit_r2, rpm_al_pico=x.omega_max(x.peak) / RPM))
tab_fits = pd.DataFrame(fits).set_index("motor")
display(tab_fits)
""")

code(r"""
x = M.load_motor("X4-36-L")
cu = x.curve
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
t = np.linspace(0, x.peak, 100)
pl = cu["input_power_W"] - cu["torque_Nm"] * cu["speed_rpm"] * RPM
axs[0].plot(cu["torque_Nm"], pl, "o", ms=4, color=C1, label="curva del fabricante")
axs[0].plot(t, x.P0 + x.c_cu * t ** 2, color=C2, label=f"P0 + c·τ²  (R² {x.fit_r2:.3f})")
axs[0].set(title="X4-36-L: pérdidas", xlabel="par [N·m]", ylabel="P_in − P_out [W]"); axs[0].legend()
axs[1].plot(cu["torque_Nm"], cu["speed_rpm"], "o", ms=4, color=C1, label="curva del fabricante")
axs[1].plot(t, x.omega_max(t) / RPM, color=C2, label="envolvente usada")
axs[1].axvline(x.nominal, color=INK2, lw=1, ls=":"); axs[1].text(x.nominal, 116, " nominal", color=INK2, fontsize=8)
axs[1].axvline(x.peak, color=INK2, lw=1, ls="--"); axs[1].text(x.peak, 116, " pico", color=INK2, fontsize=8, ha="right")
axs[1].set(title="X4-36-L: envolvente par-velocidad (24 V)", xlabel="par [N·m]", ylabel="velocidad [rpm]",
           ylim=(0, 125)); axs[1].legend(loc="lower left")
axs[2].plot(cu["torque_Nm"], cu["efficiency_pct"], "o", ms=4, color=C1, label="curva del fabricante (83 rpm)")
axs[2].plot(t, 100 * x.efficiency_map(t, x.omega_test, 0.0), color=C2, label="modelo a 83 rpm")
axs[2].plot(t, 100 * x.efficiency_map(t, 30 * RPM, 0.0), color=C3, label="modelo a 30 rpm")
axs[2].set(title="X4-36-L: eficiencia", xlabel="par [N·m]", ylabel="η [%]", ylim=(0, 80)); axs[2].legend(loc="lower right")
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Demanda de las 8 manivelas (modelo nominal)

Rollout determinista del agente nuevo en el modelo RR tal como se entrenó: motores **sin masa** (6.05 kg en total) y
par limitado por la `ctrlrange` del XML (120 N·m las RR 1 y las RR 2 traseras, 32 N·m las RR 2 delanteras).
32 entornos × 1000 pasos (10 s), arrancando en cuadros aleatorios de la referencia, muestreo de 100 Hz (paso de
control). A modo de comparación se incluye el agente de partida (17-37-28, control por par) en el mismo modelo.

### 3.1 Par de salida del motor: el amortiguamiento del XML

El XML RR hereda del modelo RRR original un **amortiguamiento de 1.5 N·m·s/rad y una fricción de 0.2 N·m en las
articulaciones de las manivelas** (clase `senecabot`). El par del actuador en la simulación (`actuator_force`) vence
también eso. Con el control por G(s), ese amortiguamiento hace el papel de la fricción interna del motor, que ya
está contenida en la G(s) medida en el motor real y en las pérdidas en vacío P0 de su curva. Si se contara como
carga, la fricción se contaría dos veces. Por eso el análisis usa el **par en la salida del motor**:

τ_salida = τ_actuador − (b · ω + f · sign ω),   b = 1.5 N·m·s/rad, f = 0.2 N·m   (`motores.par_salida`)

La tabla muestra cuánto pesa: **más de la mitad de la potencia mecánica de la marcha se va en ese amortiguamiento**
(a 300 rpm son 47 N·m solo de amortiguamiento). Las rodillas y los tobillos (pasivos) conservan su amortiguamiento
del XML (1.5 y 0.05 N·m·s/rad): eso sí es carga del mecanismo y queda dentro de τ_salida.
""")

code(r"""
o_base = load("rollout_1737_nominal.npz")
display(pd.DataFrame({"G(s) (nuevo)": resumen_rollout(o_nom), "17-37-28 (par)": resumen_rollout(o_base)}))

def balance(o):
    al = o["alive"]
    P_sim = (o["tau_sim"] * o["omega"]).sum(-1)[al].mean()
    P_out = (o["tau"] * o["omega"]).sum(-1)[al].mean()
    wk = np.gradient(o["q"].astype(float), o["dt"], axis=0)
    P_pas = (np.array([1.5, 0.05] * 4) * wk ** 2).sum(-1)[al].mean()
    return {"P neta de las manivelas, τ_actuador [W]": P_sim,
            "disipada en amortiguamiento + fricción de manivelas [W]": P_sim - P_out,
            "P neta en la salida de los motores [W]": P_out,
            "  de ella, en rodillas/tobillos pasivos [W]": P_pas,
            "fracción de la potencia en el amortiguamiento de manivelas": (P_sim - P_out) / P_sim}
display(pd.DataFrame({"G(s) (nuevo)": balance(o_nom), "17-37-28 (par)": balance(o_base)}))
""")

md(r"""
### 3.2 Demanda por manivela (par de salida)
""")

code(r"""
def demanda(o):
    al = o["alive"]
    t, w = o["tau"][al].astype(float), o["omega"][al].astype(float)
    ts = o["tau_sim"][al].astype(float)
    pm = t * w
    return pd.DataFrame({"|τ| p99.9 [N·m]": np.percentile(np.abs(t), 99.9, 0), "|τ| máx [N·m]": np.abs(t).max(0),
                         "τ RMS [N·m]": np.sqrt((t ** 2).mean(0)), "τ_actuador RMS [N·m]": np.sqrt((ts ** 2).mean(0)),
                         "|ω| p50 [rpm]": np.percentile(np.abs(w), 50, 0) / RPM,
                         "|ω| p99 [rpm]": np.percentile(np.abs(w), 99, 0) / RPM,
                         "|ω| p99.9 [rpm]": np.percentile(np.abs(w), 99.9, 0) / RPM,
                         "P mec + [W]": np.maximum(pm, 0).mean(0), "P mec − [W]": np.minimum(pm, 0).mean(0),
                         "tiempo frenando": (pm < 0).mean(0)}, index=o["acts"])
dem_nom = demanda(o_nom)
display(Markdown("**Agente nuevo (G(s))**")); display(dem_nom)
display(Markdown("**17-37-28 (control por par)**")); display(demanda(o_base))
""")

md(r"""
### 3.3 Por qué las manivelas RR 1 giran tan rápido

Las manivelas RR 1 piden 200–300 rpm (p99) aunque la referencia solo las mueve en un arco de 14–16°. La razón es que
**las dos políticas (17-37-28 y la nueva) mueven las manivelas RR 1 en arcos de 60–120°**, con la rodilla todavía
cerca de la referencia: lejos de la pose de referencia el mecanismo RR 1 es poco sensible (mucho giro de manivela
para poco giro de rodilla), y la izquierda y la derecha usan ramas distintas del mecanismo. Es la marcha que
avanza: los dos primeros intentos con G(s), confinados al rango de la referencia, caminaban hacia atrás (sección 1).
""")

code(r"""
# rango de la referencia: centro ± semirrango/1.5 del primer rango de acción de TFPDControl (= extremos de cada
# manivela en trajectory_adapted_rr_1p40.npz, ver el comentario de conf_rr_finetune_tf.yaml)
REF_C = np.array([-4.17, -136.08, -4.17, -136.08, -34.84, -119.29, -34.84, -119.29])
REF_H = np.array([11.9, 58.1, 11.9, 58.1, 10.2, 22.3, 10.2, 22.3]) / 1.5
def rango_manivelas(o):
    q = REF_C + np.degrees(np.angle(np.exp(1j * (o["qc"].astype(float) - np.radians(REF_C)))))
    q = q[o["alive"]]
    lo, hi = np.percentile(q, 1, 0), np.percentile(q, 99, 0)
    return lo, hi
filas = {"referencia": [f"{c - h:.0f} … {c + h:.0f}  ({2 * h:.0f}°)" for c, h in zip(REF_C, REF_H)]}
for n, o in [("G(s) (nuevo)", o_nom), ("17-37-28 (par)", o_base)]:
    lo, hi = rango_manivelas(o)
    filas[n] = [f"{l:.0f} … {h:.0f}  ({h - l:.0f}°)" for l, h in zip(lo, hi)]
display(Markdown("**Ángulo de cada manivela, p1 … p99 [°] (arco)**"))
display(pd.DataFrame(filas, index=o_nom["acts"]))
""")

code(r"""
env, T0, N = 0, 200, 130          # ~2 ciclos de marcha
t = np.arange(N) * o_nom["dt"]
sl = slice(T0, T0 + N)
fig, axs = plt.subplots(2, 2, figsize=(10, 5), sharex=True)
for c, (leg, nombre) in enumerate([("fr", "delantera derecha"), ("br", "trasera derecha")]):
    for k, col in ((1, C1), (2, C2)):
        i = list(o_nom["acts"]).index(f"{leg}_rr{k}")
        axs[0, c].plot(t, o_nom["tau"][sl, env, i], color=col, label=f"RR {k}")
        axs[1, c].plot(t, o_nom["omega"][sl, env, i] / RPM, color=col, label=f"RR {k}")
    axs[0, c].set(title=f"Pata {nombre}: par de salida de las manivelas", ylabel="τ [N·m]")
    axs[1, c].set(title=f"Pata {nombre}: velocidad de las manivelas", ylabel="ω [rpm]", xlabel="t [s]")
axs[0, 0].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Escenario A: los 8 motores son X4-36

Se evalúa el agente como si las 8 manivelas llevaran un **X4-36(-L)** (0.36 kg, pico 30 N·m, nominal 10.5 N·m,
111 rpm en vacío a 24 V; 54 rpm al par de pico), de dos formas:

- **A0, marcha nominal + curvas:** la demanda de la sección 3 se pasa por el modelo eléctrico y la envolvente del
  X4-36-L. Dice cuánto de la marcha cabe en el motor y cuánto consumiría.
- **A1, re-simulado:** los 8 motores se añaden al modelo como masas puntuales en el torso, en el eje de su manivela
  (+2.88 kg, de 6.05 a 8.93 kg), y el PD de `TFPDControl` se satura a ±30 N·m. El agente **no** se reentrena.
""")

code(r"""
o_x = load("rollout_tf_x436.npz")
display(Markdown("**A1: el agente con 8 × X4-36-L, re-simulado**"))
display(pd.DataFrame({"A1: 8 × X4-36-L (re-simulado)": resumen_rollout(o_x), "modelo nominal": resumen_rollout(o_nom)}))
""")

md(r"""
**A1 se cae en todos los entornos.** El agente se entrenó con motores sin masa y par de hasta 120 N·m; con +48 % de
masa y el par recortado a 30 N·m no sostiene la marcha. Por eso el análisis energético de A se hace sobre la marcha
nominal (A0): mide si el X4-36 podría dar esa marcha, que es la pregunta de diseño.
""")

code(r"""
A0 = tabla_motores(o_nom, "X4-36-L")
cols = ["tau_p99", "tau_max", "tau_rms", "rms_over_nominal", "peak_util", "frac_over_peak", "omega_p99_rpm",
        "speed_util", "frac_over_speed", "P_mech_pos", "P_cu", "P_noload", "P_el_noregen", "P_el_regen", "eff_motoring"]
nombres = {"tau_p99": "|τ| p99 [N·m]", "tau_max": "|τ| máx", "tau_rms": "τ RMS", "rms_over_nominal": "τ RMS / nominal",
           "peak_util": "|τ| máx / pico", "frac_over_peak": "t > pico", "omega_p99_rpm": "|ω| p99 [rpm]",
           "speed_util": "|ω| p99 / vacío", "frac_over_speed": "t fuera de envolvente", "P_mech_pos": "P mec + [W]",
           "P_cu": "P cobre [W]", "P_noload": "P vacío [W]", "P_el_noregen": "P el sin regen [W]",
           "P_el_regen": "P el con regen [W]", "eff_motoring": "η motor"}
display(Markdown("**A0: marcha nominal con las curvas del X4-36-L**")); display(A0[cols].rename(columns=nombres))
""")

code(r"""
def envolventes(o, motors, titulo, n_pts=4000, seed=0):
    rng = np.random.default_rng(seed)
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.6), sharex=False)
    for i, a in enumerate(o["acts"]):
        ax = axs.flat[i]
        mot = M.load_motor(motors[a] if isinstance(motors, dict) else motors)
        t = o["tau"][..., i][o["alive"]].astype(float); w = o["omega"][..., i][o["alive"]].astype(float)
        idx = rng.choice(len(t), min(n_pts, len(t)), replace=False)
        t, w = t[idx], w[idx]
        mo = t * w > 0
        ax.scatter(np.abs(w[mo]) / RPM, np.abs(t[mo]), s=4, color=C1, alpha=0.35, lw=0, label="motor (τω > 0)")
        ax.scatter(np.abs(w[~mo]) / RPM, np.abs(t[~mo]), s=4, color=C2, alpha=0.35, lw=0, label="frenado (τω < 0)")
        tt = np.linspace(0, mot.peak, 50)
        ax.plot(mot.omega_max(tt) / RPM, tt, color=INK, lw=1.4, label="envolvente")
        ax.axhline(mot.peak, color=INK, lw=1, ls="--", label="par de pico")
        ax.axhline(mot.nominal, color=INK2, lw=1, ls=":", label="par nominal")
        ax.set(title=f"{a}: {mot.model}", xlabel="|ω| [rpm]", ylabel="|τ| [N·m]",
               xlim=(0, max(mot.no_load_rpm, np.abs(w).max() / RPM) * 1.05), ylim=(0, max(mot.peak, np.abs(t).max()) * 1.08))
    hs, ls = axs.flat[0].get_legend_handles_labels()
    fig.suptitle(titulo, y=1.0)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(hs, ls, loc="lower center", ncol=5, markerscale=3)
    plt.show()

envolventes(o_nom, "X4-36-L", "A0: puntos de operación de la marcha nominal sobre la envolvente del X4-36-L")
""")

md(r"""
### Potencia, energía y costo de transporte

Costo de transporte (adimensional) COT = P / (m · g · v), con m la masa del modelo simulado (6.05 kg en la marcha
nominal) y v la velocidad media del tronco. COT_mec usa solo el trabajo mecánico positivo en la salida de los
motores; COT_el, la potencia eléctrica sin regeneración. Wh/km = energía eléctrica (sin regeneración) por kilómetro.
Las cifras de A0 suponen que el X4-36 entrega toda la marcha, aunque parte de ella cae fuera de su envolvente; son
una cota inferior del consumo de esa marcha con ese motor.
""")

code(r"""
tot_A = pd.DataFrame([totales(o_nom, A0, "A0: nominal + curvas X4-36-L")]).set_index("escenario")
display(tot_A)
sens = []
for beta in (0.0, 0.5, 1.0):
    d = tabla_motores(o_nom, "X4-36-L", beta)
    sens.append(dict(beta=beta, **{k: v for k, v in totales(o_nom, d, "A0").items() if k != "escenario"}))
display(Markdown("**Sensibilidad a β (fracción de P0 que es constante en reposo), escenario A0**"))
display(pd.DataFrame(sens).set_index("beta")[["P_vacio_W", "P_el_sin_regen_W", "COT_el", "Wh_por_km"]])
""")

md(r"""
## 5. Escenario B: motores elegidos con `geometry_opt`

**Criterio (sin cambios):** `geometry_opt.motor_selection.select_requirements` con los factores de
`geometry_opt/config.py`: par de pico ≥ 1.2 · |τ|, par nominal ≥ 1.2 · τ_RMS, velocidad del catálogo ≥ 1.0 · |ω|;
para cada manivela, el motor **más liviano** que cumple.

**Cómo se aplica aquí (`seleccion.py`), y por qué:**

- La demanda sale **directamente de las manivelas del modelo RR** (par de salida de la sección 3.1), no de la
  dinámica inversa de la marcha RRR pasada por el Jacobiano del mecanismo; ya incluye las barras, los lazos cerrados
  y el control por G(s).
- Como |τ| y |ω| se usa el **percentil 99.9** en vez del máximo: el PD rígido da picos de un paso en los impactos.
- **Simétrico:** izquierda y derecha llevan el mismo motor (requisito = el mayor del par de manivelas).
- **Catálogo restringido** a los 15 motores con curva característica completa, para poder hacer el análisis
  energético con la curva del motor elegido.
- **Sin motor factible:** `geometry_opt` se queda con el más fuerte; aquí se elige el que deja **menos muestras
  fuera de su envolvente par-velocidad** (para las RR 1 el más fuerte, X10-200, es de los más lentos: 80 rpm).
- **Verificación en lazo cerrado:** los motores elegidos se añaden como masas en el torso (con el PD saturado a su
  par de pico) y se vuelve a simular al agente; si la demanda cambia, se repite la selección. Si más de la mitad de
  los entornos se cae, el lazo se detiene (la demanda de un robot que se cae no sirve para elegir motores).
- **Refinamiento con la curva (B'):** si un motor factible deja más del 1 % de las muestras fuera de su envolvente,
  se cambia por el más liviano que la cumple (`seleccion.py --curva`).
- No se re-dimensiona la estructura (tubos): la dinámica inversa de `geometry_opt` está escrita para el modelo RRR.
""")

code(r"""
def lazo(tag):
    h = json.loads((DATOS / f"lazo_{tag}.json").read_text())
    rows = []
    for it in h:
        r = {"iteración": it["iter"], "masa [kg]": it["mass"], "entornos caídos (de 32)": it["envs_fallen"],
             "v [m/s]": it["speed"], "RMS [°]": it["rms_deg"], "t saturado": it["sat"]}
        r.update({a: m for a, m in zip(it["seleccion"]["joint"], it["motors_out"])})
        r["estado"] = it.get("estado", "")
        rows.append(r)
    return h, pd.DataFrame(rows).set_index("iteración")

h_go, t_go = lazo("go")
h_c, t_c = lazo("go_curva")
sel0 = pd.DataFrame(h_go[0]["seleccion"]).set_index("joint")
display(Markdown("**Selección B sobre la marcha nominal (iteración 0)**"))
display(sel0[["model", "mass", "peak", "nominal", "speed", "req_peak", "req_nominal", "req_speed", "feasible",
              "binding", "fuera_envolvente"]])
display(Markdown(f"Masa de los 8 motores: **{sel0['mass'].sum():.2f} kg** (8 × X4-36-L: {8 * 0.36:.2f} kg)."))
display(Markdown("**Verificación en lazo cerrado.** Cada fila: rollout con los motores de la fila anterior → selección resultante."))
display(t_go)
same = h_c[0]["motors_out"] == h_go[0]["motors_out"]
display(Markdown("**B' (refinado con la curva):** " + ("misma selección que B (los motores factibles ya tienen < 1 % "
                 "fuera de la envolvente y los infactibles ya son los de menor violación)." if same else "")))
if not same:
    display(t_c)
""")

md(r"""
**Lectura.** Para las RR 2 hay motores factibles (X6-50-L delante, X8-150 detrás, que manda el par de pico). Para las
**RR 1 no hay ningún motor del catálogo con curva que dé a la vez el par y la velocidad**: piden ~65–80 N·m de pico
con FS y 240–320 rpm, y el motor más rápido con par suficiente (X8-150, 120 N·m) llega a 158 rpm en vacío y a 85 rpm
al par de pico. Se eligen los de menor violación (X8-25 delante, X10-40 detrás), que dejan 6–8 % de la marcha fuera
de su envolvente. Con esos motores el robot pesa 14 kg y el agente, entrenado para 6 kg, se cae: el lazo no se
puede cerrar sin reentrenar. Por eso el análisis energético de B, como `geometry_opt`, se hace sobre la marcha
nominal con las curvas de los motores elegidos (B0).
""")

code(r"""
mot_B = dict(zip(sel0.index, sel0["model"]))
B0 = tabla_motores(o_nom, mot_B)
display(Markdown("**B0: marcha nominal con las curvas de los motores elegidos por geometry_opt**"))
display(B0[["motor"] + cols].rename(columns=nombres))
envolventes(o_nom, mot_B, "B0: puntos de operación sobre la envolvente de cada motor elegido por geometry_opt")
""")

code(r"""
o_B1 = load(h_go[1]["rollout"]) if len(h_go) > 1 else None
if o_B1 is not None:
    display(Markdown("**B1: el agente re-simulado con los motores de B (masa en el torso, par saturado al pico)**"))
    display(pd.DataFrame({"B1: motores de B (re-simulado)": resumen_rollout(o_B1), "modelo nominal": resumen_rollout(o_nom)}))
""")

md(r"""
## 6. Comparación de escenarios

Misma marcha (la nominal, 1.125 m/s, 6.05 kg simulados) con dos juegos de motores. Las diferencias de potencia vienen
solo de las pérdidas de cada motor (cobre y vacío); la potencia mecánica es la misma. La masa de los motores se
reporta aparte: la marcha simulada no la incluye.
""")

code(r"""
esc = [(A0, "A0: 8 × X4-36-L"), (B0, "B0: geometry_opt")]
comp = pd.DataFrame([dict(**totales(o_nom, d, n),
                          masa_motores_kg=sum(M.load_motor(m).mass for m in d["motor"]),
                          masa_con_motores_kg=o_nom["total_mass"] + sum(M.load_motor(m).mass for m in d["motor"]),
                          t_fuera_envolvente_max=d["frac_over_speed"].max(), RMS_sobre_nominal_max=d["rms_over_nominal"].max(),
                          pico_util_max=d["peak_util"].max())
                     for d, n in esc]).set_index("escenario")
comp["re-simulado: entornos caídos"] = [resumen_rollout(o_x)["entornos_caidos"],
                                       resumen_rollout(o_B1)["entornos_caidos"] if o_B1 is not None else np.nan]
display(comp.T)

fig, axs = plt.subplots(1, 4, figsize=(13, 3.0))
lab = [s.split(":")[0] for s in comp.index]
for ax, (col, tit) in zip(axs, [("masa_motores_kg", "Masa de los 8 motores [kg]"),
                                ("t_fuera_envolvente_max", "Peor manivela: t fuera de envolvente"),
                                ("P_el_sin_regen_W", "Potencia eléctrica [W]"), ("COT_el", "COT eléctrico")]):
    ax.bar(lab, comp[col], color=C1, width=0.55)
    for k, v in enumerate(comp[col]):
        ax.text(k, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_title(tit); ax.grid(axis="x", visible=False)
plt.tight_layout(); plt.show()
""")

code(r"""
fig, axs = plt.subplots(1, 3, figsize=(14, 3.4))
x = np.arange(8); wb = 0.38
for k, (d, n) in enumerate(esc):
    col = (C1, C2)[k]
    axs[0].bar(x + (k - 0.5) * wb, d["peak_util"], wb, color=col, label=n)
    axs[1].bar(x + (k - 0.5) * wb, d["rms_over_nominal"], wb, color=col, label=n)
    axs[2].bar(x + (k - 0.5) * wb, d["frac_over_speed"], wb, color=col, label=n)
for ax, tit in zip(axs, ["|τ| máx / par de pico", "τ RMS / par nominal (térmico)", "t fuera de la envolvente"]):
    if "fuera" not in tit:
        ax.axhline(1, color=INK, lw=1, ls="--")
    ax.set_xticks(x, list(A0.index), rotation=45); ax.set_title(tit); ax.grid(axis="x", visible=False)
axs[0].legend(fontsize=8)
plt.tight_layout(); plt.show()

parts = pd.DataFrame({n: [d["P_mech_pos"].sum(), d["P_cu"].sum(), d["P_noload"].sum(), d["P_el_noregen"].sum()]
                      for d, n in esc}, index=["mecánica positiva", "cobre", "vacío", "eléctrica sin regen"]).T
display(Markdown("**Descomposición de la potencia eléctrica [W]** (el amortiguamiento del XML, sección 3.1, no está incluido)"))
display(parts)
""")

md(r"""
## 7. Conclusiones

CONCLUSIONES
""")


CONCLUSIONES = r"""**1. Fine-tune con la G(s) del MyActuator.** El agente **20-50-08** camina a **1.125 m/s (80 % de la
referencia), sin caídas en 32 × 1000 pasos y con RMS de rodilla/tobillo de 8.3°**, al nivel de 17-37-28 (1.156 m/s,
9.6°), ahora con control por posición a través de la G(s) medida en el motor real: cada manivela sigue la salida de
G(s) con 1.3–4.5° RMS. Para lograrlo hizo falta (i) arrancar con la capa de salida ajustada a la marcha de 17-37-28
(con la capa en cero, dos corridas convergieron a una marcha hacia atrás) y (ii) un rango de acción que cubra los
60–120° que recorren las manivelas RR 1 en esa marcha.

**2. Demanda de las manivelas** (par en la salida del motor, p99.9). RR 1: 35–65 N·m de pico, 9–16 N·m RMS y
**200–316 rpm**. RR 2 delanteras: 26–35 N·m y ~150 rpm. RR 2 traseras: 74–77 N·m pero solo 65–80 rpm. Es muy
parecida a la de 17-37-28 (control por par). El PD rígido añade picos de impacto, sobre todo en las RR 2 delanteras.

**3. El amortiguamiento de las manivelas del XML domina la potencia.** Las manivelas heredan del modelo RRR
1.5 N·m·s/rad y 0.2 N·m de fricción: se llevan el **61 % de la potencia mecánica** de la marcha (646 de 1062 W) y
la mitad del par RMS de las RR 1. Con G(s) esa fricción ya está en el motor, así que el análisis la descuenta. Pero
el agente se entrenó con ella: conviene revisar ese valor en `make_rr_xml.py` (no es un parámetro medido del
MyActuator) antes del próximo entrenamiento.

**4. Escenario A (8 × X4-36-L): no alcanza.**
- Térmico: las RR 1 y las RR 2 traseras superan el par nominal (τ RMS / nominal 1.3–1.55).
- Par: se pasa del par de pico hasta el 8 % del tiempo.
- Velocidad: 4–32 % de la marcha queda fuera de su envolvente; en las RR 1 la velocidad pedida es 1.8–2.8 veces su
  velocidad en vacío (111 rpm).
- Re-simulado con su masa (+2.9 kg) y su par (30 N·m), el agente se cae en los 32 entornos en 0.9 s.
- Si pudiera dar la marcha, consumiría ~914 W (COT eléctrico 13.7, 226 Wh/km), con 407 W de pérdidas de cobre:
  trabajaría con eficiencias de 25–60 %.

**5. Escenario B (`geometry_opt`): no hay motor del catálogo para las RR 1.**
- RR 2: hay motores que cumplen. X6-50-L delante, X8-150 detrás (los limita el par de pico).
- RR 1: **ninguno de los 15 motores con curva da a la vez el par (65–78 N·m con FS) y la velocidad (246–316 rpm)**.
  Los de menor violación (X8-25 delante, X10-40 detrás) dejan 6.5–8 % de la marcha fuera de su envolvente y también
  superan su par nominal (1.06–1.34 veces).
- Masa: los motores pesan 7.9 kg y el robot queda en 14 kg. Re-simulado, el agente se cae en 0.35 s, así que el
  lazo no se puede cerrar sin reentrenar.
- Consumo sobre la marcha nominal: ~794 W (COT eléctrico 11.9, 196 Wh/km), menos que con los X4-36 porque los
  motores grandes tienen menores pérdidas de cobre por N·m² (276 frente a 407 W).

**6. El cuello de botella es la velocidad de las manivelas RR 1, y viene de la marcha, no del motor.** La referencia
mueve las RR 1 en arcos de 14–16°, pero las dos políticas que avanzan los usan de 65–120°: el mecanismo RR 1 es poco
sensible lejos de la pose de referencia. Además, aun sin el amortiguamiento del XML, la marcha cuesta ~458 W
mecánicos para mover 6 kg a 1.1 m/s (COT mecánico 6.9; un cuadrúpedo eficiente está en 0.2–1).

**7. Próximos pasos sugeridos** (en orden de impacto esperado):
- penalizar la velocidad o la potencia de las manivelas en la recompensa, o acotar su rango ahora que la capa de
  salida ajustada evita la marcha hacia atrás;
- revisar el amortiguamiento de las manivelas del XML;
- reentrenar (fine-tune) con la masa de los motores en el torso para cerrar el lazo de selección;
- si las RR 1 siguen pidiendo >200 rpm, rediseñar el mecanismo RR 1 para que la rodilla gire más por grado de
  manivela (`geometry_opt/linkage.py`)."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent_dir", default=None, help="fecha/hora del agente TF, p. ej. 2026-11-11/09-00-00")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for c in nb.cells:
        if a.agent_dir:
            c.source = c.source.replace("2026-11-11/RUN_TF", a.agent_dir).replace("AGENT_TF_SHORT", a.agent_dir[-8:])
        c.source = c.source.replace("CONCLUSIONES", CONCLUSIONES)
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, NB)
    print("escrito", NB)


if __name__ == "__main__":
    main()
