import numpy as np, matplotlib
from pathlib import Path
matplotlib.use("Agg")
import matplotlib.pyplot as plt
NAVY, TEAL, LIGHT, INK, MUTED, GRID = "#1B3A5C", "#2BA3D6", "#BFD9E6", "#1F2A36", "#5B6B7A", "#E3E8ED"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
RPM = 60 / (2 * np.pi)

# ---------- Fig 1: envolvente X4-36-L ----------
HERE = Path(__file__).resolve().parent
d = np.load(HERE / "final_15-53-56.npz"); acts = list(d["acts"]); W, F = d["W"], d["F"]
tau, w = np.abs(F), np.abs(W) * RPM
front = [i for i, a in enumerate(acts) if a.startswith("f")]; hind = [i for i, a in enumerate(acts) if a.startswith("b")]
def pts(ix):
    t, s = tau[..., ix].ravel(), w[..., ix].ravel(); m = np.isfinite(t) & np.isfinite(s); return t[m], s[m]
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=300)
for ix, col, lab in [(hind, NAVY, "Manivelas traseras"), (front, TEAL, "Manivelas delanteras")]:
    t, s = pts(ix); k = rng.choice(len(t), 40000, replace=False)
    ax.scatter(t[k], s[k], s=3, color=col, alpha=0.18, lw=0, label=lab, rasterized=True)
# envolvente de la simulación (agente final 2026-11-23/15-53-56, TFPDControl): recta desde el vacío de catálogo
# (111 rpm) hasta el último punto medido (21.23 N·m, 71 rpm), limitada a 83 rpm (velocidad de la curva medida hasta
# ~17 N·m, motor_max_rpm), tope 30 N·m (pico de catálogo). Más allá de 21.23 N·m es extrapolación.
import pandas as pd
cu = pd.read_csv(Path(__file__).resolve().parents[2] / "catalogo_myactuator/curvas/X4-36-L.csv")
NL, TMAX, WCAP = 111.0, 30.0, 83.0; SLOPE = (cu["speed_rpm"].iloc[cu["torque_Nm"].argmax()] - NL) / cu["torque_Nm"].max()
t_med = cu["torque_Nm"].max(); env = lambda t: NL + SLOPE * t; t_cap = (WCAP - NL) / SLOPE
ax.plot([0, t_cap], [NL, WCAP], color=MUTED, lw=1.6, ls=":", label="Recta sin tope (agente anterior)")
ax.plot([0, t_cap, t_med], [WCAP, WCAP, env(t_med)], color=INK, lw=2.2, label="Envolvente de la simulación")
ax.plot([t_med, TMAX, TMAX], [env(t_med), env(TMAX), 0], color=INK, lw=2.2, ls=(0, (4, 2.5)),
        label=f"Tramo extrapolado (> {t_med:.1f} N·m)")
ax.plot(cu["torque_Nm"], cu["speed_rpm"], ls="none", marker="o", ms=5.5, mfc="white", mec=INK, mew=1.4,
        label="Curva medida del fabricante (24 V)")
ax.axvline(10.5, color=MUTED, lw=1.5, ls="--"); ax.text(10.15, 123, "nominal 10.5 N·m", color=MUTED, fontsize=10.5, rotation=90, ha="right", va="top")
allt = np.concatenate([pts(front)[0], pts(hind)[0]]); alls = np.concatenate([pts(front)[1], pts(hind)[1]])
rms = np.sqrt(np.mean(allt ** 2)); frac = 100 * np.mean(allt >= 30 - 1e-3)
over = 100 * np.mean(alls > np.minimum(env(allt), WCAP) + 0.5)
ax.set_xlim(0, 34); ax.set_ylim(0, 125)
ax.set_xlabel("Par del motor |τ| [N·m]"); ax.set_ylabel("Velocidad de la manivela [rpm]")
ax.set_title("Puntos de operación de los 8 motores vs. X4-36-L", color=INK, loc="left", fontsize=14, fontweight="bold")
leg = ax.legend(loc="upper right", frameon=False, fontsize=10.5)
for h in leg.legend_handles[:2]: h.set_alpha(1); h.set_sizes([40])
fig.tight_layout(); fig.savefig(HERE / "fig_envolvente_x436.png"); plt.close(fig)
print(f"par RMS total {rms:.2f} N·m, >=30 {frac:.2f} %, sobre la envolvente {over:.2f} %, rpm max {alls.max():.0f}, p99 rpm {np.percentile(alls,99):.0f}")
for i, a in enumerate(acts):
    t = tau[..., i]; t = t[np.isfinite(t)]; print(a, f"RMS {np.sqrt(np.mean(t**2)):.1f}", f"sat {100*np.mean(t>=30-1e-3):.1f}%")

# ---------- Fig 2: evolución de agentes ----------
ag = ["RR\n(par directo)", "RR + G(s)\nMyActuator", "A par\n0.70 m/s", "5a: masas\nreales", "5b: límites\nX4-36-L", "Final: lazos\nrígidos + 83 rpm"]
vel = [82, 80, 93, 94, 72, 94]; rmsj = [9.6, 8.3, 7.0, 7.1, 9.8, 7.2]
hl = [LIGHT, LIGHT, LIGHT, TEAL, TEAL, NAVY]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=300)
for ax, val, tit, fmt in [(axs[0], vel, "Velocidad lograda [% de la referencia]", "{:.0f} %"), (axs[1], rmsj, "Error RMS rodilla/tobillo [°]", "{:.1f}°")]:
    y = np.arange(len(ag))[::-1]
    ax.barh(y, val, color=hl, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, val): ax.text(v + max(val) * 0.015, yi, fmt.format(v), va="center", color=INK, fontsize=11)
    ax.set_yticks(y, ag if ax is axs[0] else [""] * len(ag), fontsize=10.5); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(val) * 1.18); ax.set_title(tit, color=INK, loc="left", fontsize=13, fontweight="bold")
fig.text(0.01, 0.01, "Todos: 0 caídas en 32 × 1000 pasos. 5b = primera corrida con los límites del motor; 'Final' = 5b + lazos rígidos, PD estable y velocidad limitada a la curva medida.",
         color=MUTED, fontsize=9.5)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(HERE / "fig_evolucion_agentes.png"); plt.close(fig)

# ---------- Fig 3: masa del robot según criterio ----------
lab = ["RRR\n(v140)", "RR\nmecanismo\noriginal", "A par\ndin. inversa\n(pico × 1.2)", "A par\n8 × X4-36-L\n(simulado)"]
m = [9.7, 18.7, 11.5, 6.77]; col = [LIGHT, LIGHT, TEAL, NAVY]
# normal (7.2 x 4.6 in) y ancha para la columna de Resultados del póster (9.6 x 3.9 in, ~25 x 10 cm)
for nombre, size in [("fig_masa_criterio.png", (7.2, 4.6)), ("fig_masa_criterio_ancha.png", (9.6, 3.9))]:
    fig, ax = plt.subplots(figsize=size, dpi=300)
    x = np.arange(len(lab)); ax.bar(x, m, color=col, width=0.6, edgecolor="white", linewidth=2)
    for xi, v in zip(x, m): ax.text(xi, v + 0.3, f"{v:g} kg", ha="center", color=INK, fontsize=12, fontweight="bold")
    ax.set_xticks(x, lab, fontsize=10.5); ax.grid(axis="x", visible=False); ax.set_ylim(0, 21)
    ax.set_ylabel("Masa total del robot [kg]")
    ax.set_title("Masa del robot según diseño y criterio de selección", color=INK, loc="left", fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / nombre); plt.close(fig)
