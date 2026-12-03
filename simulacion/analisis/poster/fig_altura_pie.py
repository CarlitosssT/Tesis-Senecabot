"""Altura del pie FR y BR en las dos referencias a 0.70 m/s (estirada x2 vs. apoyo largo), para el póster.

Altura = centro de la esfera del pie (sitio *_foot_mimic) menos su radio (25 mm): 0 = el pie toca el suelo.
Barras superiores = apoyo según la etiqueta de la recompensa de contacto (30 % más bajo del rango de altura de cada pie).

    cd simulacion/seneca_loco
    JAX_PLATFORMS=cpu python ../analisis/poster/fig_altura_pie.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loco_mujoco.trajectory import Trajectory

HERE = Path(__file__).resolve().parent
SENECA = HERE.parents[1] / "seneca_loco"
NAVY, TEAL, INK, MUTED, GRID = "#1B3A5C", "#2BA3D6", "#1F2A36", "#5B6B7A", "#E3E8ED"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
R_PIE, N, FS = 25.0, 2 * 254, 200                 # radio de la esfera [mm], dos ciclos de 254 cuadros a 200 Hz
REFS = (("0p70", "Referencia estirada ×2", TEAL, (0, (5, 2.5)), 186), ("0p70_df", "Apoyo largo (usada)", NAVY, "-", 197))
LEGS = (("fr", "Pata delantera derecha (FR)"), ("br", "Pata trasera derecha (BR)"))

t = np.arange(N) / FS
fig, axs = plt.subplots(2, 1, figsize=(8.6, 6.4), dpi=300, sharex=True)
for ax, (leg, titulo) in zip(axs, LEGS):
    for key, lab, col, ls, yb in REFS:
        tr = Trajectory.load(SENECA / f"data/processed_data/trajectory_adapted_rr_apar_{key}.npz")
        z = 1000 * np.asarray(tr.data.site_xpos)[:N, tr.info.site_names.index(f"{leg}_foot_mimic"), 2] - R_PIE
        apoyo = z <= z.min() + 0.3 * (z.max() - z.min())
        ax.fill_between(t, yb, yb + 8, where=apoyo, color=col, lw=0, step="mid")
        ax.plot(t, z, color=col, lw=2.2, ls=ls, label=lab)
    ax.axhline(0, color=INK, lw=1.2)
    ax.text(t[-1], 2, "suelo", color=INK, fontsize=10, ha="right", va="bottom")
    ax.text(-0.03, 195, "apoyo", color=MUTED, fontsize=10, ha="right", va="center")
    ax.set_ylim(-8, 210); ax.set_yticks([0, 50, 100, 150]); ax.set_ylabel("Altura del pie [mm]")
    ax.set_title(titulo, color=INK, loc="left", fontsize=13, fontweight="bold")
axs[0].legend(loc="upper right", bbox_to_anchor=(1, 0.86), frameon=False, fontsize=11)
axs[1].set_xlabel("Tiempo [s]  (ciclo de 1.27 s)")
fig.text(0.01, 0.005, "Barras = fase de apoyo de cada referencia. Altura medida en la base de la esfera del pie (0 = contacto).",
         color=MUTED, fontsize=9.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(HERE / "fig_altura_pie_fr_br.png")
print("listo:", HERE / "fig_altura_pie_fr_br.png")
