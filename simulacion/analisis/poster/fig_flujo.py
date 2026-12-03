"""Diagrama de flujo de la metodología para el póster (13 x 5 in: a 33 cm de ancho las letras quedan a su tamaño) (sin GPU ni simulación: solo matplotlib).

    python simulacion/analisis/poster/fig_flujo.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
NAVY, TEAL, LIGHT, INK, MUTED, WHITE = "#1B3A5C", "#2BA3D6", "#BFD9E6", "#1F2A36", "#5B6B7A", "#FFFFFF"
plt.rcParams.update({"font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(13, 5.0), dpi=300)
ax.set_xlim(0, 130); ax.set_ylim(0, 50); ax.axis("off")


def caja(x, y, w, h, titulo, texto="", estilo="main"):
    fc, ec, tc, sc = {"main": (NAVY, NAVY, WHITE, "#D6E4EF"), "loop": (WHITE, TEAL, INK, MUTED),
                      "side": (LIGHT, LIGHT, INK, INK)}[estilo]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=fc, ec=ec, lw=2.2 if estilo == "loop" else 0, zorder=2))
    dy = 1.9 if texto else 0
    ax.text(x, y + dy, titulo, ha="center", va="center", color=tc, fontsize=12.5, fontweight="bold", zorder=3)
    if texto:
        ax.text(x, y - 2.4, texto, ha="center", va="center", color=sc, fontsize=10.2, linespacing=1.35, zorder=3)


def flecha(p, q, texto="", col=INK, rad=0.0, dx=0, dy=1.4, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.8, color=col,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=1, **kw))
    if texto:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, texto, ha="center", va="bottom", color=MUTED,
                fontsize=9.8, zorder=3)


# ---- fila superior: de la oveja al robot ----
Y, W, H = 43.5, 21, 11
xs = [12.5, 38, 64, 90, 116.5]
caja(xs[0], Y, W, H, "1. Marcha animal", "MOCAP de oveja\n1.40 m/s")
caja(xs[1], Y, W, H, "2. Adaptación", "pata RR «A par»\n0.70 m/s, apoyo largo")
caja(xs[2], Y, W, H, "3. Entrenamiento", "PPO por imitación\n1024 robots en GPU")
caja(xs[3], Y, W, H, "4. Evaluación", "0 caídas · 0.66 m/s\npar RMS 4.6 N·m")
caja(xs[4], Y, W, H, "5. Prototipo", "8 × X4-36-L\nsim-to-real")
for a, b in zip(xs[:-1], xs[1:]):
    flecha((a + W / 2, Y), (b - W / 2, Y))

# ---- bucle de entrenamiento bajo la caja 3 ----
GX0, GX1, GY0, GY1 = 40, 99, 1.5, 34
ax.add_patch(FancyBboxPatch((GX0, GY0), GX1 - GX0, GY1 - GY0, boxstyle="round,pad=0,rounding_size=2",
                            fc="#F3F8FB", ec=TEAL, lw=1.4, ls=(0, (5, 3)), zorder=0))
ax.text(GX1 - 1.5, GY1 - 1.6, "Bucle de simulación (MuJoCo Warp)", color=TEAL, fontsize=10.5, fontweight="bold",
        va="top", ha="right")
flecha((xs[2], Y - H / 2), (xs[2], GY1))
LW, LH = 21, 9.5
R, P, A, M = (54, 24.5), (86, 24.5), (86, 8.5), (54, 8.5)
caja(*R, LW, LH, "Recompensa", "imitar la referencia", "loop")
caja(*P, LW, LH, "Política", "red neuronal", "loop")
caja(*A, LW, LH, "Actuador", "G(s) + PD saturado\nlímites del X4-36-L", "loop")
caja(*M, LW, LH, "Robot simulado", "masas reales 6.77 kg\nlazos rígidos", "loop")
flecha((R[0] + LW / 2, R[1]), (P[0] - LW / 2, P[1]), "PPO", dy=0.6)
flecha((P[0], P[1] - LH / 2), (A[0], A[1] + LH / 2))
ax.text(P[0] + 1.5, (P[1] + A[1]) / 2, "ángulo de\nmanivela", color=MUTED, fontsize=9.8, ha="left", va="center")
flecha((A[0] - LW / 2, A[1]), (M[0] + LW / 2, M[1]), "par", dy=0.6)
flecha((M[0], M[1] + LH / 2), (R[0], R[1] - LH / 2))
ax.text(M[0] - 1.5, (M[1] + R[1]) / 2, "estado", color=MUTED, fontsize=9.8, ha="right", va="center")

# ---- entradas al bucle ----
XR = 46                                         # referencia: caja 2 -> recompensa
flecha((XR, Y - H / 2), (XR, R[1] + LH / 2))
ax.text(XR - 1.2, 35.5, "referencia", color=MUTED, fontsize=9.8, ha="right", va="center")
caja(116.5, 8.5, 21, 12, "Identificación", "banco del MyActuator\n" + r"$G(s)=\dfrac{1.013\,e^{-0.005s}}{0.0146s+1}$",
     "side")
flecha((116.5 - 10.5, A[1]), (A[0] + LW / 2, A[1]))
caja(18, 8.5, 24, 12, "Afinamiento", "masas reales → límites\ndel motor → lazos rígidos\ny PD estable", "side")
flecha((18 + 12, M[1]), (M[0] - LW / 2, M[1]))

fig.tight_layout(pad=0.3)
fig.savefig(HERE / "fig_flujo_metodologia.png")
print("listo:", HERE / "fig_flujo_metodologia.png")
