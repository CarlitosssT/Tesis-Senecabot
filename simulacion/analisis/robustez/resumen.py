"""resumen.py — tabla (resultados.md) y figura (robustez.png) a partir de datos/<agente>.json. CPU, sin argumentos."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "datos" / "2026-11-23_15-53-56.json").read_text())
NOMINAL_NM, V_NOM = 10.5, D["nominal"]["v"]
GRUPOS = {"nominal": "Nominal", "inercia": "Inercia del rotor reflejada", "masa": "Masa del torso", "empujon": "Empujones",
          "friccion_suelo": "Fricción del suelo", "ruido": "Ruido de medición", "actuador": "Actuador", "lazo_motor": "Lazo real del motor (0x400)"}


def main():
    filas = ["| Condición | Caídos | Velocidad [m/s] | RMS [°] | Par RMS máx [N·m] | Tiempo en el pico, peor motor | rpm máx | Altura mín [m] |",
             "|---|---|---|---|---|---|---|---|"]
    orden = [(g, k, r) for g in GRUPOS for k, r in D.items() if r["grupo"] == g]
    for g, k, r in orden:
        filas.append(f"| {k} | {r['caidos']}/{r['n_envs']} | {r['v']:.3f} | {r['rms']:.1f} | {r['par_rms_max']:.1f} | "
                     f"{max(r['pico_pct'].values()):.1f} % | {r['rpm_max']:.0f} | {r['z_min']:.3f} |")
    (HERE / "resultados.md").write_text("\n".join(filas) + "\n")

    orden = [o for o in orden if "(10 s" not in o[1]][::-1]
    y = range(len(orden))
    fig, ax = plt.subplots(1, 3, figsize=(12, 0.3 * len(orden) + 1.4), sharey=True)
    val = [("Robots caídos [%]", [100 * r["caidos"] / r["n_envs"] for *_, r in orden], None),
           ("Velocidad [m/s]", [r["v"] for *_, r in orden], V_NOM),
           ("Par RMS, peor motor [N·m]", [r["par_rms_max"] for *_, r in orden], NOMINAL_NM)]
    for a, (t, v, ref) in zip(ax, val):
        a.barh(y, v, color=["#b5482f" if r["caidos"] > 0.05 * r["n_envs"] else "#3b6ea5" for *_, r in orden], height=0.65)
        if ref:
            a.axvline(ref, color="0.25", lw=1, ls="--")
            a.set_title("línea: " + ("caso nominal" if ref == V_NOM else "par nominal del X4-36-L"), fontsize=9)
        a.set_xlabel(t)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_xlim(0, 100)
    ax[0].set_ylim(-0.6, len(orden) - 0.4)
    ax[0].set_title("rojo: cae más del 5 % de los robots", fontsize=9)
    ax[0].set_yticks(list(y), [k for _, k, _ in orden], fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "robustez.png", dpi=150)
    print("\n".join(filas))


if __name__ == "__main__":
    main()
