"""
comparar_referencias.py — compara las dos referencias A par a media velocidad (0.70 m/s, ciclo 1.27 s):

  * estirada x2      trajectory_adapted_rr_apar_0p70.npz     (--time-scale 2)
  * apoyo largo      trajectory_adapted_rr_apar_0p70_df.npz  (--time-scale 2 --swing-scale 1.25)

Escribe en esta carpeta:
  * ref_estirada_vs_apoyo_largo.png  altura del pie (sombra = apoyo, etiqueta del 30 % más bajo como en la
                                     recompensa de contacto), rodilla y tobillo de cada pata, dos ciclos
  * pisadas_estirada_vs_apoyo_largo.png  diagrama de pisadas (barra = apoyo)

    cd simulacion/seneca_loco
    JAX_PLATFORMS=cpu python ../analisis/referencia_media_velocidad/comparar_referencias.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from loco_mujoco.trajectory import Trajectory

HERE = Path(__file__).resolve().parent
SENECA = HERE.parents[1] / "seneca_loco"
LEGS = ("fr", "fl", "br", "bl")
REFS = (("0p70", "estirada x2", "#888888"), ("0p70_df", "apoyo largo (swing x1.25)", "#1f6fd1"))
N = 2 * 254                                     # dos ciclos de 254 cuadros (200 Hz)


def cargar(m):
    out = {}
    for key, lab, col in REFS:
        tr = Trajectory.load(SENECA / f"data/processed_data/trajectory_adapted_rr_apar_{key}.npz")
        names = tr.info.site_names
        q = np.asarray(tr.data.qpos)[:N]
        fz = np.asarray(tr.data.site_xpos)[:N, :, 2]
        adr = lambda n: m.jnt_qposadr[m.joint(n).id]
        out[lab] = dict(col=col,
                        z={l: fz[:, names.index(f"{l}_foot_mimic")] for l in LEGS},
                        knee={l: np.degrees(q[:, adr(f"{l}_knee_joint")]) for l in LEGS},
                        ankle={l: np.degrees(q[:, adr(f"{l}_ankle_joint")]) for l in LEGS})
    return out


def apoyo(z, frac=0.3):
    lo, hi = z.min(), z.max()
    return z <= lo + frac * (hi - lo)


def main():
    m = mujoco.MjModel.from_xml_path(str(SENECA / "simulation/assets/xml/senecabot_loco_rr_apar.xml"))
    D = cargar(m)
    t = np.arange(N) / 200

    fig, ax = plt.subplots(4, 3, figsize=(15, 11), sharex=True)
    for i, l in enumerate(LEGS):
        for lab, d in D.items():
            z = d["z"][l]
            ax[i, 0].plot(t, 1000 * z, color=d["col"], lw=2, label=lab)
            ax[i, 0].fill_between(t, 0, 1000 * z.max(), where=apoyo(z), color=d["col"], alpha=0.12, step="mid")
            ax[i, 1].plot(t, d["knee"][l], color=d["col"], lw=2)
            ax[i, 2].plot(t, d["ankle"][l], color=d["col"], lw=2)
        ax[i, 0].axhline(37, color="k", ls=":", lw=1)
        ax[i, 0].set_ylabel(f"{l.upper()}\naltura pie [mm]")
        ax[i, 1].set_ylabel("rodilla [°]")
        ax[i, 2].set_ylabel("tobillo [°]")
    ax[0, 0].set_title("Altura del pie (sombra = apoyo, etiqueta 30 %; punteada = 37 mm)")
    ax[0, 1].set_title("Rodilla")
    ax[0, 2].set_title("Tobillo")
    ax[0, 0].legend(loc="upper right", fontsize=9)
    for a in ax[-1]:
        a.set_xlabel("t [s]  (ciclo 1.27 s)")
    fig.suptitle("Referencia A par a 0.70 m/s: estirada x2 vs. apoyo largo", fontsize=14)
    fig.tight_layout()
    fig.savefig(HERE / "ref_estirada_vs_apoyo_largo.png", dpi=110)

    fig, ax = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
    for k, (lab, d) in enumerate(D.items()):
        for i, l in enumerate(LEGS):
            ax[k].fill_between(t, i + 0.1, i + 0.9, where=apoyo(d["z"][l]), color=d["col"], step="mid")
        ax[k].set_yticks(np.arange(4) + 0.5)
        ax[k].set_yticklabels([l.upper() for l in LEGS])
        ax[k].set_title(f"Diagrama de pisadas: {lab}  (barra = apoyo)")
    ax[-1].set_xlabel("t [s]")
    fig.tight_layout()
    fig.savefig(HERE / "pisadas_estirada_vs_apoyo_largo.png", dpi=110)

    for lab, d in D.items():
        duty = {l: round(float(apoyo(d["z"][l]).mean()), 2) for l in LEGS}
        n_apoyo = np.sum([apoyo(d["z"][l]) for l in LEGS], axis=0)
        print(f"{lab}: apoyo por pata {duty}, mínimo de patas apoyadas {int(n_apoyo.min())}")
    print(f"figuras en {HERE}")


if __name__ == "__main__":
    main()
