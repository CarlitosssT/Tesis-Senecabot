"""
margen_punto_muerto.py — ¿qué tan cerca de sus configuraciones singulares trabajan los RR secundarios del mecanismo A
(A par y A actual), y la política entrenada cambia de rama?

Cada RR es un cuadrilátero: manivela (l1 en B / l3 en O) + biela (l2 / l4) hasta un punto Q de la tibia / metatarso,
que gira en O / J. Dos configuraciones singulares:
  * codo recto o plegado (manivela y biela alineadas, ángulo de codo 0° o 180°): las dos ramas del IK se juntan; por
    ahí cruza el mecanismo cuando "se pasa de rama";
  * ángulo de transmisión 0° o 180° (biela alineada con el eslabón de salida, en Q): el par necesario en la manivela
    para sostener un par en la articulación se dispara (|d manivela / d articulación| -> 0).
Margen = distancia en grados a la singularidad más cercana (90° = lo mejor posible). Además, el factor de par de la
manivela 1 / |d manivela / d tibia| (par en la manivela por N·m en la tibia, solo RR 1).

    python analisis/mecanismos_rr/margen_punto_muerto.py [--gait gait_apar_11-20_15-36-05.npz]
                                                          [--xml senecabot_loco_rr_apar_x436_nd.xml]

Desde simulacion/ (solo CPU). Evalúa en el rango nominal de movimiento del mecanismo (theta1 x theta2 del .csv), en la
referencia A par a 0.70 m/s y en la marcha grabada de un agente (dimensionamiento_rr/results/gait_*.npz), y cuenta en
esa marcha las muestras en las que el codo de cada RR tiene el signo contrario al de la referencia (otra rama).
"""
import argparse
import sys

import mujoco
import numpy as np
import pandas as pd

import mecanismos as K

D, LK = K.D, K.LK
DISENOS = {"A par": D.OUT / "mecanismo" / "linkage_combo_5_10.csv", "A actual": D.GC.RESULTS_DIR / "linkage_v140.csv"}
ASSETS = D.SIM / "seneca_loco/simulation/assets/xml"
REF = D.SIM / "seneca_loco/data/processed_data/trajectory_adapted_rr_apar_0p70_df.npz"


def _ang(a, b):
    """Ángulo [deg] entre los vectores a y b (N, 2)."""
    c = np.sum(a * b, -1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def geometria(res, th1, th2):
    """Ángulos de codo y de transmisión [deg] de RR 1 y RR 2 y factor de par de RR 1 en las poses (th1, th2)."""
    b = res["best"]
    reach, free, _, bars = LK.evaluate(res["prob"], b["x"], b["f1"], b["f2"], (th1, th2), b["branch"], detail=True)
    (O, J), _, (B, K1), (_, Q1), (_, K2), (_, Q2) = bars
    G = LK.actuator_jacobian(res, np.c_[th1, th2])
    return dict(codo1=_ang(B - K1, Q1 - K1), trans1=_ang(K1 - Q1, O - Q1),
                codo2=_ang(O - K2, Q2 - K2), trans2=_ang(K2 - Q2, J - Q2),
                factor1=1.0 / np.maximum(np.abs(G[:, 0, 0]), 1e-9), alcanza=reach & free)


def margen(a):
    return np.minimum(a, 180.0 - a)


def resumen(g):
    return {"codo RR 1 (mín. margen)": margen(g["codo1"]).min(), "transmisión RR 1 (mín. margen)": margen(g["trans1"]).min(),
            "codo RR 2 (mín. margen)": margen(g["codo2"]).min(), "transmisión RR 2 (mín. margen)": margen(g["trans2"]).min(),
            "factor de par RR 1 (máx.)": g["factor1"].max(), "alcanzable [%]": 100 * g["alcanza"].mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gait", default="gait_apar_11-20_15-36-05.npz")
    ap.add_argument("--xml", default="senecabot_loco_rr_apar_x436_nd.xml")
    a = ap.parse_args()
    pd.options.display.float_format = "{:.1f}".format
    m = mujoco.MjModel.from_xml_path(str(ASSETS / a.xml))

    from loco_mujoco.trajectory import Trajectory
    qref = np.asarray(Trajectory.load(REF).data.qpos)
    g = dict(np.load(D.OUT / a.gait, allow_pickle=True))
    th_ref = {leg: LK.plane_angles(m, qref, leg, True) for leg in D.LEGS}
    th_gait = {leg: LK.plane_angles(m, g["qpos"], leg, True) for leg in D.LEGS}

    filas = []
    for nombre, csv in DISENOS.items():
        lk = D.design_linkage(csv)
        df = pd.read_csv(csv).set_index("leg")
        for grupo, legs in (("delantera", ("fr",)), ("trasera", ("br",))):
            r = df.loc[legs[0].upper()]
            t1, t2 = np.meshgrid(np.radians(np.linspace(r.theta1_min_deg, r.theta1_max_deg, 50)),
                                 np.radians(np.linspace(r.theta2_min_deg, r.theta2_max_deg, 50)))
            filas.append(dict(diseño=nombre, pata=grupo, poses="rango nominal",
                              **resumen(geometria(lk[legs[0]], t1.ravel(), t2.ravel()))))
            for poses, th in (("referencia 0.70 m/s", th_ref), (f"marcha {a.gait[5:-4]}", th_gait)):
                gg = [geometria(lk[l], th[l][:, 0], th[l][:, 1]) for l in (legs[0], {"fr": "fl", "br": "bl"}[legs[0]])]
                filas.append(dict(diseño=nombre, pata=grupo, poses=poses,
                                  **resumen({k: np.concatenate([x[k] for x in gg]) for k in gg[0]})))
    tab = pd.DataFrame(filas).set_index(["diseño", "pata", "poses"])
    print("Margen a las configuraciones singulares [deg] (90 = lo mejor) y factor de par de la RR 1 [N·m por N·m]")
    print(tab.to_string())

    # cambio de rama en la marcha simulada: signo del codo (joint *_rrX_elbow) frente al de la referencia
    print(f"\nCambio de rama en la marcha {a.gait} (modelo {a.xml}):")
    for leg in D.LEGS:
        out = []
        for k in (1, 2):
            adr = m.jnt_qposadr[m.joint(f"{leg}_rr{k}_elbow").id]
            e_ref, e = np.angle(np.exp(1j * qref[:, adr])), np.angle(np.exp(1j * g["qpos"][:, adr]))
            s = np.sign(np.median(e_ref))
            out.append(f"RR {k}: codo ref. [{np.degrees(e_ref.min()):6.1f},{np.degrees(e_ref.max()):6.1f}]°, "
                       f"marcha p1-p99 [{np.degrees(np.percentile(e, 1)):6.1f},{np.degrees(np.percentile(e, 99)):6.1f}]°, "
                       f"otra rama {100 * np.mean(np.sign(e) != s):4.1f} %")
        print(f"  {leg}: " + " | ".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
