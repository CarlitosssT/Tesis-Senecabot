"""
Comparación de arquitecturas de transmisión de la pata RR (ver mecanismos.py), sin política: misma marcha grabada para
todas, dinámica inversa, lazo masa <-> selección de motores con curva característica y energía con esas curvas.

    python analisis/mecanismos_rr/comparar.py [--gait 20-50-08] [--w_b 1 5 10 20] [--speeds 1 0.5]

Desde simulacion/ (solo CPU). Necesita analisis/dimensionamiento_rr/results/gait_<gait>.npz (dimensionar_rr.py).
Deja en datos/: diseno_b_w*.json (diseños B), seleccion_b.csv (cribado del peso de par de B), resultados_<arq>_v<s>.json
y demanda_<arq>_v<s>.npz. Después: python analisis/mecanismos_rr/build_notebook.py --execute
"""
import argparse
import json

import mujoco
import numpy as np
import pandas as pd

import mecanismos as K

D = K.D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default="20-50-08")
    ap.add_argument("--w_b", nargs="+", type=float, default=[1.0, 5.0, 10.0, 20.0])
    ap.add_argument("--speeds", nargs="+", type=float, default=[1.0, 0.5])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    K.DATOS.mkdir(parents=True, exist_ok=True)
    g = dict(np.load(D.OUT / f"gait_{a.gait}.npz", allow_pickle=True))
    m0 = mujoco.MjModel.from_xml_path(str(D.XML))
    theta = D.plane_angles(g, m0)

    # ---- B: diseño para varios pesos de par y cribado con la carga sin motores ----
    print("== diseño B", flush=True)
    disenos = {w: K.design_b(w, m0, a.workers) for w in a.w_b}
    ID0 = D.inverse(K.build_model(K.ArchC(), None), g, K.STRIDE)
    filas = []
    for w, d in disenos.items():
        tau, om, ok, det = K.demand(K.ArchB(f"B_w{w:g}", "", d), ID0, theta)
        pk = K.FS * np.abs(tau[ok]).max(0)
        rpm = np.abs(om[ok]).max(0) / K.M.RPM
        filas.append(dict(w=w, alcanzable=ok.mean(), suma_picos_FS=pk.sum(), pico_max=pk.max(), rpm_max=rpm.max(),
                          **{f"pico_{k}": pk[i] for i, k in ((0, "fr_a1"), (1, "fr_a2"), (4, "br_a1"), (5, "br_a2"))},
                          **{f"rpm_{k}": rpm[i] for i, k in ((0, "fr_a1"), (1, "fr_a2"), (4, "br_a1"), (5, "br_a2"))}))
    crib = pd.DataFrame(filas)
    valid = crib[(crib["alcanzable"] >= 0.999) & (crib["rpm_max"] <= 600)]
    w_b = float((valid if len(valid) else crib).sort_values("suma_picos_FS").iloc[0]["w"])
    crib["elegido"] = crib["w"] == w_b
    crib.to_csv(K.DATOS / "seleccion_b.csv", index=False)
    print(crib.round(2).to_string(), flush=True)

    archs = [K.ArchA("A_actual", "A actual: 2 RR secundarios (v140, el del XML)", D.GC.RESULTS_DIR / "linkage_v140.csv"),
             K.ArchA("A_par", "A par: 2 RR secundarios rediseñados para par",
                     D.OUT / "mecanismo" / "linkage_combo_5_10.csv"),
             K.ArchB("B", f"B: rodilla directa + 1 RR al metatarso (w={w_b:g})", disenos[w_b]),
             K.ArchC()]
    for speed, arch in [(speed, arch) for speed in a.speeds for arch in archs]:
        print(f"== {arch.label}, velocidad x{speed:g}", flush=True)
        r = K.run(arch, g, theta, speed)
        tag = f"{arch.name}_v{speed:g}"
        np.savez_compressed(K.DATOS / f"demanda_{tag}.npz", tau=r["tau"].astype(np.float32),
                            om=r["om"].astype(np.float32), det=r["det"].astype(np.float32), acts=np.array(K.ACTS))
        out = dict(nombre=arch.name, etiqueta=arch.label, actuadores=list(arch.act_labels), velocidad=speed,
                   gait=a.gait, alcanzable=r["alcanzable"], totales=r["totales"],
                   hist=r["hist"].to_dict(orient="records"),
                   sel=r["sel"].reset_index(names="actuador").to_dict(orient="records"),
                   energia=r["energia"].reset_index().to_dict(orient="records"))
        (K.DATOS / f"resultados_{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    print("listo", K.DATOS)


if __name__ == "__main__":
    main()
