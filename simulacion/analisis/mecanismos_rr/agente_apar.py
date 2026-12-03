"""
agente_apar.py — selección de motores (lazo masa <-> selección con curvas, como comparar.py) con la marcha de un
agente entrenado EN el modelo A par (senecabot_loco_rr_apar.xml), en vez de la marcha de 20-50-08 (A actual) con las
velocidades escaladas (comparar.py --speeds 0.5: mismo par, velocidad x0.5).

    python analisis/mecanismos_rr/agente_apar.py [--agent 2026-11-20/02-59-27] [--xml-gait <xml>] [--no-cache]

Desde simulacion/ (con SENECA_HOME). La grabación de la marcha usa GPU (MJWarp, una vez; caché en
analisis/dimensionamiento_rr/results/gait_apar_<agente>.npz); el resto es CPU.

Dos variantes de la demanda de las manivelas:
  diseno    par y velocidad de rodilla / tobillo de la marcha llevados a las manivelas por el Jacobiano del mecanismo
            A par en su rama de diseño (= comparar.py, ArchA "A par");
  simulada  las manivelas como se mueven en la simulación (par en la salida del motor, sin el amortiguamiento y la
            fricción seca de manivela del XML; velocidad de la manivela grabada). La política puede llevar las
            manivelas fuera de la rama de diseño o en arcos más amplios que los necesarios.
Salidas en datos/: resultados_A_par_agente_<tag>_<variante>.json y demanda_A_par_agente_<tag>_<variante>.npz.
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

import mecanismos as K

D = K.D
M = K.M
XML_APAR = D.SIM / "seneca_loco/simulation/assets/xml/senecabot_loco_rr_apar.xml"


def usar_xml(xml):
    """dimensionar_rr (grabación, dinámica inversa, build_model de mecanismos) y energia_rr/rollout leen el XML de una
    constante de módulo: se apuntan a `xml`."""
    import rollout as R
    D.XML = Path(xml)
    R.XML = Path(xml)


def usar_xml_apar():
    usar_xml(XML_APAR)


def run_simulada(arch, g, max_iter=10, tol=0.01, log=print):
    """Como mecanismos.run, pero la demanda es la de las manivelas simuladas (ID["tau_out"], ID["omega"])."""
    mass, prev, hist = None, None, []
    for it in range(max_iter):
        m = K.build_model(arch, mass)
        ID = D.inverse(m, g, K.STRIDE)
        tau, om = ID["tau_out"], ID["omega"]
        sel = K.seleccionar(tau, om)
        new_mass = {a: sel[a]["mass"] for a in K.ACTS}
        names = tuple(sel[a]["model"] for a in K.ACTS)
        mb = K.masa_desglose(m, arch, mass)
        M1 = float(K.build_model(arch, new_mass).body_subtreemass[0])
        dm = abs(M1 - mb["total"]) / mb["total"]
        hist.append(dict(iter=it, masa_kg=mb["total"], masa_siguiente_kg=M1, dm=dm,
                         motores=" | ".join(names[0:1] + names[1:2] + names[4:5] + names[5:6]),
                         infactibles=",".join(sorted({a for a in K.ACTS if not sel[a]["feasible"]}))))
        log(f"    [simulada] iter {it}: {mb['total']:.2f} -> {M1:.2f} kg | |tau|max "
            f"{np.round(np.abs(tau).max(0)[[0, 1, 4, 5]], 1).tolist()} | rpm "
            f"{np.round(np.abs(om).max(0)[[0, 1, 4, 5]] / M.RPM).tolist()} | {hist[-1]['motores']}"
            + (f" | infactibles {hist[-1]['infactibles']}" if hist[-1]["infactibles"] else ""))
        if it >= 1 and names == prev and dm <= tol:
            break
        prev, mass = names, new_mass
    converged = names == prev and dm <= tol
    dt = float(g["dt"]) * K.STRIDE
    en = pd.DataFrame([dict(actuador=a, **M.analizar(tau[:, i:i + 1], om[:, i:i + 1], K.motor(sel[a]["model"]), dt))
                       for i, a in enumerate(K.ACTS)]).set_index("actuador")
    v, mfin = float(g["speed"]), mb["total"]
    tot = dict(masa_kg=mfin, v_m_s=v, P_mec_pos_W=en["P_mech_pos"].sum(), P_cobre_W=en["P_cu"].sum(),
               P_vacio_W=en["P_noload"].sum(), P_el_W=en["P_el_noregen"].sum(), P_el_regen_W=en["P_el_regen"].sum())
    tot.update(COT_mec=tot["P_mec_pos_W"] / (mfin * 9.81 * v), COT_el=tot["P_el_W"] / (mfin * 9.81 * v),
               Wh_km=tot["P_el_W"] / v * 1000 / 3600, convergio=bool(converged),
               **{f"masa_{k}": v_ for k, v_ in K.masa_desglose(m, arch, mass).items()})
    return dict(hist=pd.DataFrame(hist), sel=pd.DataFrame(sel).T, tau=tau, om=om, energia=en, totales=tot,
                alcanzable=1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="2026-11-20/02-59-27")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--xml-gait", default=None,
                    help="modelo en el que se entrenó el agente (nombre en seneca_loco/simulation/assets/xml/), si no es el "
                         "A par: se graba la marcha en él (p. ej. senecabot_loco_rr_apar_x436.xml, que ya trae las masas "
                         "de los motores); la dinámica inversa usa siempre el A par sin motores (build_model los agrega)")
    a = ap.parse_args()
    usar_xml(XML_APAR.parent / a.xml_gait if a.xml_gait else XML_APAR)
    tag = a.agent.replace("2026-", "").replace("/", "_")
    g = D.record_gait(a.agent, f"apar_{tag}", use_cache=not a.no_cache)
    usar_xml_apar()
    print(f"marcha: {g['n_envs']} entornos x {g['n_per_env']} pasos, {float(g['speed']):.3f} m/s, "
          f"masa entrenada {float(g['mass_trained']):.2f} kg", flush=True)
    m0 = mujoco.MjModel.from_xml_path(str(D.XML))
    theta = D.plane_angles(g, m0)
    arch = K.ArchA("A_par", "A par: 2 RR secundarios rediseñados para par", D.OUT / "mecanismo" / "linkage_combo_5_10.csv")
    K.DATOS.mkdir(parents=True, exist_ok=True)
    for variante in ("diseno", "simulada"):
        print(f"== {variante}", flush=True)
        r = K.run(arch, g, theta, 1.0) if variante == "diseno" else run_simulada(arch, g)
        name = f"A_par_agente_{tag}_{variante}"
        np.savez_compressed(K.DATOS / f"demanda_{name}.npz", tau=r["tau"].astype(np.float32),
                            om=r["om"].astype(np.float32), acts=np.array(K.ACTS))
        out = dict(nombre=name, etiqueta=f"{arch.label}; marcha del agente {a.agent} ({variante})",
                   actuadores=list(arch.act_labels), velocidad=1.0, gait=f"apar_{tag}", variante=variante,
                   alcanzable=r["alcanzable"], totales=r["totales"], hist=r["hist"].to_dict(orient="records"),
                   sel=r["sel"].reset_index(names="actuador").to_dict(orient="records"),
                   energia=r["energia"].reset_index().to_dict(orient="records"))
        (K.DATOS / f"resultados_{name}.json").write_text(json.dumps(out, indent=1, default=float))
        sel = r["sel"]
        print(sel[["model", "req_peak", "req_nominal", "req_rpm", "fuera", "feasible"]].round(3).to_string())
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r["totales"].items()}, flush=True)
    print("listo", K.DATOS)


if __name__ == "__main__":
    sys.exit(main())
