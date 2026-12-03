"""
Rediseño del mecanismo de barras RR con prioridad al par, y su evaluación con el dimensionamiento al estilo RRR.

    python analisis/dimensionamiento_rr/redisenar_mecanismo.py [--w_torque 1 5 20] [--workers 16]

Desde simulacion/. Solo CPU. Necesita las marchas y demandas de dimensionar_rr.py (results/gait_*.npz,
results/demanda_*.npz).

Qué cambia respecto al diseño vigente (geometry_opt/results/linkage_v140.csv, el del XML RR):
- Pares: de las marchas RR (20-50-08 y 17-37-28, las dos patas de cada par: FR+FL para el diseño delantero,
  BR+BL para el trasero), en vez de la marcha RRR v140. Rango nominal (linkage.make_problem: extremos de las
  muestras): la referencia RR y las muestras de las marchas que caen dentro de la unión de la caja de la referencia y
  la del diseño vigente (las marchas de los agentes se salen por delante y ninguna geometría cubre su caja entera).
  Ojo: el resultado es más chico que el rango del diseño vigente (p. ej. tibia delantera 28° frente a 42°).
  Los pares de rodilla y tobillo son los de la dinámica inversa del modelo entrenado (r en esas articulaciones).
- El peso del término de par de linkage.cost (amplificación del par de la articulación en la manivela) se barre:
  w_torque = 1 es el valor de geometry_opt; los demás términos (l4, largo, offsets, rango) no cambian.
Por cada w_torque: barrido (f1, f2) con evolución diferencial (linkage.design_leg), diseño elegido por
linkage.select_best, y evaluación con dimensionar_rr (variante "diseño": demanda de las manivelas por el Jacobiano
del mecanismo nuevo y lazo de masas con tubos de PLA). Las barras del modelo de dinámica inversa siguen siendo las
del XML actual (pesan ~0.4 kg en total; el par de rodilla/tobillo no las incluye).

Salidas en results/mecanismo/: linkage_w<w>.csv (formato de geometry_opt, lo lee make_rr_xml si se copia),
caché del barrido, lazo_*/seleccion_* por agente y resumen.md.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dimensionar_rr as D                                   # noqa: E402
from geometry_opt import catalog as CAT                      # noqa: E402
from geometry_opt import config as GC                         # noqa: E402
from geometry_opt import linkage as LK                        # noqa: E402

OUT = D.OUT / "mecanismo"
TAGS = ("20-50-08", "17-37-28")
STRIDE = 2                                                    # el de demanda_*.npz
GROUPS = {"fr": ("fr", "fl"), "br": ("br", "bl")}
REF = D.SIM / "seneca_loco/data/processed_data/trajectory_adapted_rr_1p40.npz"


def datos_pata(m0, group):
    """Ángulos de plano (N, 2) de tibia y metatarso y pares (N, 2) de rodilla y tobillo de las marchas RR."""
    ang, tau = [], []
    for tag in TAGS:
        g = np.load(D.OUT / f"gait_{tag}.npz")
        d = np.load(D.OUT / f"demanda_{tag}.npz")
        idx = np.arange(0, len(g["qpos"]), STRIDE)
        for leg in GROUPS[group]:
            i = D.LEGS.index(leg)
            ang.append(LK.plane_angles(m0, g["qpos"][idx], leg, True))
            tau.append(d["tau_q"][:, 2 * i:2 * i + 2])
    from loco_mujoco.trajectory.dataclasses import Trajectory
    qref = np.asarray(Trajectory.load(str(REF)).data.qpos)[::5]
    aref = np.vstack([LK.plane_angles(m0, qref, leg, True) for leg in GROUPS[group]])
    # filtro: solo las muestras de la marcha dentro de la unión de la caja de la referencia y la del diseño vigente
    # (las marchas de los agentes se salen mucho por delante -tibia hasta +8°- y ninguna geometría cubre su caja).
    # El rango nominal que exige linkage.make_problem son los extremos de lo que queda (más la referencia), así que
    # resulta más chico que el del diseño vigente.
    v = pd.read_csv(GC.RESULTS_DIR / "linkage_v140.csv").set_index("leg").loc[group.upper()]
    lo = np.minimum(aref.min(0), np.radians([v["theta1_min_deg"], v["theta2_min_deg"]]))
    hi = np.maximum(aref.max(0), np.radians([v["theta1_max_deg"], v["theta2_max_deg"]]))
    ang, tau = np.vstack(ang), np.vstack(tau)
    dentro = ((ang >= lo) & (ang <= hi)).all(1)
    print(f"  [{group}] caja {np.degrees(lo).round(1)} .. {np.degrees(hi).round(1)} deg; muestras de marcha dentro: "
          f"{dentro.mean():.1%}", flush=True)
    return np.vstack([ang[dentro], aref]), np.vstack([tau[dentro], np.zeros((len(aref), 2))])


def disenar(w, m0, workers):
    p = GC.linkage_params()
    p["weights"]["torque"] = float(w)
    res, rows = {}, []
    for group in GROUPS:
        ang, tau = datos_pata(m0, group)
        R1, R2 = LK.leg_lengths(m0, group)
        prob = LK.make_problem(group.upper(), R1, R2, ang, p["l_max"]["front" if group[0] == "f" else "back"], p, tau)
        r = LK.design_leg(prob, workers, OUT / f"linkage_w{w:g}_{group}.npz")
        r["trajectory"] = LK.check_trajectory(r, ang)
        res[group] = r
        rows.append(dict(LK.summary_row(r, f"rr_w{w:g}"), gait_reached_pct=100 * r["trajectory"][0],
                         gait_no_overlap_pct=100 * r["trajectory"][1]))
    csv = OUT / f"linkage_w{w:g}.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv, rows


def evaluar(csv, catalog, m0, tag_w):
    lk = D.design_linkage(csv)
    out = {}
    for tag in TAGS:
        g = dict(np.load(D.OUT / f"gait_{tag}.npz", allow_pickle=True))
        theta = D.plane_angles(g, m0)
        r = D.loop(g, "diseño", catalog, lk, theta, STRIDE, log=lambda s: print(f"  {tag}" + s))
        r["hist"].to_csv(OUT / f"lazo_{tag}_{tag_w}.csv", index=False)
        r["sel"].to_csv(OUT / f"seleccion_{tag}_{tag_w}.csv", index=False)
        # demanda en la iteración 0 (modelo entrenado, 6 kg) con este mecanismo
        tau0, om0, det0, ok = D.design_demand(D.inverse(D.build_model(None), g, STRIDE), theta, lk)
        out[tag] = dict(r=r, dem0=D.demand_table(tau0[ok], om0[ok], g, None), det=np.abs(det0[ok]).min(0),
                        alcanzable=ok.mean())
        print(f"  {tag}: muestras alcanzables {ok.mean():.1%}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w_torque", nargs="+", type=float, default=[1.0, 5.0, 10.0, 20.0])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--combos", nargs="*", default=["5:20", "5:10"],
                    help="FR de un peso y BR de otro, p. ej. 5:20 (deben estar en --w_torque)")
    ap.add_argument("--evaluar", nargs="*", default=None, help="solo estos nombres (p. ej. 'combo 5:20')")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    m0 = mujoco.MjModel.from_xml_path(str(D.XML))
    catalog = CAT.load()
    resultados = {"actual (v140)": (GC.RESULTS_DIR / "linkage_v140.csv", None)}
    for w in a.w_torque:
        print(f"== w_torque {w:g}", flush=True)
        csv, rows = disenar(w, m0, a.workers)
        resultados[f"w_torque {w:g}"] = (csv, rows)
    for c in a.combos:
        wf, wb = (float(x) for x in c.split(":"))
        df = pd.concat([pd.read_csv(OUT / f"linkage_w{wf:g}.csv").query("leg == 'FR'"),
                        pd.read_csv(OUT / f"linkage_w{wb:g}.csv").query("leg == 'BR'")])
        csv = OUT / f"linkage_combo_{wf:g}_{wb:g}.csv"
        df.to_csv(csv, index=False)
        resultados[f"combo {c}"] = (csv, None)
    if a.evaluar:
        resultados = {k: v for k, v in resultados.items() if k in a.evaluar}
    L = ["# Rediseño del mecanismo RR con prioridad al par", "",
         "Generado por `redisenar_mecanismo.py`. Variante \"diseño\" de `dimensionar_rr.py` con cada mecanismo.", ""]
    for nombre, (csv, rows) in resultados.items():
        print(f"== evaluación: {nombre}", flush=True)
        tag_w = nombre.replace(" ", "").replace("(", "").replace(")", "").replace(":", "-")
        ev = evaluar(csv, catalog, m0, tag_w)
        df = pd.read_csv(csv)
        cols = ["leg", "l1", "l2", "l3", "l4", "dx", "dy", "f1", "f2", "a3_deg", "rr1_branch", "extended_range_pct",
                "torque_amplification"] + [c for c in ("gait_reached_pct", "gait_no_overlap_pct") if c in df]
        L += [f"## {nombre}", "", D.md(df[cols].round(4), False), ""]
        for tag, e in ev.items():
            h = e["r"]["hist"]
            L += [f"**{tag}**: muestras alcanzables {e['alcanzable']:.1%}; masa final {h['masa_siguiente_kg'].iloc[-1]:.2f} kg "
                  f"({'convergió' if e['r']['converged'] else 'NO convergió'}); |det G| mín por pata "
                  f"{np.round(e['det'], 3).tolist()}", "",
                  "Demanda a 6 kg (modelo entrenado, sin motores):", "", D.md(e["dem0"].round(1)), "",
                  D.md(h.round(3), False), "",
                  D.md(e["r"]["sel"][["joint", "model", "mass", "peak", "nominal", "speed", "req_peak", "req_nominal",
                                      "req_speed", "feasible", "binding"]].round(1), False), ""]
        (OUT / "resumen.md").write_text("\n".join(L))
    print("escrito", OUT / "resumen.md")


if __name__ == "__main__":
    main()
