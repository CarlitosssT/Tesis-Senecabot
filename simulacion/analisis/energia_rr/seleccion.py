"""
Selección de los motores de las 8 manivelas con el criterio de geometry_opt, cerrando el lazo con la simulación.

    python analisis/energia_rr/seleccion.py --agent <pkl> [--max_iter 5] [--n_envs 32] [--n_steps 1000]

(desde simulacion/). Lazo:
    iter 0: demanda en el modelo nominal (motores sin masa, ctrlrange del XML)
    iter k: motores_k = geometry_opt.motor_selection.select_requirements(demanda_{k-1})
            modelo_k  = XML RR + masa de motores_k en el torso + ctrlrange = par de pico de motores_k
            demanda_k = rollout del agente en modelo_k
    hasta que motores_k == motores_{k-1}.

La demanda de cada manivela es (|tau| p99.9, tau RMS, |omega| p99.9) sobre los pasos vivos. Se usa el percentil
99.9 en vez del máximo porque el PD rígido (kp 3200) da picos de un solo paso en los impactos que no representan
el par que tiene que sostener el motor (el máximo se guarda también en el CSV).

Criterio (geometry_opt/config.py, sin cambios): pico >= FS_TORQUE * |tau|, nominal >= FS_TORQUE * tau_RMS,
velocidad del catálogo >= FS_SPEED * |omega|; el motor más liviano que cumple. Catálogo restringido a los motores con
curva característica completa (motores.motores_con_curva()), para poder hacer después el análisis energético.

Par: el de la salida del motor (`motores.par_salida`: actuator_force menos el amortiguamiento/fricción de las
manivelas del XML, que con G(s) es fricción interna del motor).

Sin motor factible (ninguno del catálogo con curva cumple pico, nominal y velocidad con los FS), geometry_opt se
queda con el más fuerte; aquí se elige el que deja menos muestras fuera de su envolvente par-velocidad
(`mejor_infactible`), marcado `feasible = False`.

Si en un rollout del lazo se cae más de la mitad de los entornos, el lazo se detiene: la política no está entrenada
para la masa añadida y la demanda de un robot que se cae no sirve para elegir motores.

Además, `refinar_con_curva` (paso opcional, --curva): si el motor elegido deja más de MAX_OVER del tiempo fuera
de su envolvente par-velocidad (motores.py), lo cambia por el más liviano que la cumple. Es más estricto que
geometry_opt, que compara la velocidad en vacío con |omega|max sin mirar el par al que se pide esa velocidad.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

from geometry_opt import catalog as CAT, config as GC, motor_selection as MS
import motores as M

DATOS = HERE / "datos"
SIMETRICO = True          # izquierda y derecha llevan el mismo motor (fr/fl, br/bl)


def espejo(acts):
    """Índice del actuador espejo de cada uno (fr <-> fl, br <-> bl)."""
    sw = {"fr": "fl", "fl": "fr", "br": "bl", "bl": "br"}
    acts = list(acts)
    return [acts.index(sw[a[:2]] + a[2:]) for a in acts]


def _muestras(o, i):
    al = o["alive"]
    idx = [i, espejo(o["acts"])[i]] if SIMETRICO else [i]
    return (np.concatenate([o["tau"][..., k][al] for k in idx]),
            np.concatenate([o["omega"][..., k][al] for k in idx]))
PCT = 99.9
MAX_OVER = 0.01           # fracción de muestras admitida fuera de la envolvente (refinar_con_curva)


def catalogo_con_curva():
    cat = CAT.load()
    cat["model"] = cat["model"].str.split(" ").str[0]
    return cat[cat["model"].isin(M.motores_con_curva())].reset_index(drop=True)


def demanda(o):
    """Requisitos por manivela; con SIMETRICO, el máximo de cada par izquierda/derecha."""
    al = o["alive"]
    t, w = o["tau"][al], o["omega"][al]                    # [N, 8]
    d = pd.DataFrame(dict(
        actuator=list(o["acts"]),
        tau_req=np.percentile(np.abs(t), PCT, axis=0), tau_abs_max=np.abs(t).max(0),
        tau_rms=np.sqrt(np.mean(t ** 2, axis=0)),
        omega_req_rpm=np.percentile(np.abs(w), PCT, axis=0) / M.RPM, omega_abs_max_rpm=np.abs(w).max(0) / M.RPM))
    if SIMETRICO:
        mir = espejo(o["acts"])
        for c in d.columns[1:]:
            d[c] = np.maximum(d[c].to_numpy(), d[c].to_numpy()[mir])
    return d


def fuera_de_envolvente(t, w, mot):
    """Fracción de muestras fuera de la envolvente del motor (cuadrante motor: velocidad; cualquiera: pico)."""
    return float(np.mean(((t * w > 0) & (np.abs(w) > mot.omega_max(t))) | (np.abs(t) > mot.peak)))


def mejor_infactible(t, w, cat):
    """Motor del catálogo con menos muestras fuera de su envolvente (empate: el más liviano)."""
    best = None
    for _, r in cat.iterrows():
        mot = M.load_motor(r["model"])
        key = (round(fuera_de_envolvente(t, w, mot), 4), r["motor_mass_kg"])
        if best is None or key < best[0]:
            best = (key, r)
    return best[1], best[0][0]


def seleccionar(dem, cat, o=None):
    sel = pd.DataFrame(MS.select_requirements(cat, list(dem["actuator"]), dem["tau_req"].to_numpy(),
                                              dem["tau_rms"].to_numpy(), dem["omega_req_rpm"].to_numpy()))
    if o is not None:
        sel["fuera_envolvente"] = np.nan
        for i in range(len(sel)):
            t, w = _muestras(o, i)
            if not bool(sel.loc[i, "feasible"]):
                r, frac = mejor_infactible(t, w, cat)
                sel.loc[i, ["model", "mass", "peak", "nominal", "speed"]] = [
                    r["model"], r["motor_mass_kg"], r["peak_torque_Nm"], r["nominal_torque_Nm"], r["speed_rpm"]]
                sel.loc[i, "binding"] = "infactible: mín. fuera de envolvente"
            sel.loc[i, "fuera_envolvente"] = fuera_de_envolvente(t, w, M.load_motor(sel.loc[i, "model"]))
    return sel


def refinar_con_curva(o, sel, cat):
    """Sube cada motor al más liviano (con FS de geometry_opt) cuya envolvente contiene la marcha."""
    al = o["alive"]
    out = sel.copy()
    for i, a in enumerate(o["acts"]):
        if not bool(sel.loc[i, "feasible"]):
            continue                                       # ya es el de menor violación de la envolvente
        t, w = _muestras(o, i)
        cand = cat[(cat["peak_torque_Nm"] >= sel.loc[i, "req_peak"]) & (cat["nominal_torque_Nm"] >= sel.loc[i, "req_nominal"])]
        cand = cand.sort_values(["motor_mass_kg", "peak_torque_Nm"], ascending=[True, False])
        for _, r in cand.iterrows():
            mot = M.load_motor(r["model"])
            over = np.mean((t * w > 0) & (np.abs(w) > mot.omega_max(t)))
            if over <= MAX_OVER:
                if r["model"] != sel.loc[i, "model"]:
                    out.loc[i, ["model", "mass", "peak", "nominal", "speed"]] = [
                        r["model"], r["motor_mass_kg"], r["peak_torque_Nm"], r["nominal_torque_Nm"], r["speed_rpm"]]
                    out.loc[i, "binding"] = "envolvente (curva)"
                    out.loc[i, "fuera_envolvente"] = fuera_de_envolvente(t, w, mot)
                break
    return out


def lazo(agent, max_iter=5, n_envs=32, n_steps=1000, curva=False, tag="sel", log=print):
    import rollout as R
    DATOS.mkdir(exist_ok=True)
    cat = catalogo_con_curva()
    hist, prev = [], None
    motors = None
    for it in range(max_iter + 1):
        o = R.rollout(agent, motors, n_envs, n_steps)
        f = DATOS / f"rollout_{tag}_iter{it}.npz"
        R.save(f, o)
        res = R.resumen(o)
        o = M.par_salida(o)
        dem = demanda(o)
        sel = seleccionar(dem, cat, o)
        if curva:
            sel = refinar_con_curva(o, sel, cat)
        names = tuple(sel["model"])
        hist.append(dict(iter=it, motors_in=None if motors is None else [motors[a] for a in R.ACTS],
                         motors_out=list(names), rollout=f.name, **res,
                         demanda=dem.to_dict("list"), seleccion=sel.to_dict("list")))
        log(f"iter {it}: {res} -> {names}")
        if res["envs_fallen"] > n_envs / 2:
            hist[-1]["estado"] = "no converge: la política se cae con la masa de estos motores"
            log("  lazo detenido: " + hist[-1]["estado"])
            break
        if motors is not None and names == tuple(motors[a] for a in R.ACTS):
            hist[-1]["estado"] = "convergido"
            break
        motors = dict(zip(R.ACTS, names))
    (DATOS / f"lazo_{tag}.json").write_text(json.dumps(hist, indent=1, default=float))
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--max_iter", type=int, default=5)
    ap.add_argument("--n_envs", type=int, default=32)
    ap.add_argument("--n_steps", type=int, default=1000)
    ap.add_argument("--curva", action="store_true", help="refinar la selección con la envolvente de la curva")
    ap.add_argument("--tag", default="sel")
    a = ap.parse_args()
    print(f"FS_TORQUE={GC.FS_TORQUE} FS_SPEED={GC.FS_SPEED} RMS={GC.CHECK_RMS_TORQUE} SPEED={GC.CHECK_SPEED}")
    lazo(a.agent, a.max_iter, a.n_envs, a.n_steps, a.curva, a.tag)
