"""
identificar_inercia.py — inercia y fricción reflejadas a la salida del motor, a partir de los registros 0x400.

    python myactuator_esp32/sysid/identificar_inercia.py          (desde hardware/; CPU, ~1 min)

G(s) solo relaciona ángulo comandado y medido: no dice cuánto par gasta el motor en acelerar su propio rotor. En el
modo 0x400 el lazo es conocido (myactuator_esp32.set_control_mode), así que se ajusta el modelo físico sin carga

    J q'' = kp (p - q) + kd (v - q') - fc sign(q'),     v = pendiente de la trayectoria (vff = 1), retardo Td

Los registros no traen par ni corriente: solo se identifican kp/J, kd/J y fc/J. Para obtener J hace falta conocer kd.
Se supone kp = 20, kd = 1, vff = 1 (valores por defecto de la GUI; los CSV NO guardan las ganancias). A favor: la razón
kp/kd que sale del ajuste es ~19, y no se le impone; y fc queda cerca de los 0.2 N·m de par de retroceso de la ficha. Otra
pareja con la misma razón escalaría J y fc por igual. Motor: X4-36-L. Resultado (2026-12-21): J ≈ 0.026 kg·m² (0.015-0.029 según el
registro), fc ≈ 0.3 N·m, ajuste 96 %.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ARCHIVOS = {"steps": "ejecucion_steps_0x400.csv", "multisine": "ejecucion_multisine_0x400.csv",
            "chirp": "ejecucion_cihrp_0x400.csv"}
KP, KD = 20.0, 1.0            # supuestas, ver arriba
H = 5e-4                      # paso de integración [s]


def simular(p, tc, c, tm):
    a, b, f, td = p           # kp/J, kd/J, fc/J [deg/s²], Td [s]
    t = np.arange(0, tc[-1] + 0.02, H)
    r = np.interp(t - td, tc, c)
    v = np.interp(t - td, tc[:-1] + np.diff(tc) / 2, np.diff(c) / np.diff(tc))
    q, w, x = np.zeros(len(t)), 0.0, 0.0
    for i in range(len(t)):
        w += H * (a * (r[i] - x) + b * (v[i] - w))
        w = np.sign(w) * max(abs(w) - H * f, 0.0)          # fricción de Coulomb implícita
        x += H * w
        q[i] = x
    return np.interp(tm, t, q)


def ajustar(datos):
    fun = lambda lp: np.concatenate([simular(np.exp(lp), *d[:3]) - d[3] for d in datos])
    sol = least_squares(fun, np.log([800, 40, 600, 0.005]), diff_step=1e-3, max_nfev=25)
    y = np.concatenate([d[3] for d in datos])
    return np.exp(sol.x), 100 * (1 - np.sqrt(2 * sol.cost) / np.linalg.norm(y - y.mean()))


def main():
    D = {}
    for k, f in ARCHIVOS.items():
        d = pd.read_csv(HERE / f)
        D[k] = [d[c].to_numpy() for c in ("t_cmd_s", "cmd_deg", "t_meas_s", "meas_deg")]
    for nombre, datos in [*((k, [v]) for k, v in D.items()), ("todos", list(D.values()))]:
        (a, b, f, td), fit = ajustar(datos)
        print(f"{nombre:10s} ajuste {fit:4.1f} %  kp/kd {a / b:4.1f} (supuesto {KP / KD:g})  Td {td * 1e3:.1f} ms  ->  "
              f"J {KD / b:.4f} kg·m²  fc {np.radians(f) * KD / b:.2f} N·m", flush=True)


if __name__ == "__main__":
    main()
