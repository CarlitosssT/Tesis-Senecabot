"""
Modelo eléctrico de los actuadores MyActuator a partir de sus curvas características
(`catalogo_myactuator/curvas/<motor>.csv`) y del catálogo (`motors_MyActuator_Series_L_H_X.csv`).

Para cada motor con curva completa (columnas `input_power_W`), las pérdidas medidas en el ensayo del fabricante,
P_loss = P_in - P_out, se ajustan por mínimos cuadrados a

    P_loss(tau) = P0 + c_cu * tau^2            (tau = par a la salida [N·m])

- c_cu * tau^2 son las pérdidas de cobre (I ∝ tau, P = R I^2): dependen solo de la corriente, así que valen a
  cualquier velocidad y también con el motor quieto sosteniendo carga.
- P0 son las pérdidas en vacío **a la velocidad del ensayo** (fricción del reductor, hierro, electrónica). El ensayo
  no separa la parte que depende de la velocidad de la que no (electrónica en reposo). Se parametriza con
  `beta` = fracción de P0 que es constante (en reposo):
        P0(omega) = P0 * (beta + (1 - beta) * |omega| / omega_test)
  beta = 0 (por defecto) supone que toda la pérdida en vacío es fricción ∝ velocidad (cota baja);
  beta = 1 la supone constante también con el motor quieto (cota alta). El notebook muestra ambas.

Potencia eléctrica en un punto de operación (tau, omega) de la salida:

    P_el = tau * omega + c_cu * tau^2 + P0(omega)

Si P_el < 0 el motor frena y devuelve energía. Se reportan dos casos: con regeneración (la energía devuelta se
recupera en el bus) y sin ella (se disipa: P_el se recorta a 0), que es el caso habitual sin bus regenerativo.

Envolvente par-velocidad (cuadrante motor, tau * omega > 0): |omega| <= omega_max(|tau|), recta desde la velocidad
en vacío del catálogo (tau = 0) hasta el último punto de la curva (par máximo ensayado), prolongada hasta el par de
pico; |tau| <= par de pico. En frenado solo se exige el par de pico (la fem ayuda a imponer la corriente).
Límite térmico: par RMS <= par nominal.

Par de salida (`par_salida`). El XML RR hereda del modelo RRR un amortiguamiento de 1.5 N·m·s/rad y una fricción
de 0.2 N·m en las articulaciones de las manivelas (clase `senecabot`). `actuator_force` es el par que vence también
eso; con el control por G(s) ese amortiguamiento es la fricción interna del motor (ya contenida en la G(s) medida y
en las pérdidas en vacío P0 de la curva), así que el par en la salida del motor es
    tau_salida = actuator_force - (b * omega + f * sign(omega)).
Contarlo como carga duplicaría la fricción (es ~60 % de la potencia mecánica de la marcha). Las rodillas y los
tobillos pasivos conservan su amortiguamiento: es carga del mecanismo.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                       # .../simulacion
CATALOGO = ROOT / "catalogo_myactuator"
RPM = 2 * np.pi / 60


def _catalogo_crudo():
    df = pd.read_csv(CATALOGO / "motors_MyActuator_Series_L_H_X.csv", sep=";", decimal=",", encoding="utf-8-sig",
                     na_values=["N/A"])
    df["motor_name"] = df["motor_name"].str.strip()
    df["model"] = df["motor_name"].str.replace("MyActuator ", "", regex=False).str.split(" ").str[0]
    return df.rename(columns={"rated_voltage_A": "rated_current_A"})


@dataclass
class Motor:
    model: str
    mass: float              # kg
    peak: float              # N·m
    nominal: float           # N·m
    no_load_rpm: float       # rpm a la tensión nominal
    voltage: float           # V (bus del ensayo)
    curve: pd.DataFrame
    P0: float                # W, pérdidas en vacío a omega_test
    c_cu: float              # W / (N·m)^2
    omega_test: float        # rad/s, velocidad media del ensayo
    fit_r2: float
    env_slope: float         # rad/s por N·m (pendiente de la envolvente, <= 0)

    def omega_max(self, tau):
        """Velocidad máxima [rad/s] en el cuadrante motor para |tau|."""
        w = self.no_load_rpm * RPM + self.env_slope * np.abs(tau)
        return np.maximum(w, 0.0)

    def p_loss(self, tau, omega, beta=0.0):
        return self.c_cu * tau ** 2 + self.P0 * (beta + (1 - beta) * np.abs(omega) / self.omega_test)

    def p_el(self, tau, omega, beta=0.0):
        return tau * omega + self.p_loss(tau, omega, beta)

    def efficiency_map(self, tau, omega, beta=0.0):
        """Eficiencia en el cuadrante motor (P_out / P_in)."""
        pout = np.abs(tau * omega)
        return pout / (pout + self.p_loss(tau, omega, beta))


def load_motor(model):
    cat = _catalogo_crudo()
    row = cat[cat["model"] == model]
    assert len(row) == 1, f"{model}: {len(row)} filas en el catálogo"
    row = row.iloc[0]
    cf = row["characteristic_curve_file"]
    assert isinstance(cf, str) and cf, f"{model} no tiene curva característica"
    cu = pd.read_csv(CATALOGO / cf)
    assert "input_power_W" in cu and cu["input_power_W"].notna().all(), f"{model}: la curva no trae P_in"
    tau = cu["torque_Nm"].to_numpy()
    w = cu["speed_rpm"].to_numpy() * RPM
    ploss = cu["input_power_W"].to_numpy() - tau * w
    A = np.c_[np.ones_like(tau), tau ** 2]
    (P0, c_cu), *_ = np.linalg.lstsq(A, ploss, rcond=None)
    pred = A @ np.array([P0, c_cu])
    r2 = 1 - np.sum((ploss - pred) ** 2) / np.sum((ploss - ploss.mean()) ** 2)
    nl = float(row["no_load_speed_rpm"]) if pd.notna(row["no_load_speed_rpm"]) else float(cu["speed_rpm"].max())
    nl = max(nl, float(cu["speed_rpm"].max()))
    i_last = int(np.argmax(tau))
    slope = (cu["speed_rpm"].iloc[i_last] - nl) * RPM / tau[i_last]
    return Motor(model=model, mass=float(row["motor_mass_kg"]), peak=float(row["peak_torque_Nm"]),
                 nominal=float(row["nominal_torque_Nm"]), no_load_rpm=nl, voltage=float(cu["voltage_V"].mean()),
                 curve=cu, P0=float(P0), c_cu=float(c_cu), omega_test=float(np.mean(w)), fit_r2=float(r2),
                 env_slope=float(min(slope, 0.0)))


def amortiguamiento_xml(acts, xml=None):
    """(b [N·m·s/rad], f [N·m]) de las articulaciones `<act>_joint` en el XML RR (mujoco en CPU)."""
    import mujoco
    xml = xml or ROOT / "seneca_loco/simulation/assets/xml/senecabot_loco_rr.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    dof = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{a}_joint")] for a in acts]
    return m.dof_damping[dof].copy(), m.dof_frictionloss[dof].copy()


def par_salida(o):
    """Pone en o["tau"] el par en la salida del motor (sin el amortiguamiento/fricción del XML, ver arriba) y guarda
    el simulado en o["tau_sim"]. Idempotente."""
    if "tau_sim" in o:
        return o
    b, f = amortiguamiento_xml(list(o["acts"]))
    o["tau_sim"] = o["tau"]
    o["tau"] = o["tau"] - (b * o["omega"] + f * np.sign(o["omega"]))
    o["damping_b"], o["damping_f"] = b, f
    return o


def motores_con_curva(incluir_descontinuados=False):
    """Modelos del catálogo con curva característica completa (incluye P_in): los que se pueden evaluar. Sin los
    descontinuados (columna `discontinued` del catálogo) salvo incluir_descontinuados=True."""
    cat = _catalogo_crudo()
    if not incluir_descontinuados and "discontinued" in cat:
        cat = cat[cat["discontinued"].astype(str).str.strip().str.lower() != "yes"]
    out = []
    for _, r in cat.iterrows():
        cf = r["characteristic_curve_file"]
        if isinstance(cf, str) and cf:
            cu = pd.read_csv(CATALOGO / cf)
            if "input_power_W" in cu and cu["input_power_W"].notna().all():
                out.append(r["model"])
    return out


def analizar(tau, omega, motor, dt, alive=None, beta=0.0):
    """Métricas de un actuador para series tau, omega [T, n_envs] (salida del motor) muestreadas cada dt.
    `alive` [T, n_envs] enmascara los pasos tras una caída. Devuelve un dict de escalares."""
    if alive is None:
        alive = np.ones_like(tau, dtype=bool)
    t, w = tau[alive], omega[alive]
    pm = t * w
    pel = motor.p_el(t, w, beta)
    motoring = pm > 0
    wmax = motor.omega_max(t)
    over_speed = motoring & (np.abs(w) > wmax)
    over_peak = np.abs(t) > motor.peak
    T_total = alive.sum() * dt / alive.shape[1]           # s por entorno (promedio)
    n = alive.sum()
    return dict(
        motor=motor.model,
        tau_max=float(np.abs(t).max()), tau_rms=float(np.sqrt(np.mean(t ** 2))),
        tau_p99=float(np.percentile(np.abs(t), 99)),
        omega_max_rpm=float(np.abs(w).max() / RPM), omega_p99_rpm=float(np.percentile(np.abs(w), 99) / RPM),
        omega_rms_rpm=float(np.sqrt(np.mean(w ** 2)) / RPM),
        P_mech_pos=float(np.mean(np.maximum(pm, 0))), P_mech_neg=float(np.mean(np.minimum(pm, 0))),
        P_mech_net=float(np.mean(pm)),
        P_cu=float(np.mean(motor.c_cu * t ** 2)),
        P_noload=float(np.mean(motor.P0 * (beta + (1 - beta) * np.abs(w) / motor.omega_test))),
        P_el_regen=float(np.mean(pel)), P_el_noregen=float(np.mean(np.maximum(pel, 0))),
        P_el_peak=float(pel.max()),
        frac_braking=float(np.mean(pm < 0)),
        frac_over_speed=float(over_speed.mean()), frac_over_peak=float(over_peak.mean()),
        frac_over_nominal=float(np.mean(np.abs(t) > motor.nominal)),
        rms_over_nominal=float(np.sqrt(np.mean(t ** 2)) / motor.nominal),
        peak_util=float(np.abs(t).max() / motor.peak),
        speed_util=float(np.percentile(np.abs(w), 99) / (motor.no_load_rpm * RPM)),
        eff_motoring=float(np.sum(np.maximum(pm, 0)[motoring]) / max(np.sum(pel[motoring]), 1e-9)),
        T_per_env=float(T_total), n_samples=int(n),
    )
