"""
contactos.py — qué pieza carga el peso, con qué fricción y cuánto desliza, en una grabación del agente (CPU).

    python analisis/robustez/contactos.py <grabacion.npz>      # q [T, robots, nq], v, u (par de manivela), ab (caída)

Recalcula cada instante con MuJoCo (mj_forward) y pondera por la fuerza normal. En una pisada sin deslizar la velocidad
del punto de contacto es ~0; si es igual a la del tronco, el pie se arrastra con él.
"""
import collections
import sys
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).resolve().parents[2] / "seneca_loco/simulation/assets/xml/senecabot_loco_rr_apar_x436_nd_rigid.xml"


def main(path, t0=40, t1=98):
    m = mujoco.MjModel.from_xml_path(str(XML))
    m.opt.timestep = 5e-4
    d, z = mujoco.MjData(m), np.load(path)
    vivo = np.cumprod(~z["ab"].astype(bool), 0).astype(bool)
    piso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    R, n = collections.defaultdict(list), 0
    for t in range(t0, t1, 2):
        for e in np.where(vivo[t])[0]:
            n += 1
            d.qpos[:], d.qvel[:], d.ctrl[:] = z["q"][t, e], z["v"][t, e], z["u"][t, e]
            mujoco.mj_forward(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                if piso not in c.geom:
                    continue
                g = int(c.geom[1] if c.geom[0] == piso else c.geom[0])
                f, J = np.zeros(6), np.zeros((3, m.nv))
                mujoco.mj_contactForce(m, d, i, f)
                mujoco.mj_jac(m, d, J, None, c.pos, m.geom_bodyid[g])
                Fx = (c.frame.reshape(3, 3).T @ f[:3])[0] * (1 if c.geom[0] == piso else -1)
                leg = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])[:2]
                pieza = "esfera del pie" if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) else "punta del metatarso"
                R["pieza"].append(pieza), R["leg"].append(leg), R["fn"].append(f[0]), R["fx"].append(Fx)
                R["ft"].append(np.hypot(f[1], f[2])), R["v"].append((J @ d.qvel)[0]), R["mu"].append(c.friction[0])
    R, W = {k: np.array(v) for k, v in R.items()}, m.body_mass.sum() * 9.81 * n
    print(f"{n} instantes, tronco a {np.mean(z['v'][t0:t1, :, 0][vivo[t0:t1]]):.3f} m/s, normal total / peso {R['fn'].sum() / W:.2f}, "
          f"|fuerza tangencial| / normal {R['ft'].sum() / R['fn'].sum():.2f}")
    for et, k in [(p, R["pieza"] == p) for p in np.unique(R["pieza"])] + [(f"pata {l}", R["leg"] == l) for l in ("fr", "fl", "br", "bl")] + [("total", R["fn"] > -1)]:
        f, v = R["fn"][k], R["v"][k]
        o = np.argsort(v)
        c = np.cumsum(f[o]) / f.sum()
        q = [v[o][np.searchsorted(c, x)] for x in (0.1, 0.5, 0.9)]
        print(f"  {et:20s} carga {f.sum() / R['fn'].sum():5.1%}  mu {R['mu'][k].mean():.2f}  v del contacto ponderada por carga: media "
              f"{np.sum(f * v) / f.sum():+.3f}, p10/p50/p90 {q[0]:+.2f}/{q[1]:+.2f}/{q[2]:+.2f} m/s  Fx/peso {R['fx'][k].sum() / W:+.3f}  "
              f"en el límite de fricción {np.sum(f[R['ft'][k] > 0.98 * R['mu'][k] * f]) / f.sum():.0%} de la carga")


if __name__ == "__main__":
    main(sys.argv[1])
