"""
Genera los datos de energia_rr.ipynb (necesita la GPU: MJWarp). Desde simulacion/:

    python analisis/energia_rr/preparar_datos.py --agent <pkl del agente TF> [--run <id wandb>] [--solo a,b,...]

Pasos (cada uno se salta si su archivo ya existe, salvo --force):
  nominal   rollout_tf_nominal.npz     agente TF en el modelo nominal (motores sin masa, ctrlrange 120 / 32 N·m)
  x436      rollout_tf_x436.npz        agente TF con los 8 motores X4-36-L (masa en el torso, par <= 30 N·m)
  base      rollout_1737_nominal.npz   agente anterior 17-37-28 (control por par) en el modelo nominal
  lazo      lazo_go.json + rollout_go_iter*.npz         selección de geometry_opt en lazo cerrado
  curva     lazo_go_curva.json + rollout_go_curva_iter*.npz   ídem, refinada con la envolvente de la curva
  wandb     wandb_<run>.csv, wandb_17-37-28.csv          curvas de entrenamiento
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATOS = HERE / "datos"
SENECA = HERE.parents[1] / "seneca_loco"
AGENT_1737 = SENECA / "artifacts/trained_agents_rr/2026-11-04/17-37-28/PPOJax_final.pkl"
WANDB_PROJECT = "ca-tovar2-universidad-de-los-andes/deepmimic_senecabot_rr"


def wandb_history(run_id, out):
    import wandb
    api = wandb.Api()
    h = api.run(f"{WANDB_PROJECT}/{run_id}").history(samples=5000, pandas=True)
    h.to_csv(out, index=False)


def wandb_run_of(agent_dir):
    runs = sorted((Path(agent_dir) / "wandb").glob("run-*"))
    return runs[-1].name.split("-")[-1] if runs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--solo", default="nominal,x436,base,lazo,curva,wandb")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wandb_extra", nargs="*", default=["2026-11-11/06-43-54", "2026-11-11/08-21-19"],
                    help="otras corridas (fecha/hora en trained_agents_rr) cuya historia de wandb se exporta")
    ap.add_argument("--n_envs", type=int, default=32)
    ap.add_argument("--n_steps", type=int, default=1000)
    a = ap.parse_args()
    DATOS.mkdir(exist_ok=True)
    pasos = a.solo.split(",")
    need = lambda f: a.force or not (DATOS / f).exists()
    import rollout as R
    import seleccion as S
    if "nominal" in pasos and need("rollout_tf_nominal.npz"):
        o = R.rollout(a.agent, None, a.n_envs, a.n_steps); R.save(DATOS / "rollout_tf_nominal.npz", o)
        print("nominal", R.resumen(o), flush=True)
    if "x436" in pasos and need("rollout_tf_x436.npz"):
        o = R.rollout(a.agent, R.parse_motors("X4-36-L"), a.n_envs, a.n_steps); R.save(DATOS / "rollout_tf_x436.npz", o)
        print("x436", R.resumen(o), flush=True)
    if "base" in pasos and need("rollout_1737_nominal.npz"):
        o = R.rollout(AGENT_1737, None, a.n_envs, a.n_steps); R.save(DATOS / "rollout_1737_nominal.npz", o)
        print("17-37-28", R.resumen(o), flush=True)
    if "lazo" in pasos and need("lazo_go.json"):
        S.lazo(a.agent, 5, a.n_envs, a.n_steps, curva=False, tag="go")
    if "curva" in pasos and need("lazo_go_curva.json"):
        S.lazo(a.agent, 5, a.n_envs, a.n_steps, curva=True, tag="go_curva")
    if "wandb" in pasos:
        rid = wandb_run_of(Path(a.agent).parent)
        if rid and need(f"wandb_{Path(a.agent).parent.name}.csv"):
            wandb_history(rid, DATOS / f"wandb_{Path(a.agent).parent.name}.csv")
        for d in [AGENT_1737.parent] + [SENECA / "artifacts/trained_agents_rr" / x for x in a.wandb_extra]:
            rid0 = wandb_run_of(d)
            if rid0 and need(f"wandb_{d.name}.csv"):
                try:
                    wandb_history(rid0, DATOS / f"wandb_{d.name}.csv")
                except Exception as e:                   # noqa: BLE001  (la corrida pudo haberse borrado)
                    print(f"wandb {d.name}:", e)


if __name__ == "__main__":
    main()
