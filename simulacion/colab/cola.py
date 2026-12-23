"""
cola.py — manejar desde el portátil los trabajos que ejecuta el cuaderno trabajador.ipynb en Google Colab, a través de la
carpeta senecabot/ de Google Drive (en Windows, G:\\My Drive\\senecabot; desde WSL se accede con powershell.exe).

    python colab/cola.py paquete                          # rehace el paquete y lo sube si cambió
    python colab/cola.py entrenar NOMBRE --init 2026-11-23/15-53-56 [--lr 3e-5] [--pasos 60e6]
                         [--config conf_rr_apar_lazo0x400] [--set clave=valor ...] [--robustez nominal actuador ...]
    python colab/cola.py robustez NOMBRE --grupos nominal inercia ...   # solo la prueba de robustez de un agente de Colab
    python colab/cola.py estado [--lineas 15]             # latido del trabajador, trabajos y final del registro
    python colab/cola.py esperar ID                       # termina cuando el trabajo acaba (para vigilarlo en segundo plano)
    python colab/cola.py cancelar ID
    python colab/cola.py traer NOMBRE                     # agente, evaluación y robustez a seneca_loco/artifacts/...

--init: un agente local (fecha/hora dentro de trained_agents_rr, va en el paquete) o colab/<nombre> (uno entrenado en Colab,
se lee de Drive). Variable COLA_DIR: usar una carpeta local en vez de Drive (pruebas).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
PAQUETE = HERE / "senecabot_colab.tar.gz"
NUBE_WIN = r"G:\My Drive\senecabot"
CONTENT = "/content/senecabot"                       # dónde queda el paquete en Colab
DRIVE_COLAB = "/content/drive/MyDrive/senecabot"
AGENTES = "seneca_loco/artifacts/trained_agents_rr"


def wsl_a_win(p):
    return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True, check=True).stdout.strip()


class Nube:
    """Archivos de la carpeta senecabot/ de Drive. Rutas relativas con '/'."""

    def __init__(self):
        self.local = Path(os.environ["COLA_DIR"]) if os.environ.get("COLA_DIR") else None

    def _ps(self, script, timeout=300):
        r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                        "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); " + script], cwd="/mnt/c",
                           capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"powershell: {r.stderr.strip() or r.stdout.strip()}")
        return r.stdout.replace("\r", "")

    def _win(self, rel):
        return NUBE_WIN + "\\" + rel.replace("/", "\\")

    def subir(self, local, rel):
        if self.local:
            dst = self.local / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(local).read_bytes())
            return
        w = self._win(rel)
        self._ps(f'New-Item -ItemType Directory -Force -Path (Split-Path -LiteralPath "{w}") | Out-Null; '
                 f'Copy-Item -LiteralPath "{wsl_a_win(local)}" -Destination "{w}" -Force')

    def escribir(self, rel, texto):
        tmp = HERE / ".cola_tmp"
        tmp.mkdir(exist_ok=True)
        f = tmp / Path(rel).name
        f.write_text(texto, encoding="utf8")
        self.subir(f, rel)
        f.unlink()

    def leer(self, rel):
        """Texto del archivo, o None si no existe."""
        if self.local:
            p = self.local / rel
            return p.read_text(encoding="utf8", errors="replace") if p.exists() else None
        w = self._win(rel)
        out = self._ps(f'if (Test-Path -LiteralPath "{w}") {{ "SI"; [IO.File]::ReadAllText("{w}") }} else {{ "NO" }}')
        return out[3:] if out.startswith("SI\n") else None

    def listar(self, rel):
        if self.local:
            p = self.local / rel
            return sorted(x.name for x in p.iterdir()) if p.exists() else []
        w = self._win(rel)
        out = self._ps(f'if (Test-Path -LiteralPath "{w}") {{ Get-ChildItem -LiteralPath "{w}" -Name }}')
        return sorted(x for x in out.splitlines() if x)

    def md5(self, rel):
        if self.local:
            p = self.local / rel
            return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
        w = self._win(rel)
        out = self._ps(f'if (Test-Path -LiteralPath "{w}") {{ (Get-FileHash -LiteralPath "{w}" -Algorithm MD5).Hash }}').strip()
        return out.lower() or None

    def bajar_carpeta(self, rel, destino):
        destino = Path(destino)
        destino.mkdir(parents=True, exist_ok=True)
        if self.local:
            import shutil
            shutil.copytree(self.local / rel, destino, dirs_exist_ok=True)
            return
        self._ps(f'Copy-Item -Path "{self._win(rel)}\\*" -Destination "{wsl_a_win(destino)}" -Recurse -Force')


def md5_local(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def paquete(nube, rehacer=True):
    if rehacer:
        subprocess.run(["bash", str(HERE / "empaquetar.sh")], check=True)
    m = md5_local(PAQUETE)
    if nube.md5("senecabot_colab.tar.gz") != m:
        print(f"subiendo paquete {m[:8]} ...", flush=True)
        nube.subir(PAQUETE, "senecabot_colab.tar.gz")
        assert nube.md5("senecabot_colab.tar.gz") == m, "el paquete en Drive no coincide con el local"
    print(f"paquete {m[:8]} en Drive")
    return m


def ruta_init(init):
    if init.startswith("colab/"):
        return f"{DRIVE_COLAB}/agentes/{init}/PPOJax_final.pkl"
    p = SIM / AGENTES / init / "PPOJax_final.pkl"
    assert p.exists(), f"no existe {p}"
    return f"{AGENTES.removeprefix('seneca_loco/')}/{init}/PPOJax_final.pkl"     # relativa a seneca_loco, va en el paquete


def paso_robustez(nombre, grupos):
    return dict(args=["analisis/robustez/robustez.py", "--agent", f"colab/{nombre}", "--grupos", *grupos], cwd="")


def copia_robustez(nombre):
    return [f"analisis/robustez/datos/colab_{nombre}.json", f"robustez/colab_{nombre}.json"]


def encolar(nube, nombre, trabajo):
    tid = f"t_{datetime.now().strftime('%m%d-%H%M%S')}_{nombre}"
    trabajo = dict(creado=datetime.now(timezone.utc).isoformat(timespec="seconds"), nombre=nombre, **trabajo)
    nube.escribir(f"cola/{tid}.json", json.dumps(trabajo, indent=1, ensure_ascii=False))
    print(f"encolado {tid}")
    for p in trabajo["pasos"]:
        print("   ", " ".join(map(str, p["args"])))
    return tid


def cmd_entrenar(a, nube):
    if f"{a.nombre}" in nube.listar("agentes/colab") and not a.forzar:
        sys.exit(f"ya existe agentes/colab/{a.nombre} en Drive (usa otro nombre o --forzar)")
    m = paquete(nube, not a.sin_rehacer)
    run = f"{CONTENT}/{AGENTES}/colab/{a.nombre}"
    pasos = [dict(args=["simulation/training/train.py", "--config-name", a.config, f"hydra.run.dir={run}",
                        f"finetune.init_agent={ruta_init(a.init)}", f"finetune.experiment.lr={a.lr}",
                        f"finetune.experiment.total_timesteps={int(float(a.pasos))}", *a.set], cwd="seneca_loco"),
             dict(args=["simulation/training/eval_rr.py", "--path", f"{run}/PPOJax_final.pkl"], cwd="seneca_loco")]
    copiar = [[f"{AGENTES}/colab/{a.nombre}", f"agentes/colab/{a.nombre}"]]
    if a.robustez:
        pasos.append(paso_robustez(a.nombre, a.robustez))
        copiar.append(copia_robustez(a.nombre))
    encolar(nube, a.nombre, dict(paquete_md5=m, pasos=pasos, copiar=copiar))


def cmd_robustez(a, nube):
    m = paquete(nube, not a.sin_rehacer)
    # el agente vive en Drive: se copia primero a donde robustez.py lo busca
    traer = dict(args=["-c", "import shutil,sys; shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)",
                       f"{DRIVE_COLAB}/agentes/colab/{a.nombre}", f"{CONTENT}/{AGENTES}/colab/{a.nombre}"], cwd="")
    encolar(nube, f"rob_{a.nombre}", dict(paquete_md5=m, pasos=[traer, paso_robustez(a.nombre, a.grupos)],
                                          copiar=[copia_robustez(a.nombre)]))


def trabajos(nube):
    nombres = nube.listar("cola")
    return sorted(n[:-5] for n in nombres if n.startswith("t_") and n.endswith(".json") and not n.endswith(".fin.json")), set(nombres)


def cmd_estado(a, nube):
    est = nube.leer("cola/estado.json")
    if est is None:
        print("el trabajador nunca ha escrito su latido (¿está abierto trabajador.ipynb en Colab?)")
    else:
        e = json.loads(est)
        hace = (datetime.now(timezone.utc) - datetime.fromisoformat(e["hora"])).total_seconds()
        vivo = "VIVO" if hace < 180 else f"SIN LATIDO desde hace {hace / 60:.0f} min (¿Colab se desconectó?)"
        print(f"trabajador {vivo}; trabajo {e.get('trabajo')} paso {e.get('paso')}\n  última línea: {e.get('ultima_linea', '')[:200]}")
    ids, hay = trabajos(nube)
    for tid in ids:
        fin = nube.leer(f"cola/{tid}.fin.json") if f"{tid}.fin.json" in hay else None
        print(f"  {tid}: {json.loads(fin) if fin else ('cancelando' if f'{tid}.cancelar' in hay else 'pendiente o en curso')}")
    if ids and a.lineas:
        tid = a.id or (json.loads(est).get("trabajo") if est else None) or ids[-1]
        log = nube.leer(f"cola/{tid}.log")
        if log:
            lineas = [l for l in log.splitlines() if "Module " not in l and l.strip()]
            print(f"--- {tid}.log (últimas {a.lineas})\n" + "\n".join(lineas[-a.lineas:]))


def cmd_esperar(a, nube):
    t0 = time.time()
    while True:
        fin = nube.leer(f"cola/{a.id}.fin.json")
        if fin:
            print(f"terminado: {fin}")
            return
        est = nube.leer("cola/estado.json")
        if est:
            e = json.loads(est)
            hace = (datetime.now(timezone.utc) - datetime.fromisoformat(e["hora"])).total_seconds()
            if hace > a.sin_latido * 60:
                sys.exit(f"sin latido desde hace {hace / 60:.0f} min: Colab probablemente se desconectó")
        if a.max_min and time.time() - t0 > a.max_min * 60:
            sys.exit(f"sigue corriendo tras {a.max_min} min; última línea: {json.loads(est).get('ultima_linea', '') if est else ''}")
        time.sleep(a.cada)


def cmd_cancelar(a, nube):
    nube.escribir(f"cola/{a.id}.cancelar", "cancelar")
    print(f"pedido de cancelación para {a.id} (el trabajador lo ve en <= 5 min)")


def cmd_traer(a, nube):
    destino = SIM / AGENTES / "colab" / a.nombre
    nube.bajar_carpeta(f"agentes/colab/{a.nombre}", destino)
    rob = nube.leer(f"robustez/colab_{a.nombre}.json")
    if rob:
        (SIM / "analisis/robustez/datos" / f"colab_{a.nombre}.json").write_text(rob, encoding="utf8")
    ev = destino / "eval_rr.json"
    if ev.exists():
        r = json.loads(ev.read_text())
        print(f"{a.nombre}: caídos {r['envs_fallen']}/{r['n_envs']}, {r['speed_mean']:.3f} m/s, RMS {r['rms_deg_mean']:.2f}°")
    print(f"en {destino}" + (" (+ robustez)" if rob else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("paquete")
    s = sub.add_parser("entrenar")
    s.add_argument("nombre"), s.add_argument("--init", required=True), s.add_argument("--lr", default="3e-5")
    s.add_argument("--pasos", default="60e6"), s.add_argument("--config", default="conf_rr_apar_lazo0x400")
    s.add_argument("--set", nargs="*", default=[], help="overrides de Hydra, p. ej. finetune.experiment.ent_coef=1e-3")
    s.add_argument("--robustez", nargs="*", default=None, help="grupos de robustez.py a correr al final")
    s.add_argument("--forzar", action="store_true"), s.add_argument("--sin_rehacer", action="store_true")
    s = sub.add_parser("robustez")
    s.add_argument("nombre"), s.add_argument("--grupos", nargs="+", required=True), s.add_argument("--sin_rehacer", action="store_true")
    s = sub.add_parser("estado")
    s.add_argument("id", nargs="?"), s.add_argument("--lineas", type=int, default=15)
    s = sub.add_parser("esperar")
    s.add_argument("id"), s.add_argument("--cada", type=int, default=120), s.add_argument("--sin_latido", type=float, default=10)
    s.add_argument("--max_min", type=float, default=None)
    s = sub.add_parser("cancelar")
    s.add_argument("id")
    s = sub.add_parser("traer")
    s.add_argument("nombre")
    a = ap.parse_args(argv)
    nube = Nube()
    if a.cmd == "paquete":
        paquete(nube)
    else:
        globals()[f"cmd_{a.cmd}"](a, nube)


if __name__ == "__main__":
    main()
