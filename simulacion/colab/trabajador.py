"""
trabajador.py — ejecuta en Colab los trabajos que se dejan en Google Drive (carpeta senecabot/cola/), para lanzar,
vigilar, cancelar y relanzar entrenamientos desde el portátil sin tocar el cuaderno (colab/cola.py los escribe).

En la carpeta cola/:
  t_<id>.json         trabajo: {"paquete_md5": ..., "pasos": [{"args": [...], "cwd": "seneca_loco"}], "copiar": [[local, drive]]}
  t_<id>.log          salida en vivo (se copia cada ~30 s)
  t_<id>.fin.json     resultado: código de salida, minutos, paso que falló
  t_<id>.cancelar     si aparece, se detiene el trabajo
  estado.json         latido: hora, trabajo en curso, última línea

Los pasos corren con el Python del entorno (/content/venv), desde /content/senecabot/<cwd>. Antes de cada trabajo se
descomprime el paquete si su md5 cambió (y se espera a que Drive tenga el que pide el trabajo). Las rutas de "copiar" son
relativas a /content/senecabot (local) y a la carpeta senecabot de Drive.
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tarfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

POLL_S = 30


def _md5(p, cache={}):
    st = os.stat(p)
    key = (str(p), st.st_size, st.st_mtime)
    if key not in cache:
        h = hashlib.md5()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        cache[key] = h.hexdigest()
    return cache[key]


def _ahora():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _escribir(p, obj):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, p)


class Trabajador:
    def __init__(self, drive, sim, py, env, remontar=None, instalar=None, log=print):
        self.drive, self.sim, self.py, self.env = Path(drive), Path(sim), py, env
        self.cola = self.drive / "cola"
        self.cola.mkdir(parents=True, exist_ok=True)
        self.remontar = remontar or (lambda: None)
        self.instalar = instalar or (lambda: None)       # tras descomprimir un paquete con otro requirements.txt
        self.log = log
        self.md5_extraido = None
        self.req_md5 = None
        self.estado = dict(inicio=_ahora(), trabajo=None, paso=None, ultima_linea="")

    # ---- latido ----
    def latido(self, **k):
        self.estado.update(k, hora=_ahora())
        try:
            _escribir(self.cola / "estado.json", self.estado)
        except OSError as e:                              # Drive ocupado: se reintenta en el siguiente latido
            self.log(f"[trabajador] no pude escribir el latido: {e}")

    # ---- cola ----
    def pendientes(self):
        hechos = {p.name[:-len(".fin.json")] for p in self.cola.glob("t_*.fin.json")}
        return sorted(p for p in self.cola.glob("t_*.json")
                      if not p.name.endswith(".fin.json") and p.stem not in hechos)

    def preparar_paquete(self, md5):
        paq = self.drive / "senecabot_colab.tar.gz"
        if md5 is None or self.md5_extraido == md5:
            return True
        if not paq.exists() or _md5(paq) != md5:
            return False                                  # Drive aún no tiene el paquete que pide el trabajo
        self.log(f"[trabajador] descomprimiendo paquete {md5[:8]}")
        with tarfile.open(paq) as t:
            t.extractall(self.sim.parent, filter="data")
        self.md5_extraido = md5
        req = self.sim / "requirements.txt"
        if req.exists() and _md5(req) != self.req_md5:
            if self.req_md5 is not None:
                self.instalar()
            self.req_md5 = _md5(req)
        return True

    def correr(self, tid, trabajo):
        log_local = self.sim / "cola_logs" / f"{tid}.log"
        log_local.parent.mkdir(exist_ok=True)
        cancelar = self.cola / f"{tid}.cancelar"
        t0, fin = time.time(), dict(codigo=0, inicio=_ahora())
        with open(log_local, "w") as f:
            for i, paso in enumerate(trabajo["pasos"]):
                self.latido(trabajo=tid, paso=i)
                f.write(f"\n===== paso {i}: {' '.join(map(str, paso['args']))}\n"); f.flush()
                p = subprocess.Popen([self.py, *map(str, paso["args"])], cwd=self.sim / paso.get("cwd", ""), env=self.env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

                def leer():
                    for linea in p.stdout:
                        f.write(linea); f.flush()
                        if linea.strip():
                            self.estado["ultima_linea"] = linea.rstrip()[-300:]
                lector = threading.Thread(target=leer, daemon=True)
                lector.start()
                ultimo_remontaje = time.time()
                while p.poll() is None:
                    time.sleep(POLL_S)
                    shutil.copy(log_local, self.cola / f"{tid}.log")
                    self.latido()
                    if time.time() - ultimo_remontaje > 300:          # para ver un .cancelar escrito desde el portátil
                        self.remontar(); ultimo_remontaje = time.time()
                    if cancelar.exists():
                        os.killpg(p.pid, signal.SIGTERM)
                        try:
                            p.wait(60)
                        except subprocess.TimeoutExpired:
                            os.killpg(p.pid, signal.SIGKILL)
                        fin.update(codigo="cancelado", paso=i)
                lector.join(30)
                self.copiar(trabajo)
                if fin["codigo"] == "cancelado":
                    break
                if p.returncode != 0:
                    fin.update(codigo=p.returncode, paso=i)
                    break
        shutil.copy(log_local, self.cola / f"{tid}.log")
        fin.update(minutos=round((time.time() - t0) / 60, 1), fin=_ahora())
        _escribir(self.cola / f"{tid}.fin.json", fin)
        self.log(f"[trabajador] {tid}: {fin}")

    def copiar(self, trabajo):
        for local, nube in trabajo.get("copiar", []):
            a, b = self.sim / local, self.drive / nube
            if a.is_dir():
                shutil.copytree(a, b, dirs_exist_ok=True)
            elif a.exists():
                b.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(a, b)

    def bucle(self, max_vueltas=None):
        vuelta, sin_trabajo = 0, 0
        while max_vueltas is None or vuelta < max_vueltas:
            vuelta += 1
            hecho = False
            for p in self.pendientes():
                try:
                    trabajo = json.loads(p.read_text())
                except (OSError, ValueError):
                    continue                              # a medio sincronizar
                if not self.preparar_paquete(trabajo.get("paquete_md5")):
                    self.latido(trabajo=None, paso=None, ultima_linea=f"esperando el paquete de {p.stem}")
                    continue
                self.log(f"[trabajador] empieza {p.stem}")
                self.correr(p.stem, trabajo)
                self.latido(trabajo=None, paso=None)
                hecho = True
                break
            if not hecho:
                self.latido(trabajo=None, paso=None)
                sin_trabajo += 1
                time.sleep(POLL_S)
                if sin_trabajo % 2 == 0:                  # Drive montado no siempre ve al instante lo escrito desde otro equipo
                    self.remontar()
