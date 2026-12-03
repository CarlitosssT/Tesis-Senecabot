"""render_final.py — video y frames del agente final (A par, X4-36-L) para el poster.

    MUJOCO_GL=egl SENECA_HOME=$PWD/seneca_loco python analisis/poster/render_final.py   # desde simulacion/ (GPU)

Rollout determinista de 1 entorno desde el frame 0 de la referencia (eval_rr.rollout_qpos) y render en CPU con el XML
del agente a 1920x1080: recording_final.mp4 (50 fps), frames_final/*.png y tira_ciclo_final.png (6 poses de un ciclo).
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys
from pathlib import Path
import numpy as np
import mujoco, mediapy, imageio_ffmpeg
mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

SIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIM / "seneca_loco" / "simulation" / "training"))
import eval_rr                                                          # noqa: E402
from loco_mujoco.algorithms import PPOJax                               # noqa: E402

OUT = Path(__file__).resolve().parent
AGENT = SIM / "seneca_loco/artifacts/trained_agents_rr/2026-11-23/15-53-56/PPOJax_final.pkl"
N_STEPS, CYCLE_S, W, H = 700, 1.27, 1920, 1080

conf, _ = PPOJax.load_agent(str(AGENT))
xml = SIM / "seneca_loco/simulation/assets/xml" / conf.config.experiment.env_params.xml_file
if (OUT / "rollout_final.npz").exists():                               # reusar el rollout (sin GPU)
    r = dict(np.load(OUT / "rollout_final.npz"))
else:
    r = eval_rr.rollout_qpos(AGENT, n_steps=N_STEPS)
    np.savez(OUT / "rollout_final.npz", qpos=r["qpos"], dt=r["dt"], absorbing=r["absorbing"])
q, dt = r["qpos"], float(r["dt"])
print("xml", xml.name, "| caídas", int(np.sum(r.get("absorbing", 0))), "| pasos", len(q), "| dt", dt,
      "| v media", (q[-1, 0] - q[100, 0]) / ((len(q) - 101) * dt), "| z tronco", q[100:, 2].mean())

model = mujoco.MjModel.from_xml_path(str(xml))
assert model.nq == q.shape[1], (model.nq, q.shape)
model.vis.global_.offwidth, model.vis.global_.offheight = W, H
data = mujoco.MjData(model)
ren = mujoco.Renderer(model, height=H, width=W)
opt = mujoco.MjvOption()
for g in range(len(opt.sitegroup)):
    opt.sitegroup[g] = 0                                               # sin sitios mimic


def frame(qi, az=120.0, elev=-10.0, dist=0.95):
    data.qpos[:] = qi
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = az, elev, dist
    cam.lookat[:] = [qi[0], qi[1], 0.20]
    ren.update_scene(data, camera=cam, scene_option=opt)
    return ren.render()


warm = 100                                                             # 1 s para dejar el arranque
idx = np.arange(warm, len(q), int(round(0.02 / dt)))                   # 50 fps
mediapy.write_video(OUT / "recording_final.mp4", [frame(q[i]) for i in idx], fps=50)
fd = OUT / "frames_final"; fd.mkdir(exist_ok=True)
n_cyc = int(round(CYCLE_S / dt))
pick = warm + 200 + np.linspace(0, n_cyc, 6, endpoint=False).astype(int)
imgs, boxes = [], []
for k, i in enumerate(pick):
    im = frame(q[i], az=90.0, elev=-5.0, dist=1.15); imgs.append(im)
    mediapy.write_image(fd / f"ciclo_{k}_{int(100 * (i - pick[0]) / n_cyc):02d}pct.png", im)
    ren.enable_segmentation_rendering()                                # píxeles del robot (geoms fuera del mundo)
    seg = ren.render()[..., 0]
    ren.disable_segmentation_rendering()
    robot = np.isin(seg, np.where(model.geom_bodyid > 0)[0])
    ys, xs = np.where(robot)
    boxes.append((ys.min(), ys.max(), xs.min(), xs.max()))
for az, name in [(90, "lateral"), (135, "diagonal"), (180, "frontal")]:
    mediapy.write_image(fd / f"vista_{name}.png", frame(q[pick[1]], az=az, dist=0.9))
b = np.array(boxes); pad = 40                                          # misma caja para todas las poses
y0, y1 = max(b[:, 0].min() - pad, 0), min(b[:, 1].max() + pad, H)
half = (b[:, 3] - b[:, 2]).max() // 2 + pad
crop = [im[y0:y1, max(int((x0 + x1) // 2 - half), 0): int((x0 + x1) // 2 + half)] for im, (_, _, x0, x1) in zip(imgs, boxes)]
w = min(c.shape[1] for c in crop)
mediapy.write_image(OUT / "tira_ciclo_final.png", np.concatenate([c[:, :w] for c in crop], axis=1))
print("listo:", OUT)
# grilla 3x2 de la misma tira (para cajas casi cuadradas del poster)
from PIL import Image                                                  # noqa: E402
tira = Image.open(OUT / "tira_ciclo_final.png"); tw, th = tira.size; w6, gap = tw // 6, 6
grid = Image.new("RGB", (3 * w6 + 2 * gap, 2 * th + gap), "white")
for k in range(6):
    grid.paste(tira.crop((k * w6, 0, (k + 1) * w6, th)), ((k % 3) * (w6 + gap), (k // 3) * (th + gap)))
grid.save(OUT / "grilla_ciclo_final.png")
