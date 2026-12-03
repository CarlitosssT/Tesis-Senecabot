import sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/andre/Tesis-Senecabot/simulacion/analisis/mecanismos_rr")
import par_manivelas as pm
# uso: python medir_final.py <salida.npz> [agente, p. ej. 2026-11-23/15-53-56]
out = Path(sys.argv[1])
agent = sys.argv[2] if len(sys.argv) > 2 else "2026-11-23/15-53-56"
acts, W, F, falls, config = pm.medir(pm.ART / agent / "PPOJax_final.pkl", 16, 400)
np.savez(out, acts=np.array(acts), W=W.astype(np.float32), F=F.astype(np.float32), falls=falls)
print(acts, W.shape, int(falls.sum()))
