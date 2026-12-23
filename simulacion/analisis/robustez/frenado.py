"""
frenado.py — ¿el robot se impulsa o solo conserva la velocidad con la que arranca? Pone a 0 la velocidad x del tronco en
el paso 100 y graba la marcha (la lee contactos.py). GPU, desde simulacion/ con SENECA_HOME:

    python analisis/robustez/frenado.py nominal 0 0 analisis/robustez/datos      # nombre, mu (0 = nominal), pie rígido (0/1), carpeta

Resultado (2026-12-21, datos/frenado_nominal.npz): recupera 0.61 m/s en 0.5 s, así que sí se impulsa.
"""
import sys; sys.path.insert(0,"analisis/robustez")
import robustez as R, jax, jax.numpy as jnp, numpy as np, mujoco
name,mu,rig=sys.argv[1],float(sys.argv[2]),sys.argv[3]=="1"; N=16; T=350; TF=100
orig=mujoco.mj_setConst
def sc(m,d):
    if rig:
        f=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,l+"_foot") for l in R.LEGS]
        m.geom_solimp[f]=[0.9,0.95,0.001,0.5,2]
    orig(m,d)
mujoco.mj_setConst=sc
conf,st0=R.PPOJax.load_agent(str(R.ART/"2026-11-23/15-53-56/PPOJax_final.pkl")); ts=st0.train_state
env=R.hacer_env(conf.config,N,dict(mu=mu) if mu else dict(dmasa=0.0)); pre=env._mjx_simulation_pre_step
def pre2(model,data,carry):
    model,data,carry=pre(model,data,carry)
    f=jnp.where(carry.cur_step_in_episode==TF,0.0,1.0)
    return model,data.replace(qvel=data.qvel.at[0].multiply(f)),carry
env._mjx_simulation_pre_step=pre2
w=R.PPOJax._wrap_env(env,conf.config.experiment)
@jax.jit
def step(obs,st):
    (pi,_),_=conf.network.apply({"params":ts.params,"run_stats":ts.run_stats},obs,mutable=["run_stats"])
    obs,_,ab,d,_,st=w.step(st,pi.mean()); s=R.eval_rr._inner(st).data
    return obs,st,(s.qpos,s.qvel,s.ctrl,ab,d)
obs,st=w.reset(jnp.stack(jax.random.split(jax.random.key(0),N))); O=[]
for i in range(T):
    obs,st,o=step(obs,st); O.append(jax.device_get(o))
np.savez(f"{S}/frenado_{name}.npz" if (S:=sys.argv[4]) else "",**{k:np.stack([x[i] for x in O]) for i,k in enumerate(("q","v","u","ab","d"))},mu=mu,rig=rig)
print(name,"ok")
