# CLAUDE.md

Final-state reference for Claude Code (and humans) working in this repository.

> **Status: project COMPLETE (June 2026).** This file documents the finished system. The
> detailed development change log (2026-06-05 → 2026-06-12, with all diagnoses and retractions)
> was condensed on finalization — see this file's **git history** for the full log. If you do
> make further changes, append a dated entry to the **Change Log** section at the bottom.

---

## Project Context

**Goal.** Train a quadruped robot ("SenecaBot") to imitate a reference walking gait derived from
ovine (sheep) motion-capture data, using DeepMimic-style imitation learning. Undergraduate
thesis project (the LaTeX thesis lives in the sibling `../thesis-doc/` repo; for thesis writing,
read `../thesis-doc/THESIS_CONTEXT.md`, not this code).

**Outcome.** The goal was achieved. Best agent:
`artifacts/trained_agents/curated/4_best_try/17-19-49/PPOJax_saved.pkl` — **speed_ratio 0.985**
(walks at reference pace), survival 0.97, 0 bad deaths, joint RMS 7.40° mean, composite 5.014
(< 6.03 baseline). Trained 100M steps with the anti-shuffle reward weights + gamma 0.995.

**Stack.**
- `loco_mujoco` (imitation-learning benchmark) — installed **editable from the local fork**
  `/home/ndam/Desktop/workspace/loco-mujoco-seneca`, NOT upstream.
- JAX + Flax, PPO (`PPOJax`), GPU-accelerated MJX / MjWarp simulation (11 GB RTX 5070).
- Hydra + OmegaConf for config, Weights & Biases for logging, Optuna for HPO.
- **Conda env: `workspace`** (has `loco_mujoco`, `jax`, `mujoco`). Python ≥ 3.11.

**Cross-repo coupling (critical).** Live wandb logging, best-checkpoint saving, and several
reward features (`rootvel_*`, `track_root_xy`, `qvel_w_exp`, `record_camera`) depend on **local
edits to the fork**, marked `[SENECA LOCAL CHANGE]` in-source and indexed in
`../loco-mujoco-seneca/SENECA_LOCAL_CHANGES.md`. A single feature is often split across
`train.py` here and the fork's `loco_mujoco/algorithms/ppo_jax.py` — check both before
changing training behavior, and log fork changes in *that* repo too.

---

## Architecture: C3D → trajectory → PPO

```
.c3d MOCAP (200 Hz)                                 data/C3D_Final/
  → Stage 1–3  python -m simulation.mocap.run      → data/processed_data/trajectory.npz
  → Stage 4–5  simulation/mocap/trajectory/        → data/processed_data/trajectory_adapted.npz
  → simulation/training/train.py (PPOJax)          → artifacts/trained_agents/<date>/<time>/PPOJax_saved.pkl
  → eval.py / analysis/debug_agent.py / analysis/agent_diagnostics.py
```

**Path discipline:** ALL filesystem paths come from `simulation/config/paths.py` (repo root
overridable via `$SENECA_HOME`; kept in sync with `conf.yaml`'s `hydra.run.dir`). ALL generated
output goes to the gitignored `artifacts/` (`trained_agents/`, `figures/`, `optuna/`, `wandb/`,
`recordings/`). Never recompute `Path(__file__).parent...` chains or write outside `artifacts/`.

**Stages 1–3 — `simulation/mocap/` package** (run from the repo root):
`python -m simulation.mocap.run [--augment] [--file-index N | --c3d PATH]` does C3D→markers
(`io.py`), markers→joint angles (`kinematics.py`), angles→qpos/qvel via MuJoCo FK (`build.py`),
optional augmentation (`augment.py`); prints a time-consistency report.
**Single source of truth** for rates, marker→joint map and layout:
`simulation/config/pipeline.py` (`POINT_RATE = 200` Hz capture, `CONTROL_RATE = 100` Hz env).

**Stages 4–5 — `simulation/mocap/trajectory/trajectory_generation.py`** (Hydra, config from
`simulation/training/`): loads `trajectory.npz` (or `+use_augmented=true`), extracts the best
steady-state gait cycle, **symmetrizes left/right legs** and **tiles it into a ~60 s looping
clip** with accumulated root translation (`simulation/mocap/cyclic.py`; disable with
`+symmetrize_gait=false` / `+make_cyclic=false`), runs standalone-MuJoCo FK for the site/body
quantities LocoMuJoCo needs, and writes `trajectory_adapted.npz` — the training reference.
Mimic site names are auto-read from the XML (sites ending `_mimic`).

**Env.** The `SenecaBot` env class lives **in the fork**
(`loco-mujoco-seneca/loco_mujoco/environments/quadrupeds/senecabot.py`), loading this repo's
`simulation/assets/xml/senecabot_loco.xml` (so that XML dir must not move). qpos =
`[root_pos(3), root_quat(4), 12 hinges]`; joint order `fr_hip, fr_knee, fr_ankle, fl_*, br_*,
bl_*`. Control is **open-loop torque** (`DefaultControl`, ±80 Nm hips/knees, ±40 Nm ankles);
the `position_control` block in `conf.yaml` is dead config (defined but unused).

**Training.** `simulation/training/train.py` (Hydra, reads `conf.yaml` in the same dir —
experiment / env / reward / PPO config) builds the env via the fork's `ImitationFactory` +
`MimicReward` and trains with `PPOJax`. Run dirs land in `artifacts/trained_agents/` (absolute
`hydra.run.dir` — cwd-independent). Saves **`PPOJax_saved.pkl` = best-validation checkpoint**
(what eval/debug default to) and `PPOJax_final.pkl` = final state. Train/validation metrics
stream live to wandb from inside the JAX scan via a fork-side `io_callback` — see
`simulation/training/METRICS_LOGGING.md`.

**Evaluation chain.**
- `simulation/training/eval.py` — replay a saved agent (`--use_mujoco` for CPU sim, `--camera follow`).
- `simulation/analysis/debug_agent.py` — 7 diagnostic figures to `artifacts/figures/agent_debug/`
  (per-joint tracking, RMS, root tracking, survival/reward, reward-term breakdown,
  actions/saturation, termination causes; `--video` records the lead-up to the first fall).
- `simulation/analysis/agent_diagnostics.py` — reduces the same rollout to scalars
  (`speed_ratio`, `joint_rms_*`, `height_rms`, `surv`, `bad_death_frac`, composite). Also the
  Optuna Phase-2 objective. `speed_ratio` ≈ 1.0 = walks at reference pace; composite < 6.03
  beats the 13-24-37 baseline.
- `simulation/mocap/trajectory/trajectory_playback.py` — play back the reference clip (no agent).
- `simulation/analysis/plot_joint_angles.py` — trajectory joint angles vs model joint limits
  → `artifacts/figures/joint_angles_*.png`.

**HPO.** `notebooks/optuna_optimization.ipynb` — Phase 1 tuned PPO knobs (winner folded into
`conf.yaml`); Phase 2 tunes reward weights against the `agent_diagnostics` composite (study
`ppo_phase2_rewards_v3`). SQLite DBs live in `artifacts/optuna/`.

**MuJoCo models (`simulation/assets/xml/`).**
- `senecabot_loco.xml` — the **training** model (free-joint root + 12 hinges, joints named
  `*_joint`, includes `scene.xml`/`mimic_sites.xml`, `follow`/`follow_west` cameras).
- `senecabot_move.xml` — templated model used by movement generation (`scripts/main.py`
  renders a scripted walk via `simulation/movement/walking.py`); joints named `fr_hip`…,
  all 12 properly limited. Used by `plot_joint_angles.py` for limit bands. Templated XMLs are
  loaded with `simulation/core/data_loader.py::load_model` + the geometric `parameters` dict in
  `simulation/config/parameters.py`.
- `senecabot.xml` — older templated model (all-positive ranges; back legs do not match the gait).

**Thesis figures (`final_document/`).** A standalone, self-contained pipeline (own README,
not path-coupled to `simulation/`) that turns raw CSVs in `final_document/data/` into
traceable vectorial PDFs in `final_document/images/`. To add a figure: write a plotter in
`scripts/plotters.py`, register it in `scripts/registry.py`, drop its CSV in `data/`. Global
look lives in `scripts/style.py`. Every output is named `<category>__<descriptor>__<variant>.pdf`
(double underscores — single `_` is a LaTeX math op) and logged to `images/_manifest.tsv` with
its source CSVs, plotter, kwargs hash, and timestamp. Allowed categories: `io_utils.CATEGORIES`.
This is the figure source for the sibling `../thesis-doc/` LaTeX repo.

**Hardware (`hardware/`).** Physical-prototype sensing, independent of the sim: an Arduino
sketch (`potenciometer.ino`) and a `sensing_viewer.ipynb` notebook for reading joint
potentiometers. Not part of the training pipeline.

---

## Commands

All from the **repo root** after `conda activate workspace`:

```bash
python main.py                                                 # interactive menu over all tasks below
python -m simulation.mocap.run [--augment]                     # stages 1–3
python -m simulation.mocap.trajectory.trajectory_generation    # stages 4–5 (+use_augmented=true)
python simulation/training/train.py                            # train (Hydra; conf.yaml)
python simulation/training/eval.py --path artifacts/trained_agents/<d>/<t>/PPOJax_saved.pkl [--use_mujoco] [--camera follow]
python simulation/analysis/debug_agent.py [--path …/PPOJax_saved.pkl] [--n_envs 64] [--n_steps 300] [--stochastic] [--video]
python simulation/analysis/agent_diagnostics.py --path …/PPOJax_saved.pkl   # scalars + composite
python -m simulation.mocap.trajectory.trajectory_playback      # play the reference, no agent
python scripts/main.py                                         # scripted walk (no RL)
jupyter notebook notebooks/optuna_optimization.ipynb           # HPO

# Thesis figures (run from final_document/; standalone pipeline)
cd final_document && python scripts/generate_all.py            # all figures → images/*.pdf
python scripts/generate_all.py "training__*" [--fmt png] [--latex] [--clean]   # filter/format
```

**No test suite here** — tests live in the fork (`cd ../loco-mujoco-seneca && pytest`).

---

## Gotchas

- **Train-time `Mean Episode Length` is not a survival measure** (training-loop artifact reads
  ~637 when the true E[L] ≈ 900) — judge agents with `debug_agent`/`agent_diagnostics` rollouts.
- The true MOCAP capture rate is **200 Hz**, read from the `.npz` — never hardcode 2000 (that
  was the analog/force-plate rate).
- `artifacts/trained_agents/curated/` holds hand-curated runs (`curated/4_best_try/17-19-49` =
  the final best agent); the date dirs are raw Hydra run outputs.
- MjWarp rollouts are **nondeterministic** run-to-run (occasional NaN envs); use `np.nanargmax`
  -style guards when reducing over evals.
- `trajectory_generation.py` shares `conf.yaml`'s Hydra config, so its run logs also land in
  `artifacts/trained_agents/<date>/<time>/` (log-only dirs, no `.pkl`).
- **Notebook edits get clobbered** if a notebook is open in a live Jupyter session when files
  are edited on disk — close/reload it first.
- Control is open-loop torque; the `position_control` PD gains in `conf.yaml` are dead config.

---

## Project history (condensed)

Key milestones, newest first. Full diagnostic detail is in this file's git history.

- **2026-06-12 — Restructure executed** (branch `restructure`): all generated output moved to
  gitignored `artifacts/`, every path centralized in `simulation/config/paths.py`
  ($SENECA_HOME override), the `hydra.run.dir` path-doubling bug fixed (absolute run dir),
  source reorganized (`core/`, `analysis/`, `mocap/trajectory/`, `train.py`, `scripts/`),
  stale `simulation/senecabot.py` deleted, `setup.py` → `pyproject.toml`. Verified: regenerated
  reference bit-identical, GPU smoke train + full evaluation chain pass. Added the root
  `main.py` interactive launcher.
- **2026-06-11 — Goal reached.** Anti-shuffle reward weights (stronger `rootvel`/`qvel` forward
  terms, revived `qvel_w_exp=0.25` gradient, 13-24-37 pose/penalty values) + **gamma 0.995**
  (0.99's ~100-step credit horizon made far-off deaths invisible) produced run `17-19-49`:
  speed_ratio 0.985 vs 0.22 (in-place shuffler) and 0.51 (half-pace). The earlier shuffling was
  traced to Optuna-v2 weights tuned under a speed-blind metric. The ~637 train-time episode
  length was proven a training-loop metric artifact, not deaths (true E[L] ≈ 906–932).
- **2026-06-09/10 — Diagnostics-driven metric + reference fixes.** Left/right gait
  **symmetrization** in the reference (peak 10.4° L/R bias → 0) fixed the front-left trip.
  `agent_diagnostics.py` composite created (v3 adds `height_rms`/`speed_ratio`) and made the
  Optuna Phase-2 objective. wandb logging made live + robust (env-step axis, streamed
  validation, best-checkpoint protection); anti-std-collapse config (`ent_coef 1e-2`,
  `init_std 0.3`, `anneal_lr`).
- **2026-06-06/08 — Root causes found.** "Agent dies" was a **reference-clip-end NaN wrap**,
  not instability — fixed by the looping reference (`cyclic.py`: best gait cycle tiled ~60 s
  with accumulated root translation; survival 0%→97%, joint RMS 29-32°→7.4°). The "reward is
  gamed" finding was retracted (a debug-script reconstruction bug; the joint-position term is
  in fact the largest reward component). The 200 Hz capture-rate labeling bug (was 2000/100)
  fixed half-speed playback. MOCAP pipeline refactored from notebooks into the
  `simulation/mocap/` package. Best-checkpoint saving + live wandb logging added (fork-coupled).
- **2026-06-05 — Project log started**; `debug_agent.py` diagnostic suite created.

---

## Change Log

> Condensed on finalization (2026-06-12). The full 2026-06-05 → 2026-06-12 development log is
> preserved in this file's git history. New post-finalization changes go below, newest first.

### 2026-12-22 — Robustness stage 1 done; stage 2 (random delay + sensor noise) launched

- Stage 1, second version (prefilter): Colab run **`colab/lazo0x400_pre_t01/PPOJax_final.pkl`** (60M, lr 3e-5, reward
  unchanged). `eval_rr` (32x1000) with the real loop: 0 falls, 0.661 m/s (94 %), RMS 7.33 deg, touchdowns 0.84-1.66/s.
  Robustness (64 x 5 s, falls): nominal 0, crank inertia 0.02-0.07 kg.m^2 0 (0.106: 27), delay 10 ms 0 (20 ms: 42), motor
  speed x0.9 / x0.8 0, motor dry friction up to 1 N.m 0. Torque RMS of the worst motor 7.9 N.m (rated 10.5), at the peak
  1.9 % of the time, crank speed p99 83 rpm.
- Stage 2: `conf_rr_apar_lazo0x400_ruido.yaml`, from that agent: delay uniform in [3, 20] ms and white measurement noise at
  [0, 1] x the "alto" level, resampled every episode (fork: `SensorNoiseRandomizer`, `tf_delay_range`). `eval_rr.py` evaluates
  such agents in nominal conditions. `robustez.py`: new 15 ms delay and `combinado` (delay + noise) conditions.
  Run `colab/lazo0x400_ruido_t01` crashed at start (the noise maps were built inside a jit trace; fixed and checked compiled on
  CPU); relaunched as `colab/lazo0x400_ruido_t02`.
- `t02` (level [0, 1], delay [3, 20] ms, lr 3e-5) cancelled at ~28M: episode length ~400 at 2M and only ~450 at 28M. `t03` from the
  same stage 1 agent: level [0, 0.5] (~ the "bajo" level), delay [3, 15] ms, lr 1e-4 (command-line overrides).
- `t03` FAILED: episode length 127 -> 41 by 7M and 29 from 13M on; cancelled at ~37M. lr 1e-4 destroys the gait (as in stage 1 `lazo0x400_t01`,
  which also used it: part of that failure may be the lr, not only the missing prefilter).
- State filter (`SensorNoiseRandomizer` `filter_gain`): complementary filter of height / orientation, low-pass of the trunk
  velocity. Stage 1 agent without retraining (falls of 64): filter without noise 0; low noise 49 -> 16 (24 without the
  velocity low-pass); high 64 -> 55; low + 15 ms delay 47. `t04`: with the filter, level [0, 0.6], delay [3, 16] ms, lr 3e-5.
- **Stage 2 done: `colab/lazo0x400_ruido_t04/PPOJax_final.pkl`** (60M). `eval_rr`: 0/32 falls, 0.711 m/s, RMS 7.72 deg. Robustness
  with its filter (falls of 64; stage 1 without filter in brackets): nominal 0; low noise 1 (49); high noise 36 (64); delay 10 / 15 / 20 ms
  0 / 4 / 11 (0 / - / 42); 10 ms + low noise 4; 15 ms + high noise 47; inertia up to 0.07 0, 0.106 27 (27); motor speed x0.8 1.
  Torque RMS of the worst motor 7.4 N.m.
- Stage 3: `conf_rr_apar_lazo0x400_empujones.yaml` from t04: + friction [0.3, 1.0], trunk centre of mass +-3.5 cm, kicks up to
  0.6 m/s every ~2 s (`SensorNoiseRandomizer` `friction_range`, `com_x_range`, `push_max`). Run `colab/lazo0x400_empujones_t01`.
  Friction / centre of mass per robot checked on MJWarp against the compiled model (stage 1 agent: 41 vs 38 and 15 vs 11 falls).
- **Stage 3 done: `colab/lazo0x400_empujones_t01/PPOJax_final.pkl`** (60M, reward unchanged in the three stages). `eval_rr`: 0/32
  falls, 0.687 m/s (98 %), RMS 7.86 deg. Falls of 64 (stage 1 without state filter in brackets): nominal 0; pushes 0.3 / 0.6 m/s 1 / 22
  (12 / 29); friction 0.3 1 (38), 0.4-0.8 0; centre of mass -3 / +3 cm 0 / 0 (11 / 0); torso +3 kg 0; low / high noise 0 / 24
  (49 / 64); delay 10 / 15 / 20 ms 0 / 1 / 9 (0 / - / 42); 10 ms + low noise 0, + pushes 0.3 m/s 5; 15 ms + high noise 28. Torque RMS
  of the worst motor 7.0 N.m nominal. Not tolerated: pushes 0.6 m/s, white noise of 2 cm / 2 deg, 20 ms. One training seed.
- Rest of the stage 1 robustness (falls of 64), baseline for stages 2 and 3: torso +1 / 2 / 3 kg 0; pushes 0.3 / 0.6 m/s
  12 / 29; friction 0.4-0.8 0, 0.3 38; noise low / high 49 / 64 (low, only height + orientation 35, only trunk velocity 10, only
  joints 0); centre of mass -3 / +3 cm 11 / 0.

### 2026-12-21 — Robustness stage 1: real motor loop + command prefilter

- Why (user): retrain for what the robustness test (`../analisis/robustez/`) says the final agent does not tolerate.
  Planned: 1) real 0x400 loop, 2) variable delay + trunk measurement noise, 3) pushes / friction. Only 1 is written.
- `conf_rr_apar_lazo0x400.yaml`: from 2026-11-23/15-53-56; fork `TFPDControl` `motion_interp` with kp 500 / kd 5, 5.34 ms
  delay, velocity feedforward and (second version) a 14.6 ms first-order prefilter of the command; model `senecabot_loco_rr_apar_x436_nd_rigid_j026.xml` = the final one with crank armature 0.026
  (`make_rr_xml ... --crank-armature 0.026`); 60M per chunk.
- Start policy on CPU MuJoCo (1 robot, 3 s): nominal control 0/5 falls, 0.66 m/s; new control 3/5 falls, peak torque near
  saturation. Lower kd is worse as a start: 8/8 falls with kd 1 and 2, 5/8 with kd 3.
- Smoke run on a Colab L4 (2.25M steps, lr annealed over them): 19.5k steps/s, start policy == init agent; validation return
  37.9 -> 22.4, episode length 115 -> 38. As in 17-07-09 a dip is expected, hence 60M instead of the 20M first planned.
- First version (no prefilter, `tf_tau` 0, lr 1e-4): Colab run `colab/lazo0x400_t01` (60M, 44 min) FAILED. Episode length
  stuck at ~40 steps from 7M on (17-07-09 recovered from ~25M; this one never did); eval 32/32 falls, 0.18 m/s, RMS 23 deg,
  touchdowns ~100/s per foot, actions saturated 42 %, knee / ankle qacc 190-350 rad/s^2: the motors chatter.
- Why, with the start policy on CPU MuJoCo (5-8 robots x 3 s, falls): nominal 0, inertia 0.026 alone 0, interpolation
  without / with feedforward (kp 3200 + G(s)) 0 / 0, kp 500 kd 5 keeping G(s) 0, kp 1500 kd 12 with G(s) 0;
  kp 500 without the G(s) lag 2/5, + interpolation 4/5 (with or without feedforward); kp 500 + interpolation + the lag
  of G(s) as a prefilter 0/8 (with feedforward 0.75 m/s, without 0.67), prefilter 7.3 ms 0/8, prefilter + 10 ms delay
  0/8. The policy relies on its 100 Hz command steps being smoothed: the lag of G(s) did that.
- Second version: the lag stays as a prefilter on the ESP32 (gain 1, 14.6 ms), feedforward 1, lr 3e-5 (polishing, the
  start policy walks). A firmware requirement, see `../../hardware/CLAUDE.md` pending items.
- Training on Google Colab (`../colab/`), the local GPU is in use. `analisis/robustez/robustez.py` now evaluates these agents too.

### 2026-11-23 — Final A par agent with a conservative X4-36-L envelope (83 rpm cap)

- Why (user, poster): the linear X4-36-L envelope of the simulation (no-load 111 rpm from the catalogue, slope
  -1.884 rpm/(N.m) through the last measured point 21.23 N.m / 71 rpm, peak 30 N.m) lets the motor drive at 83-111 rpm
  with low torque, where the manufacturer's measured load curve (`../catalogo_myactuator/curvas/X4-36-L.csv`, 24 V) only
  shows 83 rpm up to ~17 N.m (probably the speed setpoint of the test, but no data above 83 rpm). 01-28-15 drives the
  cranks above 83 rpm 2.2 % of the time (max 101 rpm) and at > 21.2 N.m (extrapolated part) 0.7 %.
- Fork `TFPDControl` `motor_max_rpm` / `motor_max_rpm_band` (`SENECA_LOCAL_CHANGES.md` 2026-11-23). Config
  `conf_rr_apar_tf_half_df_x436_83rpm.yaml`: from 01-28-15, cap 83 rpm (band 3 rpm), lr 3e-5, ent_coef 2e-3, 60M.
- Start policy (no training, `start_policy.py` + `eval_rr`, 32x1000): 0 falls, 0.659 m/s, RMS 7.42 deg (01-28-15 without
  the cap: 0.664 m/s, 7.41 deg). `par_manivelas.py` (32x600): crank speed max 83-90 rpm (was up to 101; the excess over
  83 is load / inertia, the cap only removes driving torque), torque RMS 4.7 N.m, >= 30 N.m 0.39 %.
- Run **2026-11-23/15-53-56** (W&B `fearless-durian-52`): best val-return 360.5 @ 53.7M (`PPOJax_saved.pkl`); the last
  validation (60M) returned 0, a validation glitch: `eval_rr` (32x1000) of both is fine. `PPOJax_saved.pkl`: 0 falls,
  0.659 m/s, RMS 7.29 deg (`eval_rr_saved.json`); **`PPOJax_final.pkl`: 0 falls, 0.659 m/s (94 %), RMS 7.25 deg**
  (`eval_rr.json` = `eval_rr_final.json`), same touchdown pattern as 01-28-15. `par_manivelas.py` (final, 32x600):
  torque RMS 3.4-5.8 N.m (total 4.6), >= 30 N.m 0.30 % (BR RR1 1.8 %, at <= 46 rpm), crank speed max 77-89 rpm (p99
  <= 88; BR RR1 46). Above the conservative envelope (min(linear, 83 rpm)) 0.95 % of the time (01-28-15: 2.2 %), at
  > 21.2 N.m (extrapolated) 0.73 %.
- **Final agent of the A par / X4-36-L chain: `artifacts/trained_agents_rr/2026-11-23/15-53-56/PPOJax_final.pkl`**
  (replaces 01-28-15; the poster figures and frames in `../analisis/poster/` use it).

### 2026-11-22 → 11-23 — Half-speed A par agent without motor limits, minimising torque / power

- User: retrain (fine-tune) without the X4-36-L limits but minimising the motor torque, same A par mechanism.
- Model `simulation/assets/xml/senecabot_loco_rr_apar_x436m_rigid_120.xml`: as `senecabot_loco_rr_apar_x436_nd_rigid.xml`
  (rigid loops, PLA legs + 8 x 0.36 kg motor masses = 6.77 kg, no crank damping) with every crank ctrlrange 120 N.m
  (`make_rr_xml --ctrl-max 120`, new option). The X4-36-L masses are kept as the (lightest) mass assumption.
- Controller: the X4-36-L envelope and the 600 dps command limit off (`control_params` set to null); kd 25 on the
  0.5 ms step (stable PD).
- Reward: new fork term `torque_w * mean((tau / torque_scale)^2)` over the 8 crank motors (`SENECA_LOCAL_CHANGES.md`
  2026-11-22): `torque_w 1.0`, `torque_scale 10` N.m (~0.25 per step for a 5 N.m RMS gait against ~4.1).
- `conf_rr_apar_tf_half_df_tmin.yaml`: from the final X4-36-L agent 2026-11-21/01-28-15, lr 5e-5, ent_coef 2e-3, 60M.
  Its policy without the limits (no training) falls in 30 of 32 envs (5-7 touchdowns/s): the saturation and the
  command slew limit also smoothed its commands. Run **2026-11-22/22-19-59** (W&B `treasured-energy-49`, 60M; reward per
  step still rising 3.63 -> 3.68 at the end): 2 falls of 32, 0.677 m/s, RMS 8.9°, touchdowns/s 1.80 / 2.62 / 1.80 / 0.98.
  Crank motor torque per substep (`par_manivelas.py`): RMS 3.7-6.2 N.m (total 4.8; the X4-36-L-limited 01-28-15: 4.6),
  but peaks of 43-120 N.m and crank speeds up to 146-283 rpm (p99 57-175): without the limits the average torque does
  not drop, the policy adds short torque / speed bursts; the X4-36-L limits had acted as a free regulariser and
  torque_w 1 (~0.23 per step) barely charges rare peaks.
  Second stage from it with `finetune.experiment.env_params.reward_params.torque_w=3.0`, 60M: run **2026-11-22/23-39-38**
  (W&B `pious-resonance-50`): **0 falls, 0.660 m/s, RMS 8.6°**, touchdowns/s 0.92 / 1.68 / 1.66 / 0.91, action rate 0.044.
  Crank torque per substep: front RMS 3.3-3.8 N.m, hind RR 2 7.0-7.2 (p99 ~40, >= 30 N.m 1.7-1.8 % of the time), total
  RMS still 4.8 N.m; peaks 38-68 N.m, crank speeds up to 118-319 rpm (p99 50-142). A stronger torque term redistributes
  the torque (front down, hind ankles up) but does not lower the total: the gait's torque is set by the imitation, ~5 N.m
  RMS, the same as the X4-36-L-limited agent (4.6). Without the limits the policy adds short torque / speed bursts
  that the mean-square term barely charges; the X4-36-L limits cost nothing in average torque and the limited agent
  imitates better (7.4° vs 8.6°).
- Power minimisation (user, option 1): new fork term `power_w * mean((|tau * omega| / power_scale)^2)` over the crank
  motors (`SENECA_LOCAL_CHANGES.md` 2026-11-23). Calibrated on 23-39-38 per substep: |tau omega| median 1.8 W, mean 9.2,
  RMS 31, p99 123, max 982 W (every 10 ms, as the reward sees it: p99 113, max 505 W). `conf_rr_apar_tf_half_df_pmin.yaml`:
  from 23-39-38, `power_w 1.0`, `power_scale 50` W (~0.38 per step for the steady gait, ~12 for a 500 W burst),
  `torque_w 3` kept, lr 5e-5, ent_coef 2e-3, 60M. Run **2026-11-23/10-43-04** (W&B `dulcet-thunder-51`): worse. Eval: 1 fall
  of 32, 0.646 m/s, RMS 8.8°; crank torque / power not lower (and peaks up to 120 N.m even in steady walking): discarded.
- **Correction of the peak figures above**: most torque / speed bursts were episode-reset artifacts. 83 % of the
  command jumps > 20 deg fall in the 5 control steps after a reset (0.5 % of the time): the robot appears in a
  reference pose and the first actions are far from the crank pose; without the 600 dps command limit the PD jumps
  with up to 120 N.m. `../analisis/mecanismos_rr/par_manivelas.py` now excludes 20 control steps after every reset.
  Steady walking (32 envs x 600 steps): 01-28-15 (X4-36-L limits) torque RMS 4.6 N.m, power RMS 20.6 W / max 171 W,
  <= 101 rpm; **23-39-38 (no limits, torque_w 3) torque RMS 4.6 N.m** (front 2.9-3.6, hind RR 2 7.0 with p99 ~40 N.m,
  max 60), power RMS 28.8 W / max 502 W, <= 160 rpm (p99 <= 140); 10-43-04 (power term) 4.9 N.m, peaks 120 N.m,
  3.8 kW. So the minimum-torque gait without limits has the same total torque as the X4-36-L-limited one but moves
  load from the front cranks to the hind ankle cranks (RR 2: p99 ~40 N.m). Best agent without limits: 23-39-38.
- New `../analisis/mecanismos_rr/par_manivelas.py`: crank motor torque / speed measured per simulation substep.

### 2026-11-20 → 11-21 — Half-speed A par agent with the X4-36-L limits (mass model, motor limits, rigid loops, stable PD)

- Why: with the gait of 02-59-27 the motor selection (`../analisis/mecanismos_rr/agente_apar.py`,
  `requerimientos_agente_apar.ipynb`) no longer fits 8 x X4-36-L: the RR 2 cranks reach 130-147 rpm (X4-36-L: 111 at
  no load) and the mass loop grows to 12.3 kg. The user chose hard limits that model the motor over a penalty.
- Model `simulation/assets/xml/senecabot_loco_rr_apar_x436.xml`: `make_rr_xml --policy apar --motor X4-36-L
  --pla-legs` (new options, see `../geometry_opt/README.md`): the mass model of the selection, 6.77 kg (PLA tube legs
  ~0.15 kg each instead of 0.57-0.80 kg of MuJoCo's default density; 8 x 0.36 kg on the torso at the crank axes;
  ctrlrange 30 N.m). `senecabot_loco_rr_apar_x436_masa.xml` (`--ctrl-from v140`): same masses, old torque ranges.
- Controller: fork `TFPDControl` motor limits (`SENECA_LOCAL_CHANGES.md` 2026-11-20): command slew rate 600 dps,
  X4-36-L torque-speed envelope (30 N.m, 111 rpm, -1.884 rpm/(N.m)). Checked: |torque| <= 30 N.m, cranks <= 87 rpm.
- `start_policy.py` takes Hydra overrides. 02-59-27's own policy falls on the new model (32x1000 steps, steps alive):
  masses only 243; + 30 N.m 134; + envelope 57; + 600 dps 64. So two stages:
  5a `conf_rr_apar_tf_half_df_masa.yaml` (masses only, 60M), then 5b `conf_rr_apar_tf_half_df_x436.yaml` (+ limits).
  Run 5a **2026-11-20/08-08-25** (W&B `feasible-elevator-35`, 60M in 1 h 20 min): the start fell (episodes ~110
  steps) and recovered within ~7M steps. Result: **0 falls, 0.659 m/s, RMS 7.1°**, 2.1 % saturated, action rate 0.11,
  touchdowns/s FR 1.45 / FL 0.89 / BR 0.85 / BL 1.66 (FL down to one per cycle).
  Run 5b **2026-11-20/09-30-53** (W&B `flowing-sky-36`, init 08-08-25, 60M in 1 h 30 min): the start fell (episodes
  ~70 steps) and recovered by ~18M. Result: **0 falls, 0.506 m/s (72 %), RMS 9.8°**, action rate 0.055, 1.7 %
  saturated, **touchdowns/s 0.84 / 0.88 / 0.87 / 0.91 (one per cycle on every leg)**. Limits checked per simulation
  substep (generate_action wrapped): torque never above the envelope (max excess 2e-6 N.m), command <= 600 dps, cranks
  <= 88 rpm; the torque rides the envelope 30 % of the time.
  Motor selection with its gait (`../analisis/mecanismos_rr/agente_apar.py --agent 2026-11-20/09-30-53 --xml-gait
  senecabot_loco_rr_apar_x436.xml`): design branch -> X4-10-L (front RR 1) + X4-36-L, 6.65 kg (RR 2 at 113-115
  rpm, 0.7 % outside the envelope); simulated cranks -> X6-50-L on all, 10.1 kg. The RR 2 cranks follow the design
  branch, the RR 1 cranks do not (front 1-105 deg vs design 42-79; hind -52..19 vs -22..12), and the simulated motor
  torque RMS is 10-19 N.m (X4-36-L nominal 10.5; front RR 1 at the 30 N.m peak 5-15 % of the time): thermally the
  X4-36-L would not hold this gait. Part of the load is the inherited crank damping of the XML (1.5 N.m.s/rad).
  Next: keep the RR 1 cranks on the design branch (joint limits / penalty) and revisit the crank damping.
- Stage 6 `conf_rr_apar_tf_half_df_x436_rr1.yaml` (user: limit the RR 1 cranks to the design branch): model
  `senecabot_loco_rr_apar_x436_rr1lim.xml` (`make_rr_xml ... --crank-limits rr1`: joint range on the RR 1 cranks =
  design-branch interval over the linkage's nominal range +- 5 deg: front 30.6-81.4 deg, hind -32.1-26.3 deg; the
  reference lies inside) and the RR 1 action range set to the same interval (`remap_action_range`; meant to keep the
  PD from commanding past the stop, but see the result below). Start policy (no training): 2 of 32 envs fall, 0.31 m/s, RMS 13.3 deg, 18 % saturated.
  Run **2026-11-20/11-37-48** (W&B `vague-brook-37`, init 09-30-53, 60M): **0 falls, 0.547 m/s (78 %), RMS 10.5°**,
  touchdowns/s 0.84 / 0.89 / 0.86 / 0.88 (one per cycle), action rate 0.098, 17.8 % saturated actions. The RR 1
  cranks stay in their interval (front 26-85 deg, hind -36..17: the soft limit lets them past by up to 4.6 deg).
  Selection with its gait: design branch -> X4-10-L / X4-36-L, 6.65 kg, all feasible; simulated cranks -> X8-150 /
  X6-50-L, 11.2 kg. The simulated RR 1 motor torque got WORSE: RMS 15-22 N.m, at 30 N.m 16-38 % of the time. Cause:
  the RR 1 cranks sit within 1 deg of the stop 25-41 % of the time and push against it 21-32 % of the time (torque RMS
  there 25-28 N.m; 63-100 % of the saturated steps are at the stop): the action range equals the joint range and
  G(s) (K = 1.013) puts the PD target slightly past the command, so with kp 3200 the PD saturates against the stop.
  Off the stop the RR 1 RMS is 10-20 N.m, of which the XML crank damping (1.5 N.m.s/rad) takes 6-7 N.m RMS.
  Next: RR 1 action range a few degrees inside the stop and drop the inherited crank damping.
- Stage 7 `conf_rr_apar_tf_half_df_x436_rr1nd.yaml` (user: both changes): model
  `senecabot_loco_rr_apar_x436_rr1lim_nd.xml` (`make_rr_xml ... --crank-limits rr1 --no-crank-damping`: the 8 crank
  joints get damping 0 / frictionloss 0 instead of the 1.5 N.m.s/rad / 0.2 N.m joint default; knee / ankle unchanged)
  and the RR 1 action range = the design interval without margin (5 deg inside the stops). `finetune.remap_action_range`
  now checks the start policy in commanded degrees (< 0.1 deg; float32 rounding grows with chained remaps: 0.033 deg
  here). Start policy (no training): 0 falls, 0.575 m/s, RMS 10.5 deg, 24 % saturated.
  Run **2026-11-20/13-38-26** (W&B `twilight-rain-38`, init 11-37-48, 60M): **0 falls, 0.568 m/s (81 %), RMS
  10.5°**, one touchdown per cycle, 23 % saturated, trunk 0.263 m (ref 0.305). It did NOT fix the motor load: the RR 1
  cranks still sit at the stop 25-46 % of the time and go past it by up to 5 deg (front 25.8 deg, stop 30.6), although
  the command can no longer reach it: the leg load pushes the crank onto the stop while the motor pulls back saturated
  (RR 1 torque RMS 19-26 N.m, 26-55 % of the time at 30 N.m; hind RR 2 18-21 N.m). The policy rests the stance on
  the mechanical stop (passive support), crouched. Without crank damping the cranks reach ~100 rpm (88 before).
  The design-branch selection (X4-10-L / X6-50-L / X4-36-L, 8.4 kg) is optimistic: the inverse dynamics credits the
  joint-limit forces of the stops (q_limit) as known, so the crank torque it computes excludes what the stop carries.
- Stage 8 `conf_rr_apar_tf_half_df_x436_nd.yaml` (user: option 1, remove the stops): model
  `senecabot_loco_rr_apar_x436_nd.xml` (`make_rr_xml ... --motor X4-36-L --pla-legs --no-crank-damping`, no
  `--crank-limits`); action ranges, motor limits and rewards as stage 7 (only the RR 1 action range keeps the command
  on the design interval). Question: does the X4-36-L hold the RR 1 on the design branch without a stop to lean on?
  Start policy (no training): 0 falls, 0.558 m/s, RMS 10.1 deg, 22 % saturated.
  Run **2026-11-20/15-36-05** (W&B `warm-butterfly-39`, init 13-38-26, 60M): **0 falls, 0.608 m/s (87 %), RMS 9.9°**,
  one touchdown per cycle, 23 % saturated (best gait of the A par half-speed chain). But the X4-36-L does NOT hold
  the RR 1 on the design branch: the crank is outside the design interval 28-62 % of the time (> 5 deg outside
  23-37 %), RR 1 torque RMS 15-26 N.m, at 30 N.m 7-48 % of the time, although the command stays inside. With the
  tibia inside the linkage's nominal range (FR 96 %, FL 63 %, BR / BL 100 % of the time) the RR 1 crank is > 5 deg
  from its design-branch angle for that tibia angle 55-79 % of the time. (Selection with this gait, design branch:
  X4-36-L / X6-50-L front RR 2, 7.6 kg; simulated cranks: X8-150 / X6-50-L, 13.4 kg.)
  **Correction (same day): it is NOT a branch flip** (`../analisis/mecanismos_rr/margen_punto_muerto.py`): the elbow
  joints never change sign (0 % of the samples on the other branch, every leg). The cause is that the **closed loops
  stretch**: the `connect` equalities (solref 0.02 = 20 ms time constant) separate by 2-5 mm (median) and up to
  10-25 mm (p99 7-20 mm) under load, in every A par run (also 02-59-27 at 120 N.m: up to 17 mm). With 8-11 cm bars
  that is several to tens of degrees between crank and tibia: in the simulation the mechanism behaves as if its bars
  were elastic, so the simulated crank angles / torques (the "simulated" selection, the RR 1 at the stops) are not
  reliable; the design-branch selection (rigid mechanism, Jacobian of the design) is the meaningful one.
  Dead-point margins (min distance to elbow straight/folded and to transmission angle 0/180 deg; 90 = best), nominal
  range: A par front RR 1 elbow 66 / transmission 13 deg, hind 29 / 22; front RR 2 elbow 8 / transmission 11, hind
  18 / 18. A actual: front RR 1 46 / 13, hind 54 / 15; front RR 2 23 / 5, hind 39 / 12. On the agent's gait the
  transmission margins are 15-23 deg. RR 1 torque factor (crank N.m per knee N.m): A par 1.1 / 0.8, A actual 2.4 / 1.7.
- Stage 9 `conf_rr_apar_tf_half_df_x436_ndr.yaml` (user: make the loops rigid): model
  `senecabot_loco_rr_apar_x436_nd_rigid.xml` (`make_rr_xml ... --no-crank-damping --loop-solref "0.004 1"
  --loop-solimp "0.95 0.99 0.001"`, new options). Loop separation with 15-36-05's policy (16 envs x 350 steps):
  default 1.9 / 14.6 / 19.7 mm (p50 / p99 / max); solref 0.004 alone 0.39 / 3.4 / 4.9; + solimp 0.95 0.99 (chosen)
  0.21 / 0.95 / 1.2; solref 0.002 0.07 / 0.57 / 0.63 (2 steps, at the stability limit). On the rigid model 15-36-05's
  policy falls (32/32 envs, ~95 steps, no NaN): it relied on the elastic loops.
  Run **2026-11-20/17-07-09** (W&B `azure-butterfly-40`, init 15-36-05, 60M): slow recovery (episode length still
  ~110 at 7M, rising from ~25M; reward per step 0.55 -> 1.3 vs ~3.3 in the elastic runs: with rigid loops the knee /
  ankle accelerations are 2-5x higher and qacc_w / smoothness eat most of the reward). Eval: 3 falls of 32,
  0.659 m/s, trunk 0.291 m (ref 0.305; 0.267 on the elastic model), RMS 13.1°, touchdowns/s 2.1-3.5 (hops), knee /
  ankle qacc 123-237 rad/s². Not converged: continued with the same config for 60M more
  (`train.py --config-name conf_rr_apar_tf_half_df_x436_ndr finetune.init_agent=artifacts/trained_agents_rr/2026-11-20/17-07-09/PPOJax_final.pkl`):
  run `icy-glitter-41` cancelled by the user after a few minutes (no agent saved, run dir removed); to be relaunched
  later with the same command.
  Relaunched with `finetune.experiment.total_timesteps=100e6` (user: train it as well as possible, keep correcting):
  run **2026-11-20/18-36-04** (W&B `twilight-butterfly-42`, 100M): **0 falls, 0.678 m/s (97 %), RMS 8.3°**, trunk
  0.283 m, action rate 0.053, 6 % saturated, knee / ankle qacc 57-115 rad/s²; touchdowns/s FR 0.86 / FL 1.68 / BR 1.65 /
  BL 0.88 (FL / BR: one extra ~46 mm, 0.07-0.09 s lift per cycle). With rigid loops the measurements are reliable: loop
  separation p99 0.68 mm, cranks on the design branch (deviation p50 0.0-0.6 deg, p99 < 3.1 deg). But the X4-36-L
  saturate (front RR 1 at 30 N.m 62-65 % of the time, hind RR 2 39-45 %, torque RMS 15-28 N.m) and the selection gives
  X8-150 everywhere (14.5 kg), while the design-branch torque (knee / ankle torque through the Jacobian) is only 4-7 N.m
  RMS. Not chatter at 100 Hz, not knee / ankle limits (never reached), not knee / ankle damping (0.1-1 N.m). Cause:
  **the PD vibrates the crank rotor**: crank accelerations 1100-2300 rad/s² RMS (in every A par run; 02-59-27 up to
  5800; only 09-30-53, with the implicit XML crank damping, 240-1250), and armature (0.01) x qacc explains the motor
  torque with correlation 0.94-0.99. TFPDControl computes the D term explicitly: kd dt / I = 25 x 0.001 / 0.01 = 2.5 > 2,
  numerically unstable with the Euler integrator, a limit cycle bounded by the 30 N.m saturation. With 18-36-04's policy
  (no training), crank torque RMS / time at 30 N.m: kd 25 22.2 N.m / 32 %; kd 12 5.0 / 0.3 %; kd 8 5.3 / 0.4 %; kd 5
  5.6 / 0.4 %; 0 falls in all; kd 12: 0.719 m/s, RMS 8.6°.
- Stage 10 `conf_rr_apar_tf_half_df_x436_ndr_kd12.yaml`: 18-36-04 with `d_gain` 12 (kd dt / I = 1.2, damping ratio ~1.06
  on the rotor, PD ~2 ms << tf_tau 14.6 ms), 100M. Run **2026-11-20/20-23-08** (W&B `robust-sky-43`): 0 falls,
  0.696 m/s, crank torque RMS 5.2 N.m (0.4 % at 30 N.m): torque fixed. But RMS 10.0° (its start: 8.6°) and the
  mid-stance foot lifts spread to every leg (touchdowns/s FR 1.63 / FL 1.57 / BR 3.20 / BL 1.65); `saved` no better
  (RMS 10.4°).
- Stage 11 `conf_rr_apar_tf_half_df_x436_ndr_kd12_c15.yaml`: back to 18-36-04 (best imitation), kd 12, `contact_w_sum`
  0.5 -> 1.5 against the mid-stance lifts, 60M. Run **2026-11-20/21-36-49** (W&B `happy-blaze-44`): worse, RMS 11.9°
  (FR ankle 26.7°), touchdowns/s 1.65-2.45 (contact weight did not remove the lifts), crank torque RMS 5.5 N.m.
  Pattern: every training with kd 12 degraded imitation and added lifts; the D term also damps the leg at
  touchdown. With 18-36-04's policy (no training): kd 18 at 1 ms -> 0 falls, 0.692 m/s, RMS 8.4°, crank torque RMS
  4.8 N.m; **kd 25 at a 0.5 ms step (`timestep 0.0005`, `n_substeps 20`, kd dt / I = 1.25) -> 0 falls, 0.663 m/s,
  RMS 8.2°, touchdowns/s 0.86 / 1.68 / 1.64 / 0.89 (= the 1 ms gait), crank torque RMS 4.7 N.m**: the policy did not
  depend on the vibration. Saved as `artifacts/trained_agents_rr/2026-11-20/18-36-04_dt05/` (README inside).
  Motors with that gait (rigid loops, stable PD; `agente_apar.py --agent 2026-11-20/18-36-04_dt05`): simulated motor
  torque (actuator_force) RMS 2.9-6.0 N.m (X4-36-L nominal 10.5), p99 9-25 N.m except hind RR 1 (BR p99 = 30, at the
  peak ~2 % of the time), cranks <= 101 rpm (111), loop p99 0.69 mm, cranks on the design branch (p99 < 3.1 deg). So in
  this simulation the **X4-36-L is enough**, tight on the peak of the hind RR 1 (no 20 % margin). The automatic
  selection (both variants now agree) still asks X6-50-L / X8-150 (12.3 kg) only through the peak criterion
  (1.2 |tau|max): the inverse dynamics reconstructs hind peaks of 37-61 N.m (p99 33-46), above what the simulated motor
  ever gave (30 N.m) while producing the same gait.
- Stage 12 `conf_rr_apar_tf_half_df_x436_ndr_dt05.yaml`: 18-36-04_dt05 fine-tuned on the 0.5 ms step (kd 25), original
  rewards, 60M (~2x slower per step). Run **2026-11-20/22-33-59** (W&B `scarlet-wood-45`): worse than its start again:
  0 falls, 0.684 m/s, RMS 9.6° (FR ankle 18.8°), touchdowns/s 1.60 / 2.79 / 2.43 / 1.66, deterministic reward 3.83
  (start ~4.0); crank torque RMS 4.7 N.m. Third fine-tune in a row that degrades a good start; std small (0.02-0.07)
  but growing (ent_coef 0.01), speed up 0.663 -> 0.684 while the imitation got worse (rootvel_w_sum 2.0).
- Polish: same config, `finetune.experiment.lr=3e-5 +finetune.experiment.ent_coef=2e-3
  finetune.experiment.total_timesteps=30e6` from 18-36-04_dt05. Run **2026-11-20/23-56-01** (W&B `pleasant-meadow-46`):
  **better than its start** (first fine-tune that improves a good gait): 0 falls, 0.667 m/s, **RMS 7.8°** (8.2), reward 4.10
  (4.03), touchdowns/s 0.85 / 1.67 / 1.65 / 0.88 (FL / BR keep one small extra lift per cycle), action rate 0.051.
  Motors with its gait: simulated motor torque RMS 2.9-6.1 N.m, only hind RR 1 reaches 30 N.m (1.9 % of the time; BL RR 2
  0.5 %, FL RR 2 0.4 %), cranks <= 101 rpm, loop p99 0.69 mm, cranks on the design branch (p99 < 3 deg); the inverse-
  dynamics selection: X4-36-L front RR 1, X6-50-L front RR 2 and hind RR 2, X8-150 hind RR 1, 10.4 kg (peak criterion).
  Second polish round from it (same overrides): run **2026-11-21/00-44-17** (W&B `radiant-universe-47`): 0 falls,
  0.667 m/s, **RMS 7.56°**, reward 4.13, touchdowns/s 0.85 / 1.67 / 1.64 / 0.88, crank torque RMS 4.7 N.m.
  Third round from it (stop when a round gains < 0.2 deg): run **2026-11-21/01-28-15** (W&B `revived-forest-48`): 0 falls,
  0.664 m/s, **RMS 7.41°** (-0.15: polishing stopped), reward 4.14, action rate 0.049, 5.7 % saturated, touchdowns/s
  0.85 / 1.66 / 1.64 / 0.88.
- **Final agent of this chain: `artifacts/trained_agents_rr/2026-11-21/01-28-15/PPOJax_final.pkl`** (revived-forest-48):
  A par linkage, rigid loops, X4-36-L mass model (6.77 kg) and limits (30 N.m, torque-speed envelope, 600 dps), stable
  PD (kd 25 on a 0.5 ms step), half-speed longer-stance reference. 0 falls in 32x1000 steps, 0.664 m/s (95 % of 0.70),
  knee / ankle RMS 7.4° (fresh-salad-25: 8.3°), trunk 0.284 m. Motors with its gait: simulated motor torque RMS 3.1-6.0
  N.m (X4-36-L nominal 10.5), only hind RR 1 at the 30 N.m peak (1.9 % of the time), cranks <= 100 rpm (111), loop p99
  0.70 mm, cranks on the design branch (p99 <= 3.1 deg): **in this simulation 8 x X4-36-L carry the gait**, without the
  20 % peak margin on the hind RR 1. The inverse-dynamics selection (peak criterion) asks X4-36-L front RR 1, X6-50-L
  front RR 2, X8-150 hind (11.5 kg). Remaining: FL / BR one small extra foot lift per cycle (~4-5 cm).
  Lessons of the chain: (1) the MuJoCo default loop solref (0.02) let the closed loops stretch up to ~2 cm: use
  `--loop-solref "0.004 1" --loop-solimp "0.95 0.99 0.001"`; (2) TFPDControl's explicit D term needs kd dt / I < 2
  (kd 25, armature 0.01 -> timestep <= 0.8 ms; 0.5 ms used), otherwise the PD vibrates the crank rotor and the motor
  torque is inflated; (3) to polish a good agent use lr 3e-5 and ent_coef 2e-3 (lr 1e-4 / ent_coef 0.01 degraded it
  three times in a row).

### 2026-11-19 — "A par" linkage, G(s), half-speed gait

- **Model** `simulation/assets/xml/senecabot_loco_rr_apar.xml`: `python -m geometry_opt.make_rr_xml --policy apar
  --ctrl-from v140` (from `simulacion/`). Same as `senecabot_loco_rr.xml` except the bar mechanisms: linkage "A par"
  (`../geometry_opt/results/linkage_apar.csv` = `../analisis/dimensionamiento_rr/results/mecanismo/linkage_combo_5_10.csv`,
  front w=5 + hind w=10). Same masses, damping and torque limits (the user asked for only the link lengths + G(s)).
  `make_rr_xml --policy` now also takes `apar` or a .csv path; `--ctrl-from` copies another design's torque ranges.
- **Reference** `data/processed_data/trajectory_adapted_rr_apar_0p70.npz`: `trajectory_generation_rr --policy apar
  --xml <that xml> --root-speed keep --time-scale 2`. New `--time-scale k` (default 1 = unchanged, verified
  bit-identical): the same joint / root / foot paths k times slower (cubic spline on positions, slerp on the root
  quaternion, root velocity / k, joint velocities re-differentiated; same 200 Hz). Cycle 0.635 -> 1.27 s, root
  1.40 -> 0.70 m/s ("half-speed gait" of `../analisis/mecanismos_rr/`); even frames equal the 1.40 m/s reference,
  joint-velocity RMS/p99 x0.50. New `--xml`: the RR model the linkage belongs to.
- **Env**: fork `SenecaBotRR(xml_file=...)` (see `SENECA_LOCAL_CHANGES.md`), set as `env_params.xml_file`.
- **Start policy** (`finetune.fit_actor_head_to_init_gait`, new options): `ik_linkage: apar` fits the actor output
  layer to the A par crank angles that, by inverse kinematics on the design branch, put the knees / ankles where the
  init agent (20-50-08, A actual) puts them (the observation is knee / ankle, the same for every linkage);
  `init_reference` runs the init agent on its own reference. All of 20-50-08's gait is reachable with A par.
- **Config** `conf_rr_apar_tf.yaml`: fine-tune of 20-50-08, TFPDControl with A par action ranges (union L/R of the IK
  of 20-50-08's gait and of the A par reference, +10 %), `init_std 0.15`, `rootvel_w_exp 10`, 100M.
- Run **2026-11-19/23-41-46** (W&B `k0xxm90p`, 100M in 2.3 h): head fit R² 0.994-0.999, 0 % of targets outside the
  action range. Result: 0 falls in 32x1000 steps, knee/ankle RMS 7.4° (FL ankle 19°, bias -14°), ~0.86
  touchdowns/s (BL 1.64), trunk 0.265 m (ref 0.305), 4 % saturated actions, but **speed -0.03 m/s** (ref 0.70): it
  steps in place. The half-cadence reference keeps the 1.40 m/s stride (0.89 m per 1.27 s cycle, 4.4x its no-slip
  foot sweep), so imitating the joints does not move the robot, and with `rootvel_w_sum 0.5` / `rootvel_w_exp 10`
  walking at 0.70 m/s paid only ~0.4 per step more than standing (total ~2.3).
- A fine-tune of 23-41-46 with `rootvel_w_sum 2.0` / `rootvel_w_exp 8` (W&B `desert-river-28`) was stopped at 35M
  (per-step reward suggested ~0.05 m/s) when the user chose a two-stage fine-tune of fresh-salad-25 (= 20-50-08)
  instead of changing the reference stride:
  1. `conf_rr_apar_tf_1p40.yaml`: only the XML changes (A par, head refitted by IK), on the A par version of the
     same 1.40 m/s reference (`trajectory_adapted_rr_apar_1p40.npz`; the 0.70 one is this file time-stretched x2)
     with 20-50-08's own weights, 60M. Run **2026-11-19/21-53-36** (W&B `icy-microwave-29`): 0 falls, RMS 7.6°,
     1.67 touchdowns/s on every foot, but **-0.13 m/s** (ref 1.40): the mechanism change alone already loses the
     forward gait. `start_policy.py` (new: saves a fine-tune's start policy as a .pkl, no training) showed why: the
     fitted start policy falls after 12 steps (0.12 s) in all 32 envs, also deterministic; 20-50-08's own start on
     A actual lasted 0.4 s. On the first steps it commanded ~the action center (the fit skipped the first 20 steps
     and 20-50-08 never falls, so it never saw reset states); with `skip_steps 0`, `n_envs 2048`, `n_steps 120`
     the commands point the right way but far from the reset pose (front RR 2 and FL RR 1 saturated from step 0,
     front-left leg collapses): 20-50-08's gait is not the reference's (FL ankle bias -14°, RMS 18°) and on A par
     the transient knocks it down. So PPO relearns balance almost from scratch and, with `rootvel_w_sum 0.5`,
     ends on the in-place / backward optimum (as 06-43-54 / 08-21-19).
     Rerun with `rootvel_w_sum 2.0`, `rootvel_w_exp 4` (standing 0.15, 1.1 m/s 1.8) and the refit with reset
     states: **2026-11-19/23-08-29** (W&B `frosty-resonance-30`, 60M in 55 min): **1.34 m/s (96 %), 0 falls in 32x1000 steps,
     knee/ankle RMS 9.7°, 1.66-1.67 touchdowns/s on every foot**, but jerky: 18 % saturated actions, action rate
     0.26 (20-50-08 0.12), ankle qacc 137-255 rad/s².
  2. `conf_rr_apar_tf_half.yaml`: 23-08-29 on `trajectory_adapted_rr_apar_0p70.npz`, `rootvel_w_sum 2.0` /
     `rootvel_w_exp 8` (0.67 at 1.34 m/s, 0.54 standing, 2.0 at 0.70), `action_rate_w` / `action_jerk_w` 0.5, 60M.
     Run **2026-11-20/00-05-50** (W&B `dainty-frog-31`, 60M in 1 h): **0 falls, 0.67 m/s (96 % of 0.70), RMS 9.9°**,
     knees / ankles at the reference's 0.79 Hz, action rate 0.15, but 12.8 % saturated actions: the cranks want
     angles outside the action range (unclipped commands down to -1.8 / up to +2.1, e.g. FR RR 1 to -15° against a
     range of 26-131°). Touchdowns/s FR 1.64, FL 2.25, BR 0.88, BL 1.66 against 0.79: the extra touchdowns are
     support taps during the reference's swing (the agent's foot is down 17-47 % of the reference swing, 88-100 %
     of its stance). The time-stretched reference keeps the sheep's 1.40 m/s duty factor (label stance 33-48 %),
     which at 0.70 m/s leaves too few feet on the ground; fixing that would mean changing the reference.
  3. `conf_rr_apar_tf_half_range.yaml`: wider action range (union L/R of stage 2's range and its unclipped commands
     p0.2-p99.8, +10 %). New `finetune.remap_action_range`: rescales the output layer and `log_std` so the start
     policy commands the same angles (checked, max diff 6e-4 action units, float32 rounding). The start policy
     alone (`start_policy.py`, no training) already gives 0 falls, 0.68 m/s, RMS 9.9°, **0.02 % saturated**.
     `action_rate_w` / `action_jerk_w` 0.5 -> 1.0 (same angle step = smaller action step), 40M.
     Run **2026-11-20/01-22-23** (W&B `revived-butterfly-32`, 40M): smoother but worse imitation: 0 falls, 0.59 m/s,
     RMS 11.6° (ankles 14-19°), 0.6 % saturated, touchdowns/s FR 1.66 / FL 0.95 / BR 1.63 / BL 0.88. The doubled
     smoothness weight traded imitation for smoothness. Its `PPOJax_saved.pkl` falls in all 32 envs.
     The start policy is kept as `artifacts/trained_agents_rr/2026-11-20/00-05-50_wide_range/` (README inside).
     Rerun with `action_rate_w` / `action_jerk_w` 0.5 (command-line overrides
     `finetune.experiment.env_params.reward_params.action_rate_w=0.5 ...action_jerk_w=0.5`): **2026-11-20/02-12-39**
     (W&B `driven-dream-33`, 40M): 0 falls, 0.667 m/s, RMS 10.0°, 1.1 % saturated, action rate 0.09, touchdowns/s
     FR 0.88 / FL 2.08 / BR 0.87 / BL 1.68 (ref 0.79): FR lost its extra tap, FL / BL keep them.
  4. The user asked for results like fresh-salad-25 (20-50-08: RMS 8.3°, ~1 touchdown per cycle) and agreed to
     change the reference "if it does not look unnatural". New `trajectory_generation_rr --swing-scale s` (with
     `--time-scale k`; `_leg_time_warp`): each leg's swing lasts s times its input swing (instead of k) and its
     stance takes the rest of the cycle, as animals do when they walk slower (swing time ~constant, stance grows).
     Every leg keeps exactly the input's joint path (all its joints, loops closed: 2e-6 m); only the timing within
     the cycle changes (Gaussian-smoothed rate, sigma 6 input frames, anchored at mid-swing so the footfall
     sequence is kept); the root keeps the uniform stretch. The input must be exactly periodic (127 frames, checked).
     `trajectory_adapted_rr_apar_0p70_df.npz` = `--time-scale 2 --swing-scale 1.25`: stance label 33-48 % -> 50-62 %,
     foot below 37 mm 5-14 % -> 11-18 %, one foot in stance 41 % -> 1 % of the cycle (2 / 3 feet 76 / 22 %; figures
     and script in `../analisis/referencia_media_velocidad/`), p99
     joint speeds between the 0.70 and the 1.40 references (front knee 3.1 rad/s, front ankle 7.8). Hind feet dip
     4-7 mm lower at the end of stance (BR 23 mm, 2 mm into the floor) since the root keeps its uniform timing.
     `conf_rr_apar_tf_half_df.yaml`: 02-12-39 on that reference, rewards as stage 3b, 60M.
     Run **2026-11-20/02-59-27** (W&B `upbeat-elevator-34`, 60M in 1 h): **0 falls, 0.654 m/s (93 %), knee/ankle RMS
     7.0°** (ankles 5.8-9.6°, was 11-15°), 0.6 % saturated, action rate 0.095, trunk 0.274 m (ref 0.305).
     Compared with fresh-salad-25 (20-50-08 at 1.40 m/s: 80 %, RMS 8.3°, 0.9 % saturated, action rate 0.12) it is
     equal or better on every metric. Touchdowns/s FR 1.63 / FL 1.67 / BR 0.86 / BL 1.66 (ref 0.79), but the
     foot-height traces show one main swing per cycle on every leg: on FR / FL the extra "touchdown" is a 2 cm,
     0.03 s scuff while lowering the foot; on BL it is the reference's hind-stance hump (after the double-dip
     flattening the hind foot of the reference rests on a ~50 mm plateau with a bump, above the 37 mm contact
     height), which the agent copies by lifting the foot again after touching down. BR is clean.
     Start of this stage = 02-12-39 (the stretched reference); the change of reference alone cut the RMS by 3°.

### 2026-11-11 — RR fine-tune with position control through the MyActuator transfer function

New config `simulation/training/conf_rr_finetune_tf.yaml`: fine-tune of the chosen RR agent
(`trained_agents_rr/2026-11-04/17-37-28/PPOJax_final.pkl`, reference `trajectory_adapted_rr_1p40.npz`) with
`control_type: TFPDControl` (fork, see `SENECA_LOCAL_CHANGES.md` 2026-11-11): the policy commands crank angles,
filtered by the transfer function identified on the real MyActuator in mode 0x400,
G(s) = 1.0130 / (0.01461 s + 1) * exp(-0.00534 s), and tracked by a PD (kp 3200, kd 25) saturated at the motor
torque limits. Action centers / half ranges: center and 1.5x the half range of each crank in the reference.
The init agent used torque control, so `finetune.py` got a `finetune.reset_actor_head` option (zero output layer of
the actor: start action 0 = center pose; the start check then compares only the value). With it the run is close
to a from-scratch training: `init_std 0.3`, `action_rate_w / action_jerk_w 0.1`, 100M steps.
Run: `python simulation/training/train.py --config-name conf_rr_finetune_tf`.

- First complete run **2026-11-11/06-43-54** (100M, `rootvel_w_exp 20` inherited from 17-37-28): 0 falls in
  32×1000 steps, knee/ankle RMS 5.4° (17-37-28: 9.6°), 1.67 touchdowns/s per foot, but **speed −0.34 m/s**: it
  learned the leg motion and never to move forward. The speed term is `exp(-w * mean((v - v_ref)^2))` over
  (vx, vy, yaw rate), ≈ 2e-6 for a robot standing still with w = 20, so it gives no gradient to a policy that
  starts from the center pose. The YAML now sets the from-scratch value `rootvel_w_exp: 4.0` (0.074 at rest).
  (An earlier attempt, 2026-11-10/22-21-31, was killed at 15M by an out-of-memory caused by a second GPU process.)
- Second run **2026-11-11/08-21-19** (`rootvel_w_exp 4`): same result, 0 falls, RMS 5.4°, **speed −0.34 m/s**, so
  the speed weight was not the cause. Diagnosis (foot loops x/z relative to the trunk, contact = foot site < min+3 mm):
  17-37-28 sweeps the planted foot backwards at −0.6 m/s relative to the trunk (fat loops, same orientation as the
  reference); the TF agent's loops are collapsed (signed area 0–0.5× the reference, hind ones flat or reversed) and the
  planted foot moves *forwards* (+0.25…+0.34 m/s), pushing the body back. The reference has no real stance (its foot
  touches the ground at one point of the loop: kinematic reference at 7× the no-slip speed), so imitation does not fix
  the direction; with the actor head reset, PPO lands on the collapsed-loop optimum where the speed term is ~0.01.
- **Fix (user chose: start from 17-37-28's gait).** `finetune.actor_head_from_init` (new,
  `finetune.py::fit_actor_head_to_init_gait`) replaces `reset_actor_head`: 17-37-28 runs deterministically in its own
  torque env (512 envs × 300 steps); the actor output layer is refitted by ridge least squares, on the init agent's
  last hidden layer, to the action whose steady-state TFPDControl output is the crank angle `lead_steps` (2 = lag of
  G(s)) control steps ahead. R² 0.993–1.0. Building it showed that **17-37-28 swings the RR 1 cranks over 60–120°**
  (e.g. fl_rr1 −87…+34°, reference −12…+4°) with the knees still on the reference (the RR 1 linkage is insensitive
  away from the reference pose, and left/right use different crank branches: fr_rr1 median +1°, fl_rr1 −38°). The
  old action range (center ± 1.5× the reference half range) left 34 % of that gait outside |a| ≤ 1, so the YAML now
  uses the union of 17-37-28's and the reference's crank ranges +10 % (`action_center_deg` / `action_half_range_deg`)
  and `init_std 0.15`. Closed-loop check of the fitted start policy without PPO: it still falls every ~0.4 s, also
  with an ideal G(s) (a stiff position servo is not the torque controller 17-37-28 balanced with; 17-37-28 itself
  with a 20 ms torque delay falls 123 times in 32×600 steps), so PPO has to learn the balance; the fit gives it the
  forward gait and the crank range. Run **2026-11-11/20-50-08** (100M, best val-return 198.8 at the end):
  **1.125 m/s (80 % of the reference), 0 falls in 32×1000 steps, knee/ankle RMS 8.3°** (17-37-28: 1.156 m/s, 9.6°),
  torso 0.274 m, 1.66–1.70 touchdowns/s except BR 2.42 (the known hind rebound), 0.9 % saturated actions.
  This is the TF agent used in `../analisis/energia_rr/`.

### 2026-11-10 — moved into the unified `Tesis-Senecabot` repository

`Definicion-Senecabot` and `Senecabot_mini` were merged (with their git history) into `Tesis-Senecabot`. This
folder now lives at `Tesis-Senecabot/simulacion/seneca_loco/`. Sibling folders moved: `analisis_microsaltos/` →
`../analisis/microsaltos/`, `diagnostico_microsaltos/` → `../analisis/microsaltos_traseros/`, `analisis_rr/` →
`../analisis/pata_rr/`, `pruebas_pendiente/` → `../analisis/pendientes/`, `my actuator/` → `../catalogo_myactuator/`
(full table in `../../docs/rutas_antiguas.md`). Code changes: only the `SENECA_HOME` fallback in the five
`simulation/training/conf*.yaml` (now `/home/andre/Tesis-Senecabot/simulacion/seneca_loco`). Older entries below
keep the old paths. Set `SENECA_HOME="$HOME/Tesis-Senecabot/simulacion/seneca_loco"`.

### 2026-11-04 — RR model (no hip, knee/ankle driven by RR linkages) trained to replicate knee + ankle

- **Model:** `simulation/assets/xml/senecabot_loco_rr.xml`, generated by `../geometry_opt/make_rr_xml.py`. Bars now
  in the leg plane (`PLANE_OFFSET = 0`), knee pivot raised so the pivot B touches the torso underside.
- **Reference:** `python -m simulation.mocap.trajectory.trajectory_generation_rr` -> `trajectory_adapted_rr.npz`.
  knee_RR = absolute tibia pitch w.r.t. the torso in the RRR reference, ankle unchanged, bar joints by linkage IK
  (loops close to 1.5e-6 m). The root is lowered and pitched (7.4° nose-down) so stance feet touch the floor
  (0.027 m), and its travel is scaled to the RR no-slip speed (0.242 m/s).
- **Env/config:** fork env `SenecaBotRR` (8 crank actions, knee/ankle observations); `conf_rr.yaml`:
  `joints_for_mimic` = root + knee + ankle, site terms 0, qpos/qvel weights 1.1/0.65, action_rate/jerk 0.1,
  joint_torque_coeff 0.0033, early termination `root_height_margin: 0.06`. Top-level `reference:` key read by
  `train.py`. `conf_rr_finetune.yaml` continues an RR agent; `finetune.py` now accepts an unchanged observation
  layout. `simulation/training/eval_rr.py` = headless evaluation (falls, speed, knee/ankle RMS and bias, height,
  action saturation, `--video`).
- **Runs (30M each, `artifacts/trained_agents_rr/`):** reward clipped to 0 with the RRR weights (2026-11-03
  21-47-29, stopped); then crouched walkers (23-30-54, 00-12-36, fine-tunes 01-00-10, 01-33-55: trunk 0.25 m,
  RMS 17-21°); with the height termination 02-05-02 (from scratch, RMS 10.1°) and its fine-tune **02-36-45** = best
  RR agent: 0 falls in 32×1000 steps, speed 0.235 m/s (97 % of the reference), trunk 0.334 m (ref 0.368),
  knee/ankle RMS 8.8° (hind legs ≈ 5°, front ankles 16-19°), crank actions never saturate.
- **1.40 m/s variant** (the speed of interest): `trajectory_generation_rr --root-speed keep --out
  data/processed_data/trajectory_adapted_rr_1p40.npz` (same joints, only the root travel differs), trained with
  `reference=data/processed_data/trajectory_adapted_rr_1p40.npz experiment.env_params.reward_params.rootvel_w_exp=4.0`.
  06-52-51 (30M from scratch, RMS 11.2°) and its fine-tune **07-19-30** = best 1.40 m/s RR agent: 0 falls, 1.399 m/s
  (100 %), trunk 0.352 m (ref 0.368), knee/ankle RMS 9.3° (front 7-8°, hind ankles 13-15°), crank actions at the
  limit 1.2 % of the time.
- **Level trunk + smoothness (current model):** `make_rr_xml.py` now keeps the RRR knee-pivot offset: the front
  pivot B touches the torso underside, the hind pivots sit 35 mm (RRR offset) + 45.6 mm (`HIND_EXTRA_RAISE`) higher,
  beside the torso box, so the RR reference walks with the trunk level (pitch 0, was 7.4° nose-down). References
  regenerated (no-slip speed now 0.318 m/s). Agents before this change (up to 08-59-57) belong to the old geometry.
  `conf_rr.yaml`: per-foot `contact_ref_frac: [0.3, 0.3, 0.5, 0.5]` (the hind reference stance is a double dip;
  0.3 rewarded a micro-hop). Smoothness fine-tune adds `action_rate_w/action_jerk_w 0.5` and the new fork term
  `qacc_w 0.1`. Runs (1.40 m/s): 09-43-49 (30M scratch, RMS 11.7°) -> fine-tune **10-10-34** = current best: 0 falls,
  1.257 m/s (90 %), trunk level at 0.314 m (ref 0.342), knee/ankle RMS 10.3°, ~1.66 touchdowns/s on every foot (no
  micro-hops), hind knee accelerations 142-156 rad/s² (223-226 before the smoothness fine-tune), action rate 0.040
  (0.057), jerk 0.023 (0.044).
- **Mounting inside the torso + hind reference fix (no agent yet):** `make_rr_xml.py` mounts every leg inside the
  torso box (`PIVOT_INSET` 2 mm): front knee pivot O just above the torso underside (no plate), hind knee pivots
  8.06 cm higher (level trunk), hind legs moved 2.7 cm forward so their crank pivot B is inside the box. The agent
  10-10-34 belongs to the previous geometry (copy of its XML in `../analisis_rr/senecabot_loco_rr_10-10-34.xml`).
  `trajectory_generation_rr.flatten_double_dip` removes the hind feet's double-dip descent (foot came down to 2.7 cm,
  re-rose 1.7 cm, then landed; the agent copied it as a double knee peak): the foot path from swing apex to stance
  minimum becomes a monotone smoothstep, knee/ankle by foot IK, cycle closed with 10 harmonics. Hind knee/ankle
  reference accelerations 44/81 -> 29/56 rad/s², hind ankle min -80° -> -65° (stop -85°). `--keep-hind-double-dip`
  restores the old reference. `conf_rr.yaml`: `contact_ref_frac` back to 0.3 (the double dip is gone),
  `joint_limit_w 0.5` / `joint_limit_margin_deg 5` (new fork term). Plots, GIF and 2D geometry figure:
  `../analisis_rr/patas_rr.ipynb`.
- **Agents on the current geometry (1.40 m/s):** 16-04-02 (30M scratch, `conf_rr.yaml`: RMS 10.4°, hind legs
  5-7°, 0.80 of the reference speed) -> smoothness fine-tune **16-41-28** (action_rate/jerk 0.5, qacc_w 0.1): 0
  falls, knee/ankle RMS 9.9° (hind 5.6-9.5°, front ankles 16°), hind knee accelerations 95-100 rad/s² (10-10-34:
  281-307), no joint on its stop, but 0.99 m/s (70 %) and a 1.5-2.5 cm rebound of the hind feet after landing
  (BR crosses the contact threshold: 2.8 touchdowns/s) and a +25° front-knee overshoot in swing.
- `flatten_double_dip` now changes only the bump (the earlier version replaced the whole apex-to-stance descent and
  moved the hind ankle up to 16°): from the first low point the foot no longer re-rises and joins the original
  descent with a cubic Hermite (same slope at the joint); every other frame is the original. Hind knee/ankle RMS
  deviation from the original 1.8/3.5° (was 3.2/6.1°), hind ankle min -69°.
- Fine-tune **17-37-28** (from 16-41-28, new reference, `rootvel_w_exp 20`, foot tracking: `sites_for_mimic` = base
  + 4 feet, `rpos_w_sum 0.5 / rpos_w_exp 400`, `rvel_w_sum 0.15 / rvel_w_exp 2`): 0 falls, 1.156 m/s (82 %),
  knee/ankle RMS 9.6° (hind 4.6-9.4°), 1.65-1.69 touchdowns/s on every foot. The hind feet still rebound ~2 cm after
  landing (peak 34-37 mm, just below the 37 mm contact threshold): the trunk walks 3.5 cm below the reference
  (0.271 vs 0.305 m), so the foot reaches the floor during the reference's 50 mm pause before its last descent, and
  the foot contact is very soft (`solimp 0.015 1 0.022`, up to 13 mm penetration).
- Fine-tune 18-32-41 (from 17-37-28, only `root_height_margin` 0.06 -> 0.03): worse. The trunk rose 1.4 cm (0.285 m)
  but the hind rebound grew (two or three ~2-3 cm bounces per landing, BR 5.1 / FL 3.5 touchdowns/s), front ankles
  RMS 21-28°, 3 of 32 episodes end on the stricter height limit; it only stopped terminating at ~18M of 30M. The
  rebound is not caused by the low trunk; next candidate is the very soft foot contact. 17-37-28 stays the best agent.
- **Chosen RR agent: 17-37-28** (`artifacts/trained_agents_rr/2026-11-04/17-37-28/PPOJax_final.pkl`, 1.40 m/s,
  current geometry and reference). The foot-contact stiffness was left as in the original model.
- Open-loop PD replay of the reference falls sideways in ~0.7 s for both the RR and the RRR model: balance is
  learned, the crouch was a reward/termination issue, not a torque limit (static crank torques of the reference
  stance are 2-32 N·m against 32-120 N·m limits).

### 2026-09-29 (later) — slope fine-tune with a task reward (`conf_finetune_slope_task.yaml`)

- **Why:** the imitation fine-tune (`conf_finetune_slope.yaml`, below) keeps rewarding the flat-ground
  reference relative to the slope surface (posture, joint angles, 1.40 m/s) and ends the episode when the
  trunk stops being parallel to the slope. Goats change gait and posture on steep ground.
- **What:** `train.py --config-name conf_finetune_slope_task` starts from v140 with `SlopeLocomotionReward`
  (progress along the fall line, alive bonus, stability, energy, foot slip, air time, and MimicReward's
  smoothness terms; no imitation term), `UprightTerminalStateHandler` (fall = trunk >50° from gravity-up or
  root <0.15 m) and `critic_warmup_updates: 10`. The same `SlopeRandomizer` ±30° and `gravity_obs` are
  used. v140's reference goal stays in the observation, because the network depends on it as a
  rhythm/phase input, and the reference still gives the initial states; nothing rewards following it.
  `finetune.resolve_config` now drops the init agent's `<kind>_params` when the fine-tune changes
  `<kind>_type` (reward, terminal state, ...), instead of merging MimicReward keys into the new reward.
- **Result:** run `artifacts/trained_agents/2026-09-29/18-49-47` (W&B `hvruinbk`), 100M steps in ~35 min.
  Reward per step rose from 0.69 to 1.55. Final checkpoint, same fall criterion as v140 (trunk >50° from
  vertical): no falls from −35° to +30°, 22% at +35°, where v140 falls from +25° and at −35°. Speed stays
  at 1.33–1.46 m/s on every slope, where v140 goes from 2.15 downhill to 0.56 m/s uphill. Uphill cost of
  transport at 20° is 1.6 against v140's 4.2. The cycle period is unchanged (0.63 s, the reference clock).
  Analysis and figures are in the repo-level `pruebas_pendiente/` (`visualize_slopes.ipynb`).
- **Caveat, checkpoint selection:** `PPOJax_saved.pkl` (best validation return) is effectively random here.
  Validation episodes last 100 steps (1 s), so its return only counts episodes that fell within that
  second (0.0 in 9 of 24 evaluations). Use `PPOJax_final.pkl` or the slope tests to choose.
- `simulation/analysis/debug_agent.py::rollout` skips the MimicReward term breakdown (`c_*` keys) when the
  env's reward is not MimicReward. It used to crash on agents trained with another reward.

### 2026-09-29 — slope fine-tune of v140 (`conf_finetune_slope.yaml`, `finetune.py`)

- **Why:** slope tests (repo-level `pruebas_pendiente/`) showed v140 is blind to the slope and falls
  beyond ~20–25° uphill (grip, then the gait stalls) and ~25–30° downhill (pitches nose-down); the
  actuators never saturate.
- **What:** `python simulation/training/train.py --config-name conf_finetune_slope` fine-tunes from a
  saved agent. `finetune.py` takes the experiment config saved inside the agent's .pkl (not conf.yaml)
  merged with `finetune.experiment`; maps the weights onto the new observation layout by observation
  name, with zero input weights for the added entries, so the start policy and value are exactly v140's
  (asserted); measures the normalization of the added entries with the v140 policy; fresh optimizer.
  The config adds `gravity_obs` (trunk-frame gravity, 3 obs → 361) and `SlopeRandomizer` (±30°, uniform
  per episode; the curriculum is available but off), lr 5e-5, 100M steps, and trains explicitly on the
  1.40 m/s reference (`trajectory_adapted.preRootSpeed.bak.npz`) whatever the active
  `trajectory_adapted.npz` is. New fork pieces in `loco-mujoco-seneca/SENECA_LOCAL_CHANGES.md`.
- `train.py` without a `finetune` block is unchanged.

### 2026-09-27 — active reference switched back to 1.40 m/s (A/B run)

- `data/processed_data/trajectory_adapted.npz` is again the **1.40 m/s** (mocap-speed) reference, for a
  100M run with the new reward terms but the original speed (run 2026-09-27/18-22-14, W&B 88fqa0qs,
  override `rootvel_w_exp=4.0`). The 0.218 m/s no-slip reference is kept as
  `trajectory_adapted.noslip_0218.npz` (agent 2026-09-27/07-12-14 was trained on it); copy it back
  over `trajectory_adapted.npz` (or regenerate with option 2) to use it again.

### 2026-09-27 — fixed the mjwarp in-step reset (episode-length "drop" in training)

- **Why:** unique-yogurt-4 / worthy-dragon-5 showed an abrupt, permanent drop of Mean Episode Length
  (~910 → ~630) and Return at 25.8M / 36.0M. Not a policy regression: the mjwarp in-step reset only
  zeroed qpos/qvel, so one env whose physics blew up kept a NaN `qacc_warmstart` and ended on every
  step forever (length-1 episodes dragging the mean). Reproduced by NaN injection.
- **What:** `loco-mujoco-seneca/loco_mujoco/core/mujoco_mjx.py` restores all per-env Data fields from
  the initial data on reset (see its SENECA_LOCAL_CHANGES.md). Runs before this date have the artifact
  in their W&B return/length curves; their saved agents are not affected.

### 2026-09-27 — reference root speed rescaled to the no-slip speed

- **Why:** the reference root travel was the sheep's T13 marker (1.40 m/s), but with the robot's
  shorter legs each foot sweeps only ~13 cm per 0.635 s cycle, so every stance foot slid at
  1.0–1.3 m/s. The rootvel reward then pushed agents to micro-hop to keep up.
- **What:** `simulation/mocap/cyclic.py` adds `no_slip_root_speed` (FK with the body still;
  speed minimizing stance-foot slip, stance = lowest 30% of foot height, same as `contact_ref_frac`)
  and `scale_root_speed` (scales root XY travel, XY qvel and per-cycle `dxy`; height, orientation,
  joints untouched). `make_looping_reference(root_speed=...)` and `trajectory_generation.py`
  (`+root_speed=no_slip|mocap|<m/s>`, default `no_slip`). Regenerated `trajectory_adapted.npz`:
  root 1.402 → 0.218 m/s (×0.155). Previous file kept as
  `data/processed_data/trajectory_adapted.preRootSpeed.bak.npz`; `+root_speed=mocap` reproduces
  it bit-exactly. Stance-foot world slip dropped from 102–134 to 58–67 cm/s; the remainder is in
  the joint angles themselves (feet move within "stance"), not fixable by root speed.
- **conf.yaml:** `rootvel_w_exp` 4.0 → 100.0 so standing still is still penalized at the new speed
  (0.21 of the term instead of 0.94).
- Agents trained before this date track the old 1.40 m/s reference; compare them with the old file.

### 2026-09-27 — anti-micro-hop reward terms (contact pattern + smoothness)

- **Why:** the 100M/300M rootvel agents (2026-09-26 19-22-10 / 20-48-32) micro-hop (2–3 touchdowns
  per cycle on one foot, hind feet barely lift; 61–73% contact agreement with the reference). The
  legacy `action_rate_coeff` is applied squared inside `MimicReward` (effective 6e-6, a no-op).
- **What:** `MimicReward` (loco-mujoco-seneca, see its `SENECA_LOCAL_CHANGES.md`) gains
  `contact_w_sum` (reward for matching the reference's per-foot stance/swing phase), `action_rate_w`
  and `action_jerk_w` (1st/2nd action-difference penalties, applied once). `conf.yaml` sets all three
  to 0.5 (calibrated on the 300M agent: contact ≈ +0.37/step, smoothness ≈ -0.25/step vs total ≈ 2.1).
  `simulation/analysis/debug_agent.py` breakdown adds `c_contact` / `c_smooth`; its rollout now resets
  the tracked last actions on episode reset, like the env.
- **Caveat:** the reference's root speed (1.42 m/s) exceeds what its leg sweep supports (~0.2 m/s
  no-slip), so the contact term pushes toward feet that stay down while sliding rather than hopping.

### 2026-09-26 — fixed scripted walk (`scripts/main.py`, launcher option 9)

- **Why:** `simulation/movement/walking.py` still read the legacy `*_shoulder_angle` CSV columns,
  but `ovino_angles.csv` names the middle segment `*_knee_angle` (see the rename note in
  `simulation/config/pipeline.py`), so the scripted walk crashed with `KeyError: 'fl_shoulder_angle'`.
- **What:** `ANGLE_COLS` and the per-step actuator reads now use `*_knee_angle`; dropped the now
  redundant `.replace("shoulder", "knee")`. Verified: renders `artifacts/figures/walking_simulation.mp4`.

### 2026-06-23 — comparable reference vs. policy 10 s clips

- **What:** new `simulation/analysis/render_clips.py` renders two 10 s MuJoCo mp4s with an identical
  base-following side camera (mediapy/ffmpeg, EGL): `reference_clip.mp4` (trajectory_adapted from
  step 0) and `policy_clip.mp4` (trained policy, **RSI off** so it resets to the SAME step-0 pose).
  Both → `artifacts/recordings/`, 500 frames @ 50 fps. 5_best_try survived the full 999/1000 steps.
- **Why:** RSI off makes the ideal motion and the learned motion start from the same canonical pose
  so they can be compared frame-for-frame. Verified frame 0 of both is the identical pose.
- Loads the model XML for rendering (no MJX needed there); only the policy rollout builds the env.

### 2026-06-20 (later 16) — "imitation targets" schematic (Idea A)

- **What:** new `simulation/analysis/gait_targets_figure.py` renders SenecaBot in a representative
  mid-stride pose (30 % of a reference gait cycle) and overlays, via an analytic world->pixel
  projection (free-camera, fovy 45), the three kinds of imitation target so the reader sees *what
  the agent tracks*: the 13 mimic SITES colour-coded by group (foot/shank/thigh/base), the 12 hinge
  JOINTS (magenta diamonds, hip/knee/ankle labelled on the front-right leg), and the base site (root
  pose). A legend + reward-term mapping (qpos / root / rpos / rquat / rvel) ties each to subsec 2.4.6.
  Body rendered lightly transparent; markers drawn in matplotlib on top (no occlusion). Output
  `schematic__imitation_targets__v1.{pdf,png}`.
- **NB:** the projection initially mirrored because the free-camera forward sign was flipped; correct
  is `forward = [cos(el)cos(az), cos(el)sin(az), sin(el)]`, `cam_pos = lookat - dist*forward`.
- Copied to `final_document/images/` and `../thesis-doc/assets/` (same name). Loads the model XML
  directly (no MJX/GPU needed); fast CPU/EGL render.

### 2026-06-20 (later 15) — gait-symmetry: `--agent` flag (reference vs. agent)

- **What:** added `--agent <pkl>` to `gait_symmetry.py`. Rolls out the policy (RSI off, single
  representative surviving env, 8×400 deterministic) via `build_env`+`rollout`, folds its qpos into
  a mean cycle, and runs the same symmetry metrics; with the default reference present it prints
  reference-vs-agent and writes `gait_symmetry_agent.{pdf,png}` (agent overlay) +
  `gait_symmetry_compare.{pdf,png}` (per-joint GSI@50 grouped bars).
- **Result (5_best_try):** reference 99.0 % symmetric vs **agent 69.3 %** (GSI@50 0.010 → 0.307).
  Asymmetry concentrates in the **hind limbs** (hind GSI 0.32 vs fore 0.29); the standout is
  **hind_knee**, whose contralateral correlation is ≈ −0.09 and best-fit lag tau* ≈ 1 % (not 50 %)
  — the two hind knees lost antiphase coordination. i.e. the policy did *not* fully preserve the
  reference's bilateral symmetry. (A genuinely discriminating thesis result, unlike the reference,
  which is symmetric by construction.)

### 2026-06-20 (later 14) — bilateral gait-symmetry metric

- **What:** new `simulation/analysis/gait_symmetry.py` — bilateral (left-right) symmetry of a
  processed trajectory. Folds the clip into one mean gait cycle (FR-hip-trough boundaries, circular
  phase grid), then per contralateral joint pair (fr<->fl, br<->bl × hip/knee/ankle) computes the
  phase-shifted symmetry index (best-fit lag tau* via circular RMS minimisation + fixed-50% residual,
  ROM-normalised, + Pearson corr of right vs. half-shifted left) and the Robinson SI on ROM/peak/mean.
  Prints a table; writes `artifacts/figures/thesis_eval/gait_symmetry.{pdf,png}` (per-pair overlay,
  Times New Roman).
- **Finding:** `trajectory_adapted.npz` is symmetric *by construction* — aggregate GSI@50 = 0.010
  (99 % symmetric), tau* = 50 % exactly, corr 1.00, Robinson SI ≈ 0 % on all 6 pairs (left legs are
  the right legs shifted half a stride; the retargeting/augmentation enforces this). So on the
  reference the metric is a sanity check; the discriminating use is on the **agent rollout** (does
  the learned policy preserve symmetry?) — `symmetry_table`/`fold_mean_cycle` are written to accept
  any (N,nq) qpos so an agent rollout can be passed later (use a single representative env / RSI off,
  to avoid the cross-env phase-averaging amplitude loss documented in (later 13)).

### 2026-06-20 (later 13) — joint_tracking_pct_gait regenerated with RSI OFF (amplitude fix)

- **Why:** the reference (and policy) curves in `joint_tracking_pct_gait.pdf` had ~3× too-small
  amplitude vs `joint_angles_trajectory_adapted.pdf` (fr_hip ref swing 6.8° vs the true 20.2°).
  Cause: `plot_joint_tracking` averages joint angles **across envs** (`_alive_mean`) *before*
  folding into a gait cycle; under random-start (RSI) every env is at a different gait phase, so
  averaging the periodic signal across phases cancels the oscillation (same RSI cross-env artifact
  as the root_tracking sawtooth, here as amplitude loss). Per-env the policy/ref amplitudes were
  fine (~20°) — only the figure understated them.
- **What:** regenerated this one figure with RSI disabled so all envs reset to the same trajectory
  phase (step 0), making the cross-env mean preserve full amplitude. Method (one-off, not wired
  into the pipeline): build env, `env.th.random_start = False`, deterministic rollout (8 envs ×
  400 steps), call `plot_joint_tracking` → Debug_data `joint_tracking_07-58-27_20260620_174236.pdf`
  (same filename), copied to `../thesis-doc/assets/joint_tracking_pct_gait.pdf`. Verified ref
  fr_hip swing now 20.2°, matching `joint_angles_trajectory_adapted.pdf`.
- **NB / scope:** RSI was turned off ONLY for this figure. The shared `debug_agent.py` `main()`
  pipeline still uses RSI — correct for the other 6 figures (survival/termination/root stats want
  the randomised-phase population). A more principled in-pipeline fix would be per-env phase-folding
  in `_gait_phase_average` (fold each env on its own troughs, then pool) — not done here per the
  user's choice to just disable RSI for this plot.

### 2026-06-20 (later 12) — qualitative gait visuals (filmstrip + footfall diagram)

- **Why:** the thesis "Qualitative Gait Assessment" had no *rendered* gait and no contact/duty-
  factor diagram (assets only had generic textbook gait graphics).
- **What:** new `simulation/analysis/gait_visuals.py` (offscreen EGL, Times New Roman) →
  `artifacts/figures/thesis_eval/`:
  - `gait_filmstrip.{pdf,png}` — 2×6 grid of MuJoCo-rendered poses across ONE gait cycle (FR-hip-
    trough boundaries), trained agent (top) vs. reference (bottom) at matching phases; camera
    tracks the base so each pose is centred.
  - `gait_footfall_diagram.{pdf,png}` — stance bars + duty factor D per leg (FR/FL/BR/BL),
    phase-averaged over all cycles. **Agent = true simulated ground contact** (foot geom z ≤
    radius+12 mm). **Reference = kinematic foot-height proxy** (lowest 30 % of each foot's own
    z-range): the retargeted reference is a *floating* kinematic target — its front feet hover
    ~6 cm and never physically contact, so an absolute floor threshold reads ~0 % stance. The two
    definitions are labelled distinctly in the legend.
  - Result reads sensibly: agent duty FR/FL/BR/BL ≈ 26/37/80/59 %, reference ≈ 28/28/39/48 %;
    diagonal pairs (FR↔BL, FL↔BR) align between agent and reference, but the agent walks with
    higher duty factors (more grounded) than the reference.
- Both PDFs copied to `../thesis-doc/assets/` (`gait_filmstrip.pdf`, `gait_footfall_diagram.pdf`).
- **NB:** the reference footfall is a *foot-height proxy*, not physical contact — state this in any
  caption; it doubles as evidence that the retargeted clip isn't contact-resolved.

### 2026-06-20 (later 11) — enlarged reward_breakdown panel titles (13→15)

- **What:** bumped the two panel titles in `plot_reward_breakdown` to 15 pt. Regenerated the
  headline agent's `reward_breakdown_07-58-27_20260620_174236.pdf` and copied over
  `../thesis-doc/assets/`.

### 2026-06-20 (later 10) — bigger fonts on reward_breakdown figure

- **What:** bumped type sizes in `plot_reward_breakdown` (panel titles→13, axis labels→12, tick
  labels→11, legend 7→9, per-bar value labels 8→9.5) for thesis legibility. Regenerated the
  headline agent's `reward_breakdown_07-58-27_20260620_174236.pdf` (same filename) and copied over
  `../thesis-doc/assets/`.

### 2026-06-20 (later 9) — bigger fonts on root_tracking figure

- **What:** bumped the type sizes in `plot_root_tracking` (suptitle 14→16, panel titles 9/def→12/13,
  tick labels→11, "time [s]" axis labels→12) for thesis legibility. Regenerated the headline
  agent's `root_tracking_07-58-27_20260620_174236.pdf` (same filename) and copied over
  `../thesis-doc/assets/`.

### 2026-06-20 (later 8) — fixed the base-x/y sawtooth artifact in root_tracking

- **Why:** the base-x panel showed a sawtooth in the reference and a spurious gap below the
  policy (ref ~2.8 m vs policy ~4.2 m at 3 s), making it look like the policy overshot forward
  distance. Root cause: the panel averaged **absolute** world-x across envs. Under random-start
  (RSI) envs begin anywhere in 2..85 m and the reference clip *loops* (world-x snaps ~85 m→0.65 m
  at the boundary); when a wrapped, high-offset env left the alive set the cross-env mean lurched
  ~1.3 m — the sawtooth. (An earlier attempt that only unwrapped the wrap on absolute positions
  didn't help, because the alive-masking of high-offset envs was the real culprit.)
- **What:** in `simulation/analysis/debug_agent.py` — added `_unwrap_clip_wrap()` and rewrote the
  x/y panels of `plot_root_tracking` to compute **per-env displacement from each env's own start**,
  unwrap the clip wrap, *then* average (`_mean_travel` helper). Now each env contributes only its
  few-metre travel, so deaths/wraps can't yank the mean. z (height) and orientation unchanged.
  Verified: ref forward travel 4.19 m vs policy 4.29 m at 3 s (speed ratio ~1.02), no negative
  jumps. Regenerated `…/5_best_try/07-58-27/Debug_data/root_tracking_07-58-27_20260620_174236.pdf`
  (same filename) and copied over `../thesis-doc/assets/` (same name).

### 2026-06-20 (later 7) — bigger titles/ticks on training-curve thesis figures

- **Why:** the wandb training-curve figures read too small in the thesis, and the policy-entropy
  panel had no title.
- **What:** in `final_document/scripts/plotters.py` — `plot_entropy_curve` now sets a title
  ("Policy entropy over training"); `plot_entropy_curve`, `plot_metric_for_sweep`, and
  `plot_wandb_metric_curve` (episode return/length) bump title→12.5 pt, axis labels→11 pt, tick
  labels→10 pt. Regenerated `training__policy_entropy__v1`, `…__metric_for_sweep__v1`,
  `…__episode_return__v1`, `…__episode_length__v1` into `final_document/images/` and copied the
  first three (the names the user named; episode_length is not in assets) over the same filenames
  in `../thesis-doc/assets/`.

### 2026-06-20 (later 6) — joint_angles plot now PDF + Times New Roman

- **Why:** match the rest of the thesis figures (vector + serif). `plot_joint_angles.py` wrote a
  raster PNG in the default sans font.
- **What:** added the same `_use_times_new_roman()` helper at module load and switched the output
  from `joint_angles_<stem>.png` to `.pdf` (dropped the now-irrelevant `dpi`). Regenerated
  `artifacts/figures/joint_angles_trajectory_adapted.pdf` (single gait cycle, embeds
  `TimesNewRomanPSMT`); old PNG removed.

### 2026-06-20 (later 5) — debug_agent figures now PDF + Times New Roman

- **Why:** thesis-quality figures want a vector format and a consistent serif face. The 7
  `debug_agent.py` plots were rasterised PNGs in matplotlib's default sans font.
- **What:** added `_use_times_new_roman()` at module load in `simulation/analysis/debug_agent.py`
  — explicitly registers the msttcorefonts `Times_New_Roman.ttf` (matplotlib's cache didn't index
  it) with metric-compatible fallbacks (Nimbus Roman / Liberation Serif), sets `font.family=serif`,
  `mathtext.fontset=stix`, `pdf.fonttype=42`. Switched all 7 output filenames from `.png` to
  `.pdf`. Regenerated the headline agent's set into
  `artifacts/trained_agents/curated/5_best_try/07-58-27/Debug_data/` (64 envs × 300 steps; old
  PNGs removed). Verified the PDFs embed `TimesNewRomanPSMT`.
- **NB:** `OUTPUT_DIR` defaults to the shared `paths.AGENT_DEBUG`; to write into an agent's own
  `Debug_data/` folder, override `debug_agent.OUTPUT_DIR` before calling `main()` (and add
  `simulation/analysis` to `sys.path` for the sibling `plot_joint_angles` import).

### 2026-06-20 (later 4) — standalone single-agent Cost-of-Transport figure

- **Why:** the existing `fig_cost_of_transport` draws a grouped *bar* chart, which is meaningless
  for the single headline agent (`5_best_try` / "trained agent").
- **What:** added `fig_cost_of_transport_single(records, label)` to
  `simulation/analysis/thesis_eval_figures.py` — plots the per-step mechanical-power trace
  `Σ_j|τ_j·q̇_j|` (the integrand of the CoT) over the deterministic rollout, with a mean-power
  dashed line and the resulting dimensionless `CoT = E/(m g d)` annotated. Wired into
  `plot_all`; output `artifacts/figures/thesis_eval/4_cost_of_transport_single.{pdf,png}`.
  For the headline agent: CoT ≈ 1.52, mean power ≈ 165 W, m = 7.83 kg.

### 2026-06-20 (later 3) — joint-angles limit bands from the canonical ROM spec table

- **Why:** `plot_joint_angles` drew its red limit bands from `senecabot_move.xml`, whose joint
  ranges differ from the actual robot spec (e.g. front hip [0,90]° in move vs the spec's
  [25,105]°), so the bands marked the wrong "actual" joint ranges.
- **What:** replaced the XML-read limits with a hardcoded `ROM_DEG` table quoted directly from the
  thesis design spec (front/back: hip 25..105 / −105..−40, knee 34..150 / −140..−40, ankle
  0..160 / −85..0). `model_joint_ranges()` now returns that table (radians); removed the
  `load_model`/`parameters`/`mujoco` XML dependency. Both callers (`plot_joint_angles` and
  `debug_agent`'s `ranges`) use it. Regenerated `artifacts/figures/joint_angles_trajectory_adapted.png`.
  (Files: `simulation/analysis/plot_joint_angles.py`.)

### 2026-06-20 (later 2) — joint_tracking debug plot: per-gait-cycle x-axis + tight y-axis

- **Why:** the `joint_tracking` debug figure plotted angle vs. *time* over the whole rollout with
  the y-axis stretched to the full joint-limit band, so the (small) policy-vs-reference tracking
  differences were illegible.
- **What:** `debug_agent.plot_joint_tracking` now folds the rollout into ONE representative gait
  cycle (x = % of gait cycle) via a new `_gait_phase_average` helper — cycles are segmented at the
  reference FR-hip troughs (same boundary as `augment.detect_cycles`; policy & reference share the
  env phase clock), each complete cycle resampled to 100 phase points and averaged across cycles,
  with a ±1σ policy band. Each panel's y-axis auto-scales to its own data range (the limit-band
  lines that forced the wide view are dropped). Falls back to the old time axis if <2 clean cycles
  are detected. Default `x_mode="gait"` (so normal `debug_agent.py` runs get the new view too).
- Regenerated for the trained agent to
  `artifacts/trained_agents/curated/5_best_try/07-58-27/Debug_data/joint_tracking_pct_gait.png`
  (new file; the original dated PNG was left untouched). (Files: `simulation/analysis/debug_agent.py`.)

### 2026-06-20 (later) — Thesis figures from the headline run's wandb export

- **Why:** the wandb history of the trained agent (`5_best_try` / `faithful-sunset-317`) was
  exported as per-metric CSVs into `final_document/data/Wandb_stats_5_best_try/` (15 validation
  distances + `entropy.csv`); the thesis needs vector figures from them in the house style.
- **What:** added two plotters to `final_document/scripts/plotters.py` —
  `plot_validation_distance_grid` (a 3×5 cluster: rows = Euclidean/DTW/Discrete-Fréchet, cols =
  Joint{Position,Velocity}/RelSite{Position,Orientation,Velocity}, each panel its own y-scale)
  and `plot_entropy_curve` — plus two registry entries
  (`error__validation_distances__grid`, `training__policy_entropy__v1`). Both read the wandb
  folder directly (`sources=()`) and key each series off the CSV's value-column header (canonical
  `…/<measure>/<quantity>`), so the few mislabelled filenames (`DTW_rrotvec`, `eucl_site_revl`)
  don't matter. Generated to `final_document/images/*.{pdf,png}` + manifest rows.
- **Recommendation captured:** the 15 distances are presented as ONE cluster (shared env-step
  x-axis, one "imitation improves over training" story); entropy is a standalone training-monitor
  figure. (Files: `final_document/scripts/plotters.py`, `final_document/scripts/registry.py`.)
- **Optuna figures:** `thesis_eval_figures.fig_optuna` now emits the slice plots
  (`3d_optuna_slice`) alongside history (`3b`) and fANOVA importance (`3c`) for study
  `ppo_phase2_rewards_v3` → `artifacts/figures/thesis_eval/`.
- **Follow-ups (same wandb folder):** added separate `training__episode_return__v1` and
  `training__episode_length__v1` curves (via a generic `plot_wandb_metric_curve`) and
  `plot_metric_for_sweep` (`training__metric_for_sweep__v1`, the validation Euclidean rel-site
  objective, sparse markers) from `MeanEpisode{Return,Length}.csv` + `Metric_for_sweep.csv`.
  The validation-distance grid also got 100 M-step x-ticks and per-quantity y-axis units
  (qpos/qvel flagged mixed: they include the free-root DoFs).

### 2026-06-20 — Thesis evaluation figures + single-cycle joint-angles plot

- **Why:** the thesis Agent-Evaluation section needs publication-quality (vector PDF) figures for
  the imitation-quality / locomotion-outcome / composite metrics, plus gait-quality plots, all
  measured from the curated agents.
- **New `simulation/analysis/thesis_eval_figures.py`** — computes, per curated agent, the 15
  framework validation distances (stochastic rollout through `MetricsHandler`, matching training
  validation), the `agent_diagnostics` scalars + composite, Cost of Transport, and a foot-contact
  gait-phase timeline (deterministic 64×300 rollout); then renders thesis-styled PDFs to
  `artifacts/figures/thesis_eval/` and pulls the headline run's training curves (entropy + the 15
  validation distances vs env-step) from the wandb API (run `faithful-sunset-317` = `5_best_try`).
  Records cached to `records.pkl` (`--plot-only` re-plots offline). **Only agents `4_best_try`
  (100M) and `5_best_try` (300M) are replayable** — `1/2/3_best_try` were trained against an older
  262-dim observation spec and the current fork builds 358-dim obs, so their normalization layer
  can't be reconstructed (skipped with a clear message). `5_best_try` is the headline agent
  (`BEST_LABEL`): speed_ratio 1.025, joint RMS 6.23°, composite 4.83, CoT 1.52 — beats 4_best_try
  on every metric.
- **`debug_agent.rollout` gained `collect_dynamics=False`** (default off → byte-identical for
  existing callers): when true it also records `qfrc_actuator` (for CoT) and per-foot `foot_z`
  (geometric stance detection for the gait diagram — MJX hides `data.contact` in this version, so
  contact is inferred from the foot-sphere height vs the floor).
- **`plot_joint_angles.py` now plots a single gait cycle by default** (trough-to-trough on the
  FR-hip angle `qpos[:,7]`, same detector as `augment.detect_cycles`; one cycle ≈ 127 frames ≈
  0.64 s) on a 0–100 % gait-cycle x-axis — far more legible than the full 60 s looped clip. Pass
  `--full` to restore the whole-clip view. (Files: `simulation/analysis/plot_joint_angles.py`,
  `simulation/analysis/debug_agent.py`, `simulation/analysis/thesis_eval_figures.py`.)

### 2026-06-18 — Added high-quality MuJoCo model renders (front/side/diagonal) to thesis figures

- **Why:** the thesis needs photoreal views of the training robot model. Added a standalone
  renderer `final_document/scripts/render_model.py` that loads
  `simulation/assets/xml/senecabot_loco.xml`, poses it in the project's **canonical standing
  stance** (front `[82,95,13]°`, rear `[-78,-120,-42]°`, base z=0.35 — taken verbatim from
  `notebooks/exploration/Body_display.ipynb`), drops the base so the lowest foot rests on z=0,
  hides all sites (mimic markers + foot sites) for a clean figure, and renders three free-camera
  views (front / side / diagonal) at 1920×1440.
- **Notes:** these are 3D renders, not CSV plots, so the script lives outside `generate_all.py`
  but reuses `io_utils` for the naming convention + manifest. Needs an on-screen GL backend —
  run with `MUJOCO_GL=glfw` (egl/osmesa are broken in this env). Renders go to
  `final_document/images/schematic__robot_model__{front,side,diagonal}.png` (category
  `schematic`) + manifest rows.
- **Files:** `final_document/scripts/render_model.py`; generated
  `final_document/images/schematic__robot_model__{front,side,diagonal}.png`.

### 2026-06-18 — Added project-overview architecture schematic to the thesis figure pipeline

- **Why:** the thesis needs one general diagram of the whole SenecaBot pipeline that also
  surfaces the author's local modifications to the `loco-mujoco-seneca` fork. Added plotter
  `plot_project_overview` (final_document/scripts/plotters.py, "schematic" category): a top-down
  block-flow — ovine C3D MOCAP → MOCAP→reference-trajectory pipeline (io/kinematics/build/cyclic/
  traj_gen, output `trajectory_adapted.npz` = root pose + 12 joint trajectories + `*_mimic` site
  targets) → robot model → imitation training (Hydra/PPO) → trained policy → evaluation. Fork-
  modified components (`MimicReward`, `PPOJax`) are starred ($\bigstar$, Wong orange) and a side
  panel lists the local changes (rootvel / track_root_xy / qvel_w_exp; live wandb logging +
  best-checkpoint; viewer `record_camera`), with a dashed connector into the training box.
- **Notes:** pure schematic, no CSV (sources=()). Stars use mathtext `$\bigstar$` (DejaVu Serif
  lacks U+2605). Registered as `schematic__project_overview__v1` in registry.py.
- **Files:** `final_document/scripts/plotters.py`, `final_document/scripts/registry.py`;
  generated `final_document/images/schematic__project_overview__v1.{pdf,png}` + manifest rows.

### 2026-06-17 — Documented `final_document/` and `hardware/` in this file (/init)

- **Why:** both directories exist and `final_document/` is an actively used subsystem (the
  thesis figure pipeline, referenced in several change-log entries), but neither appeared in the
  Architecture or Commands sections — so a fresh Claude instance wouldn't know how to build
  thesis figures or what `hardware/` is. Added a "Thesis figures" + "Hardware" subsection and
  the `generate_all.py` commands. Docs only; no code changed.
- **Files:** `CLAUDE.md`.

### 2026-06-15 — Added leg naming-convention schematic to the thesis figure pipeline

- **Why:** thesis needs a figure declaring the per-leg segment + joint-angle naming
  convention. Added plotter `plot_leg_convention` (final_document/scripts/plotters.py,
  "schematic" category) drawing one leg as a simple triple pendulum: a hatched base pivot,
  generic segment names (upper/lower/foot, with fore/hind anatomical equivalents), and large
  angle labels (θ_hip absolute; θ_knee, θ_ankle relative). Proportions use the real hindlimb
  lengths from senecabot_loco.xml. Registered as `schematic__leg_naming__v1` in registry.py.
- **Edit knobs:** geometry via registry kwargs (`seg_lengths`, `abs_angles_deg`, `figsize_in`)
  with no code change; labels/colors inside the plotter; global look in style.py.
- **Files:** `final_document/scripts/plotters.py`, `final_document/scripts/registry.py`;
  generated `final_document/images/schematic__leg_naming__v1.{pdf,png}` + manifest row.

### 2026-06-15 — Renamed leg-segment bodies in senecabot_loco.xml (generic, non-anatomical)

- **Why:** the old body names `*_thigh / *_shank / *_metatarsus` were hindlimb-specific and
  wrong on the front legs (a forelimb has a humerus/forearm/meta*carpus*, joints
  shoulder-elbow-carpus — not thigh/metatarsus). Since this is a simplified robot with four
  identical 3-DOF legs, no single anatomical scheme fits both ends; renamed to generic
  proximal→distal names: `*_upper / *_lower / *_foot` (12 bodies + their 12 `<contact><exclude>`
  refs). Added a header comment in the XML explaining the convention.
- **Left unchanged on purpose:** the joint names (`*_hip/knee/ankle_joint`) and the mimic SITE
  names (`*_thigh_mimic / *_shank_mimic / *_foot_mimic`) — both are referenced by name in
  `simulation/config/pipeline.py` (`SITE_NAMES`, `JOINT_NAMES_QPOS`) and the fork env
  `senecabot.py`, and are baked into the trained checkpoint's obs spec. So a body↔site word
  mismatch (body `fr_upper` holds site `fr_thigh_mimic`) is expected and documented in-file.
- **Scope:** training model only. The other XMLs (`senecabot_move.xml`, `senecabot.xml`,
  `pata_trasera_bonilla*.xml`) still use the old body names; they are independent, non-training
  models and were left as-is.
- **Files:** `simulation/assets/xml/senecabot_loco.xml`. No Python touched (body names are not
  referenced in code). Verified: model recompiles (14 bodies / 13 joints) and all
  `SITE_NAMES` + `JOINT_NAMES_QPOS` still resolve.

### 2026-06-12 — CLAUDE.md finalized

- Project complete; rewrote this file as a final-state reference: removed resolved/retracted
  Known Issues, the diagnostics-in-progress narratives, and the full running change log
  (condensed into "Project history" above; full text in git history). No code changed.

<!-- New entries go ABOVE this line, newest first. -->
