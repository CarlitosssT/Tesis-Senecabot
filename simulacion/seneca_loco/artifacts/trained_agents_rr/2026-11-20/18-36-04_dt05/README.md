Not a training run: the policy of 2026-11-20/18-36-04 (twilight-butterfly-42, rigid loops, X4-36-L limits) saved
with `start_policy.py` on a 0.5 ms simulation step (`timestep 0.0005`, `n_substeps 20`; control still 100 Hz, same
weights). With the 1 ms step the explicit PD derivative of TFPDControl (kd 25, armature 0.01) was numerically unstable
(kd dt / I = 2.5) and vibrated the crank rotors (crank torque RMS 22 N.m); with 0.5 ms (kd dt / I = 1.25) the crank
torque RMS is 4.7 N.m (0.4 % at 30 N.m) and the gait is unchanged. eval_rr: 0 falls, 0.663 m/s, RMS 8.2 deg.
See seneca_loco/CLAUDE.md, change log 2026-11-20.
