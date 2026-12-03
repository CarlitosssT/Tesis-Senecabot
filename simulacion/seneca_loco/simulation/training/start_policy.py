"""
start_policy.py — save the START policy of a fine-tune (what train.py would begin PPO from) as an agent .pkl,
without training, so it can be evaluated like any agent (eval_rr.py):

    python simulation/training/start_policy.py --config-name conf_rr_apar_tf_1p40 [--init-std 0.05] --out <pkl> [overrides]

(overrides: Hydra overrides, e.g. ~finetune.experiment.env_params.control_params.cmd_max_speed_dps)

Used 2026-11-20 to check whether the actor head fitted by finetune.actor_head_from_init (ik_linkage) walks forward
on the new linkage before PPO changes it.
"""
import argparse
import pickle
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJax
from loco_mujoco.task_factories.dataset_confs import CustomDatasetConf
from loco_mujoco.trajectory.dataclasses import Trajectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simulation.training import finetune  # noqa: E402

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-name", required=True)
    ap.add_argument("--init-std", type=float, default=None, help="override finetune.init_std")
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*", help="Hydra overrides")
    a = ap.parse_args(argv)
    with initialize_config_dir(config_dir=str(HERE), version_base=None):
        config = compose(config_name=a.config_name, overrides=a.overrides)
    if a.init_std is not None:
        with open_dict(config):
            config.finetune.init_std = a.init_std
    config = finetune.resolve_config(config)
    env = TaskFactory.get_factory_cls(config.experiment.task_factory.name).make(
        **config.experiment.env_params,
        custom_dataset_conf=CustomDatasetConf(traj=Trajectory.load(finetune.reference_path(config))))
    agent_conf = PPOJax.init_agent_conf(env, config)
    state = finetune.init_agent_state(config, env, agent_conf)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(PPOJax.serialize(agent_conf, state), f)
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
