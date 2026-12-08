# Adapted for CRL exploration experiments by Sumin Kim and Seungwoon Nam.
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import json
import math
from functools import partial
import jax
from experiments.compat import install as install_compat
install_compat()
import flax
import tyro
import time
import optax
import wandb
import pickle
import random
import wandb_osh
import numpy as np
import flax.linen as nn
import jax.numpy as jnp

from brax import envs
from etils import epath
from dataclasses import dataclass
from typing import NamedTuple, Any
from wandb_osh.hooks import TriggerWandbSyncHook
from flax.training.train_state import TrainState
from flax.linen.initializers import variance_scaling
from brax.io import html

from evaluator import CrlEvaluator
from buffer import TrajectoryUniformSamplingQueue
from experiments.video import video_due, save_episode_video
from experiments.training_logs import SUCCESS_METRIC, training_log_payload
from experiments.runtime import (
    export_replay, load_replay, select_behavior_goals, write_json, json_default,
    write_provenance,
    episode_behavior_goals,
)

@dataclass
class Args:
    exp_name: str = "train"
    seed: int = 0
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "crl-exploration-scaling"
    wandb_run_id: str = ""
    wandb_entity: str = ""
    wandb_mode: str = 'online'
    wandb_dir: str = '.'
    wandb_group: str = '.'
    capture_vis: bool = True
    video_every: int = 0
    video_width: int = 480
    video_height: int = 320
    vis_length: int = 1000
    checkpoint: bool = True
    resume: bool = False
    resume_checkpoint_every: int = 10

    #environment specific arguments
    env_id: str = "humanoid" # "ant_big_maze" "humanoid_u_maze" "arm_binpick_hard"
    episode_length: int = 1000
    # to be filled in runtime
    obs_dim: int = 0
    goal_start_idx: int = 0
    goal_end_idx: int = 0

    # Algorithm specific arguments
    total_env_steps: int = 100000000 # 50000000
    num_epochs: int = 100 # 50
    num_envs: int = 256
    eval_env_id: str = ""
    num_eval_envs: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    batch_size: int = 256
    gamma: float = 0.99
    logsumexp_penalty_coeff: float = 0.1

    max_replay_size: int = 10000
    min_replay_size: int = 1000

    unroll_length: int  = 62

    critic_network_width: int = 256
    actor_network_width: int = 256
    actor_depth: int = 4
    critic_depth: int = 4
    actor_skip_connections: int = 0 # 0 for no skip connections, >= 0 means the frequency of skip connections (every N layers)
    critic_skip_connections: int = 0 # 0 for no skip connections, >= 0 means the frequency of skip connections (every N layers)

    num_episodes_per_env: int = 1 #recommended to keep at 1
    training_steps_multiplier: int = 1 #recommended to keep at 1
    use_all_batches: int = 0 # recommended to keep at 0
    num_sgd_batches_per_training_step: int = 400

    eval_actor: int = 0 # recommended to keep at 0
    # if 0, use deterministic actor for evaluation
    # if 1, use stochastic actor for evaluation
    # if 2, sample two actions and take the one with the higher Q value
    # if K >= 2, sample K actions and take the one with the highest Q value
    expl_actor: int = 1 # recommended to keep at 1
    # if 0, use deterministic actor for exploration/collecting data
    # if 1, use stochastic actor for exploration/collecting data
    # if 2, sample two actions and take the one with the higher Q value
    # if K >= 2, sample K actions and take the one with the highest Q value

    entropy_param: float = 0.5
    disable_entropy: int = 0
    use_relu: int = 0
    num_render: int = 10
    save_buffer: int = 0

    # Research loop: defaults preserve the online objective and collector.
    output_dir: str = ""
    training_mode: str = "online"
    offline_buffer_path: str = ""
    offline_discover_revision: str = ""
    offline_updates: int = 100000
    offline_bc_coeff: float = 0.1
    offline_actor_objective: str = "crl_bc"
    goal_sampler: str = "none"  # none, uniform, novelty (MEGA-inspired)
    exploration_goal_fraction: float = 0.5
    goal_candidates: int = 64
    goal_reference_size: int = 512
    goal_knn_k: int = 5
    goal_temperature: float = 1.0
    goal_horizon: int = 200
    goal_neighbors: int = 8
    discover_ensemble_size: int = 6
    discover_width: int = 256
    discover_lr: float = 3e-4
    discover_tau: float = 0.005
    discover_update_every: int = 4
    discover_lookback: int = 128
    discover_adaptation_warmup: int = 16
    discover_adaptation_rate: float = 25.0
    discover_revision: str = "v1"
    discover_warmup_steps: int = 20000000
    discover_ramp_steps: int = 40000000
    discover_candidates_per_env: int = 32
    discover_min_goal_distance: float = 1.0
    discover_score_batch: int = 1024
    discover_grad_clip: float = 1.0
    fast_goal_sampling: bool = False  # equivalent geometric law; opt-in for online stable_v2
    evaluation_protocol: str = "fixed64"
    dataset_retention: str = "final_fifo"
    dataset_export_envs: int = 0
    donate_replay: bool = False
    dataset_export_path: str = ""
    balance_epoch_steps: bool = False
    capacity_probe: bool = False
    benchmark_gate_dir: str = ""
    benchmark_eval_interval_updates: int = 0
    async_eval: bool = False
    eval_bank_path: str = ""
    eval_bank_sha256: str = ""
    eval_service_dir: str = ""

    # to be filled in runtime
    env_steps_per_actor_step : int = 0
    """number of env steps per actor step (computed in runtime)"""
    num_prefill_env_steps : int = 0
    """number of env steps to fill the buffer before starting training (computed in runtime)"""
    num_prefill_actor_steps : int = 0
    """number of actor steps to fill the buffer before starting training (computed in runtime)"""
    num_training_steps_per_epoch : int = 0
    """the number of training steps per epoch(computed in runtime)"""

lecun_unfirom = variance_scaling(1/3, "fan_in", "uniform")
bias_init = nn.initializers.zeros
def residual_block(x, width, normalize, activation):
    identity = x
    x = nn.Dense(width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
    x = normalize(x)
    x = activation(x)
    x = nn.Dense(width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
    x = normalize(x)
    x = activation(x)
    x = nn.Dense(width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
    x = normalize(x)
    x = activation(x)
    x = nn.Dense(width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
    x = normalize(x)
    x = activation(x)
    x = x + identity
    return x

class SA_encoder(nn.Module):
    norm_type = "layer_norm"
    network_width: int = 1024
    network_depth: int = 4
    skip_connections: int = 0
    use_relu: int = 0
    @nn.compact
    def __call__(self, s: jnp.ndarray, a: jnp.ndarray):

        lecun_unfirom = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros

        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)
        else:
            normalize = lambda x: x

        if self.use_relu:
            activation = nn.relu
        else:
            activation = nn.swish

        x = jnp.concatenate([s, a], axis=-1)
        #Initial layer
        x = nn.Dense(self.network_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        x = normalize(x)
        x = activation(x)
        #Residual blocks
        for i in range(self.network_depth // 4):
            x = residual_block(x, self.network_width, normalize, activation)
        #Final layer
        x = nn.Dense(64, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        return x

class G_encoder(nn.Module):
    norm_type = "layer_norm"
    network_width: int = 1024
    network_depth: int = 4
    skip_connections: int = 0
    use_relu: int = 0
    @nn.compact
    def __call__(self, g: jnp.ndarray):

        lecun_unfirom = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros

        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)
        else:
            normalize = lambda x: x

        if self.use_relu:
            activation = nn.relu
        else:
            activation = nn.swish

        x = g
        #Initial layer
        x = nn.Dense(self.network_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        x = normalize(x)
        x = activation(x)
        #Residual blocks
        for i in range(self.network_depth // 4):
            x = residual_block(x, self.network_width, normalize, activation)
        #Final layer
        x = nn.Dense(64, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        return x

class Actor(nn.Module):
    action_size: int
    norm_type = "layer_norm"
    network_width: int = 1024
    network_depth: int = 4
    skip_connections: int = 0
    use_relu: int = 0
    LOG_STD_MAX = 2
    LOG_STD_MIN = -5

    @nn.compact
    def __call__(self, x):
        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)
        else:
            normalize = lambda x: x

        if self.use_relu:
            activation = nn.relu
        else:
            activation = nn.swish

        lecun_unfirom = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros

        #Initial layer
        x = nn.Dense(self.network_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        x = normalize(x)
        x = activation(x)
        #Residual blocks
        for i in range(self.network_depth // 4):
            x = residual_block(x, self.network_width, normalize, activation)
        #Final layer
        mean = nn.Dense(self.action_size, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        log_std = nn.Dense(self.action_size, kernel_init=lecun_unfirom, bias_init=bias_init)(x)

        log_std = nn.tanh(log_std)
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (log_std + 1)  # From SpinUp / Denis Yarats

        return mean, log_std


@flax.struct.dataclass
class TrainingState:
    """Contains training state for the learner"""
    env_steps: jnp.ndarray
    gradient_steps: jnp.ndarray
    actor_state: TrainState
    critic_state: TrainState
    alpha_state: TrainState
    discover_state: object = None

class Transition(NamedTuple):
    """Container for a transition"""
    observation: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    discount: jnp.ndarray
    extras: jnp.ndarray = ()

def load_params(path: str):
    with epath.Path(path).open('rb') as fin:
        buf = fin.read()
    return pickle.loads(buf)

def save_params(path: str, params: Any):
    """Saves parameters in flax format."""
    with epath.Path(path).open('wb') as fout:
        fout.write(pickle.dumps(params))

if __name__ == "__main__":

    args = tyro.cli(Args)
    if args.resume_checkpoint_every < 0:
        raise ValueError('resume_checkpoint_every must be nonnegative')
    if args.resume and not args.output_dir:
        raise ValueError('Resume requires the original output_dir')
    if args.benchmark_gate_dir and (not args.capacity_probe or args.track or args.checkpoint or args.dataset_export_path):
        raise ValueError("Timed benchmarks require capacity_probe, no tracking/checkpoints/dataset export")
    if args.async_eval and (args.num_eval_envs != (128 if args.evaluation_protocol == "upstream128" else 64) or args.eval_actor != 0):
        raise ValueError("Resident evaluation requires 64 fixed cases and deterministic evaluation")
    if args.evaluation_protocol not in ("fixed64", "upstream128") or args.dataset_retention not in ("final_fifo", "time_stratified"):
        raise ValueError("Unknown evaluation or dataset retention protocol")
    if args.video_every < 0:
        raise ValueError("video_every must be nonnegative")
    if args.training_mode not in ("online", "offline"):
        raise ValueError("training_mode must be online or offline")
    if args.goal_sampler not in ("none", "uniform", "novelty", "trajectory_novelty", "discover"):
        raise ValueError("Unknown goal sampler")
    if args.goal_horizon < 1 or args.goal_neighbors < 1:
        raise ValueError("Goal horizon and neighbor count must be positive")
    if (args.discover_ensemble_size < 2 or args.discover_width < 1 or args.discover_update_every < 1
            or not 0 < args.discover_tau <= 1 or args.discover_lr <= 0
            or not 1 <= args.discover_adaptation_warmup <= args.discover_lookback
            or args.discover_adaptation_rate <= 0):
        raise ValueError("Invalid DISCOVER auxiliary ensemble or adaptation settings")
    if (args.discover_revision not in ("v1", "stable_v2", "lbs_discover_v3") or args.discover_warmup_steps < 0
            or args.discover_ramp_steps < 1 or args.discover_candidates_per_env < 1
            or args.discover_min_goal_distance <= .5 or args.discover_score_batch < 1
            or args.discover_grad_clip <= 0):
        raise ValueError("Invalid DISCOVER stable revision settings")
    if args.training_mode == "offline" and (not args.offline_buffer_path or args.goal_sampler != "none"):
        raise ValueError("Offline learning requires a fixed dataset and goal_sampler=none")
    if args.fast_goal_sampling and (args.training_mode != "online" or args.goal_sampler != "discover"
            or args.discover_revision != "stable_v2" or not 0 < args.gamma <= 1):
        raise ValueError("Fast goal sampling requires online DISCOVER stable_v2 and 0 < gamma <= 1")
    if args.offline_actor_objective not in ("crl_bc", "gcbc", "normalized_crl_bc"):
        raise ValueError("Unknown offline actor objective")
    if args.offline_bc_coeff < 0 or not 0 <= args.exploration_goal_fraction <= 1:
        raise ValueError("Invalid BC coefficient or exploration mixture")
    if args.num_epochs < 1 or args.num_envs < 1 or args.batch_size < 1:
        raise ValueError("Epoch, environment, and batch counts must be positive")
    if not 0 <= args.dataset_export_envs <= args.num_envs:
        raise ValueError("Export environment count must fit the training collector")
    if args.goal_candidates < 1 or args.goal_temperature <= 0 or not 1 <= args.goal_knn_k <= args.goal_reference_size:
        raise ValueError("Invalid novelty temperature or kNN reference size")
    if args.actor_depth < 4 or args.critic_depth < 4 or args.actor_depth % 4 or args.critic_depth % 4:
        raise ValueError("Depth must be a multiple of the four-layer residual block")
    dataset_metadata = None
    if args.training_mode == "offline":
        from pathlib import Path
        dataset_metadata = json.loads((Path(args.offline_buffer_path) / "metadata.json").read_text())
        args.max_replay_size = dataset_metadata["shape"][0]
        if args.offline_updates < args.num_epochs or args.offline_updates % args.num_epochs:
            raise ValueError("offline_updates must be divisible by num_epochs")

    # Print every arg
    print("Arguments:", flush=True)
    for arg, value in vars(args).items():
        print(f"{arg}: {value}", flush=True)
    print("\n", flush=True)

    args.env_steps_per_actor_step = args.num_envs * args.unroll_length
    print(f"env_steps_per_actor_step: {args.env_steps_per_actor_step}", flush=True)

    args.num_prefill_actor_steps = int(np.ceil(args.min_replay_size / args.unroll_length))
    args.num_prefill_env_steps = args.num_prefill_actor_steps * args.env_steps_per_actor_step
    if args.max_replay_size <= args.episode_length:
        raise ValueError("Replay rows must exceed episode_length")
    if args.training_mode == "online" and args.num_prefill_actor_steps * args.unroll_length <= args.episode_length:
        raise ValueError("Prefill rows must exceed episode_length before trajectory sampling")
    print(f"num_prefill_env_steps: {args.num_prefill_env_steps}", flush=True)

    print(f"num_prefill_actor_steps: {args.num_prefill_actor_steps}", flush=True)

    args.num_training_steps_per_epoch = (args.total_env_steps - args.num_prefill_env_steps) // (args.num_epochs * args.env_steps_per_actor_step)
    if args.training_mode == "online" and args.num_training_steps_per_epoch < 1:
        raise ValueError("total_env_steps too small for prefill plus one training step per epoch")
    available_batches = args.num_envs * (args.episode_length - 1) * args.num_episodes_per_env // args.batch_size
    if not args.use_all_batches and available_batches < args.num_sgd_batches_per_training_step:
        raise ValueError(f"Only {available_batches} SGD batches available; requested {args.num_sgd_batches_per_training_step}")
    print(f"num_training_steps_per_epoch: {args.num_training_steps_per_epoch}", flush=True)

    run_name = f"{args.env_id}{'_' + args.eval_env_id if args.eval_env_id else ''}_{args.batch_size}_{args.total_env_steps}_nenvs:{args.num_envs}_criticwidth:{args.critic_network_width}_actorwidth:{args.actor_network_width}_criticdepth:{args.critic_depth}_actordepth:{args.actor_depth}_actorskip:{args.actor_skip_connections}_criticskip:{args.critic_skip_connections}_{args.seed}"
    print(f"run_name: {run_name}", flush=True)

    resume_plan = None
    if args.resume:
        from experiments.recovery import plan
        resume_plan = plan(args)
        print(f"RECOVERY {resume_plan['kind']}: epoch {resume_plan['epoch']}; preserved history through epoch {resume_plan['logged_through_epoch']}", flush=True)

    if args.track:

        if args.wandb_group ==  '.':
            args.wandb_group = None

        wandb_run = wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity or None,
            mode=args.wandb_mode,
            group=args.wandb_group,
            dir=args.wandb_dir,
            config=None if args.resume else vars(args),
            id=args.wandb_run_id or None,
            resume="must" if args.resume else "never",
            name=f"{args.exp_name}/{args.env_id}/d{args.critic_depth}/s{args.seed}",
            job_type=args.training_mode,
            tags=[args.env_id, args.exp_name, f"depth-{args.critic_depth}", f"seed-{args.seed}"],
            monitor_gym=False,
            save_code=False,
            settings=wandb.Settings(x_disable_stats=True, console="off", disable_job_creation=True),
        )
        wandb.define_metric("training/envsteps")
        wandb.define_metric("training/gradient_steps")
        axis = "training/envsteps" if args.training_mode == "online" else "training/gradient_steps"
        wandb.define_metric("training/*", step_metric=axis)
        wandb.define_metric(SUCCESS_METRIC, step_metric=axis)

        if args.wandb_mode == 'offline':
            wandb_osh.set_log_level("ERROR")
            trigger_sync = TriggerWandbSyncHook()

    from pathlib import Path
    from datetime import datetime
    short_run_name = f"runs/{args.env_id}_{args.seed}_{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    save_path = Path(args.output_dir) if args.output_dir else Path(args.wandb_dir) / short_run_name
    save_path.mkdir(parents=True, exist_ok=args.resume)
    if args.track and not args.resume:
        write_json(save_path / "wandb.json", {
            "id": wandb_run.id, "url": wandb_run.url,
            "entity": wandb_run.entity, "project": wandb_run.project,
        })
    if dataset_metadata:
        write_json(save_path / "dataset.json", dataset_metadata)

    random.seed(args.seed)
    np.random.seed(args.seed)
    key = jax.random.PRNGKey(args.seed)
    key, buffer_key, env_key, eval_env_key, actor_key, sa_key, g_key = jax.random.split(key, 7)

    def make_env(env_id=args.env_id):
        print(f"making env with env_id: {env_id}", flush=True)
        if env_id == "reacher":
            from envs.reacher import Reacher
            env = Reacher(
                backend="spring",
            )
            args.obs_dim = 10
            args.goal_start_idx = 4
            args.goal_end_idx = 7
        elif env_id == "pusher":
            from envs.pusher import Pusher
            env = Pusher(
                backend="spring",
            )
            args.obs_dim = 20
            args.goal_start_idx = 10
            args.goal_end_idx = 13
        elif env_id == "ant":
            from envs.ant import Ant
            env = Ant(
                backend="spring",
                exclude_current_positions_from_observation=False,
                terminate_when_unhealthy=True,
            )

            args.obs_dim = 29
            args.goal_start_idx = 0
            args.goal_end_idx = 2

        elif "ant" in env_id and "maze" in env_id: #needed the add the ant check to differentiate with humanoid maze
            if "gen" not in env_id:
                from envs.ant_maze import AntMaze
                env = AntMaze(
                    backend="spring",
                    exclude_current_positions_from_observation=False,
                    terminate_when_unhealthy=True,
                    maze_layout_name=env_id[4:]
                )

                args.obs_dim = 29
                args.goal_start_idx = 0
                args.goal_end_idx = 2
            else:
                from envs.ant_maze_generalization import AntMazeGeneralization
                gen_idx = env_id.find("gen")
                maze_layout_name = env_id[4:gen_idx-1]
                generalization_config = env_id[gen_idx+4:]
                print(f"maze_layout_name: {maze_layout_name}, generalization_config: {generalization_config}", flush=True)
                env = AntMazeGeneralization(
                    backend="spring",
                    exclude_current_positions_from_observation=False,
                    terminate_when_unhealthy=True,
                    maze_layout_name=maze_layout_name,
                    generalization_config=generalization_config
                )

                args.obs_dim = 29
                args.goal_start_idx = 0
                args.goal_end_idx = 2

        elif env_id == "ant_ball":
            from envs.ant_ball import AntBall
            env = AntBall(
                backend="spring",
                exclude_current_positions_from_observation=False,
                terminate_when_unhealthy=True,
            )

            args.obs_dim = 31
            args.goal_start_idx = 28
            args.goal_end_idx = 30

        elif env_id == "ant_push":
            from envs.ant_push import AntPush
            env = AntPush(
                backend="mjx",
            )

            args.obs_dim = 31
            args.goal_start_idx = 0
            args.goal_end_idx = 2

        elif env_id == "humanoid":
            from envs.humanoid import Humanoid
            env = Humanoid(
                backend="spring",
                exclude_current_positions_from_observation=False,
                terminate_when_unhealthy=True,
            )

            args.obs_dim = 268
            args.goal_start_idx = 0
            args.goal_end_idx = 3

        elif "humanoid" in env_id and "maze" in env_id:
            from envs.humanoid_maze import HumanoidMaze
            env = HumanoidMaze(
                backend="spring",
                maze_layout_name=env_id[9:]
            )

            args.obs_dim = 268
            args.goal_start_idx = 0
            args.goal_end_idx = 3


        elif env_id == "arm_reach":
            from envs.manipulation.arm_reach import ArmReach
            env = ArmReach(
                backend="mjx",
            )

            args.obs_dim = 13
            args.goal_start_idx = 7
            args.goal_end_idx = 10

        elif env_id == "arm_binpick_easy":
            from envs.manipulation.arm_binpick_easy import ArmBinpickEasy
            env = ArmBinpickEasy(
                backend="mjx",
            )

            args.obs_dim = 17
            args.goal_start_idx = 0
            args.goal_end_idx = 3

        elif env_id == "arm_binpick_hard":
            from envs.manipulation.arm_binpick_hard import ArmBinpickHard
            env = ArmBinpickHard(
                backend="mjx",
            )

            args.obs_dim = 17
            args.goal_start_idx = 0
            args.goal_end_idx = 3

        elif env_id == "arm_binpick_easy_EEF":
            from envs.manipulation.arm_binpick_easy_EEF import ArmBinpickEasyEEF
            env = ArmBinpickEasyEEF(
                backend="mjx",
            )

            args.obs_dim = 11
            args.goal_start_idx = 0
            args.goal_end_idx = 3

        elif "arm_grasp" in env_id: # either arm_grasp or arm_grasp_0.5, etc
            from envs.manipulation.arm_grasp import ArmGrasp
            cube_noise_scale = float(env_id[10:]) if len(env_id) > 9 else 0.3
            env = ArmGrasp(
                cube_noise_scale=cube_noise_scale,
                backend="mjx",
            )

            args.obs_dim = 23
            args.goal_start_idx = 16
            args.goal_end_idx = 23

        elif env_id == "arm_push_easy":
            from envs.manipulation.arm_push_easy import ArmPushEasy
            env = ArmPushEasy(
                backend="mjx",
            )

            args.obs_dim = 17
            args.goal_start_idx = 0
            args.goal_end_idx = 3

        elif env_id == "arm_push_hard":
            from envs.manipulation.arm_push_hard import ArmPushHard
            env = ArmPushHard(
                backend="mjx",
            )

            args.obs_dim = 17
            args.goal_start_idx = 0
            args.goal_end_idx = 3

        else:
            raise NotImplementedError

        return env

    env = make_env()
    env = envs.training.wrap(
        env,
        episode_length=args.episode_length,
    )

    obs_size = env.observation_size
    action_size = env.action_size
    env_keys = jax.random.split(env_key, args.num_envs)
    env_state = jax.jit(env.reset)(env_keys) if args.training_mode == "online" else None
    if env_state is not None and args.goal_sampler != "none":
        env_state.info["behavior_goal"] = env_state.obs[:, args.obs_dim:]
        env_state.info["behavior_goal_changes"] = jnp.zeros((args.num_envs,), jnp.int32)
        if args.goal_sampler == "discover":
            env_state.info["discover_reached"] = jnp.zeros((args.num_envs,), bool)
            env_state.info["discover_commanded"] = jnp.zeros((args.num_envs,), bool)
            if args.discover_revision == "lbs_discover_v3":
                env_state.info["lbs_episode"] = jnp.zeros((args.num_envs,), bool)
    env.step = jax.jit(env.step)

    print(f"obs_size: {obs_size}, action_size: {action_size}", flush=True)


    if not args.eval_env_id:
        args.eval_env_id = args.env_id

    # make eval env
    eval_env = None
    if not args.async_eval:
        eval_env = make_env(args.eval_env_id)
        eval_env = envs.training.wrap(eval_env, episode_length=args.episode_length)
        eval_env.step = jax.jit(eval_env.step)


    # Network setup
    # Actor
    actor = Actor(action_size=action_size, network_width=args.actor_network_width, network_depth=args.actor_depth, skip_connections=args.actor_skip_connections, use_relu=args.use_relu)
    actor_state = TrainState.create(
        apply_fn=actor.apply,
        params=actor.init(actor_key, np.ones([1, obs_size])),
        tx=optax.adam(learning_rate=args.actor_lr)
    )

    # Critic
    sa_encoder = SA_encoder(network_width=args.critic_network_width, network_depth=args.critic_depth, skip_connections=args.critic_skip_connections, use_relu=args.use_relu)
    sa_encoder_params = sa_encoder.init(sa_key, np.ones([1, args.obs_dim]), np.ones([1, action_size]))
    g_encoder = G_encoder(network_width=args.critic_network_width, network_depth=args.critic_depth, skip_connections=args.critic_skip_connections, use_relu=args.use_relu)
    g_encoder_params = g_encoder.init(g_key, np.ones([1, args.goal_end_idx - args.goal_start_idx]))

    critic_state = TrainState.create(
        apply_fn=None,
        params={
            "sa_encoder": sa_encoder_params,
            "g_encoder": g_encoder_params
            },
        tx=optax.adam(learning_rate=args.critic_lr),
    )

    # Entropy coefficient
    target_entropy = -args.entropy_param * action_size # action_size = 8 for ant, 17 for humanoid, etc
    log_alpha = jnp.asarray(0.0, dtype=jnp.float32)
    alpha_state = TrainState.create(
        apply_fn=None,
        params={"log_alpha": log_alpha},
        tx=optax.adam(learning_rate=args.alpha_lr),
    )

    # Trainstate
    training_state = TrainingState(
        env_steps=jnp.zeros(()),
        gradient_steps=jnp.zeros(()),
        actor_state=actor_state,
        critic_state=critic_state,
        alpha_state=alpha_state,
    )
    if args.goal_sampler == "discover":
        if args.discover_revision == "lbs_discover_v3":
            from experiments import hybrid as discover
        elif args.discover_revision == "stable_v2":
            from experiments import discover_stable as discover
        else:
            from experiments import discover
        training_state = training_state.replace(discover_state=discover.initialize(
            jax.random.fold_in(actor_key, 20261113), args.obs_dim, action_size,
            args.goal_end_idx - args.goal_start_idx, args))

    #Replay Buffer
    dummy_obs = jnp.zeros((obs_size,))
    dummy_action = jnp.zeros((action_size,))

    dummy_transition = Transition(
        observation=dummy_obs,
        action=dummy_action,
        reward=0.0,
        discount=0.0,
        extras={
            "state_extras": {
                "truncation": 0.0,
                "seed": 0.0,
            }
        },
    )

    def jit_wrap(buffer):
        buffer.insert_internal = jax.jit(buffer.insert_internal)
        buffer.sample_internal = jax.jit(buffer.sample_internal)
        return buffer

    replay_buffer = jit_wrap(
            TrajectoryUniformSamplingQueue(
                max_replay_size=args.max_replay_size,
                dummy_data_sample=dummy_transition,
                sample_batch_size=args.batch_size,
                num_envs=args.num_envs,
                episode_length=args.episode_length,
            )
        )
    if args.training_mode == "offline":
        buffer_state, dataset_metadata = load_replay(args.offline_buffer_path, replay_buffer, buffer_key, args)
    else:
        buffer_state = jax.jit(replay_buffer.init)(buffer_key)
    if not args.resume:
        write_json(save_path / "config.json", vars(args))
    if args.track and not args.resume:
        wandb_run.config.update(vars(args), allow_val_change=True)
    write_provenance((Path(resume_plan['session_directory']) if args.resume else save_path) / "provenance.json")

    start_epoch = 0
    restored_walltime = 0.
    refill_debt = 0
    logged_through_epoch = 0
    if resume_plan is not None:
        from experiments.recovery import restore_full, restore_legacy, history, remote_next_step
        start_epoch = resume_plan['epoch']
        logged_through_epoch = resume_plan['logged_through_epoch']
        if resume_plan['kind'] == 'full_state':
            training_state, env_state, buffer_state, key, restored_walltime, refill_debt = restore_full(
                resume_plan, training_state, env_state, buffer_state)
        else:
            training_state = restore_legacy(training_state, resume_plan)
            restored_walltime = resume_plan['training_metrics']['training/walltime']
            # Restore the epoch-key stream. Simulator state/FIFO and primary Adam
            # moments were not in the historical checkpoints; this is a warm start.
            key = jax.random.split(key)[0]
            key = jax.jit(lambda k: jax.lax.fori_loop(0, start_epoch, lambda _, x: jax.random.split(x)[0], k))(key)
        if args.track:
            remote_epoch = remote_next_step(wandb_run, wandb.Api(timeout=30))
            if remote_epoch > logged_through_epoch:
                raise RuntimeError('W&B history is ahead of the local journal; refusing to skip missing local evaluations')
            for old_row in history(save_path):
                if int(old_row['epoch']) > remote_epoch:
                    wandb.log(training_log_payload(old_row), step=int(old_row['epoch'])-1)
            logged_through_epoch = max(logged_through_epoch, remote_epoch)
            wandb_run.summary.update({'recovery/kind': resume_plan['kind'], 'recovery/checkpoint_epoch': start_epoch,
                                      'recovery/preserved_history_through_epoch': logged_through_epoch,
                                      'recovery/primary_optimizer_reset': resume_plan['kind'] == 'legacy_warm_start'})

    def deterministic_actor_step(training_state, env, env_state, extra_fields):
        means, _ = actor.apply(training_state.actor_state.params, env_state.obs)
        actions = nn.tanh( means )

        nstate = env.step(env_state, actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}

        return nstate, Transition(
            observation=env_state.obs,
            action=actions,
            reward=nstate.reward,
            discount=1-nstate.done,
            extras={"state_extras": state_extras},
        )

    def actor_step(training_state, env, env_state, key, extra_fields, behavior_goal=None, random_mask=None):
        policy_obs = env_state.obs
        if behavior_goal is not None:
            policy_obs = policy_obs.at[:, args.obs_dim:].set(behavior_goal)
        means, log_stds = actor.apply(training_state.actor_state.params, policy_obs)
        stds = jnp.exp(log_stds)
        actions = nn.tanh( means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype) )
        if random_mask is not None:
            random_actions = jax.random.uniform(jax.random.fold_in(key, 817), actions.shape, minval=-1., maxval=1.)
            actions = jnp.where(random_mask[:, None], random_actions, actions)
        if args.goal_sampler == "discover" and args.discover_revision == "lbs_discover_v3":
            from experiments import lbs
            exploratory = lbs.actions(training_state.discover_state.lbs, env_state.obs[:, :args.obs_dim], jax.random.fold_in(key, 1409))
            actions = jnp.where(env_state.info["lbs_episode"][:, None], exploratory, actions)

        nstate = env.step(env_state, actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}

        return nstate, Transition(
            observation=policy_obs,
            action=actions,
            reward=nstate.reward,
            discount=1-nstate.done,
            extras={"state_extras": state_extras},
        )

    def multi_sample_actor_step(training_state, env, env_state, key, K, extra_fields):
        # Get K sets of actions from the actor
        keys = jax.random.split(key, K)
        means, log_stds = actor.apply(training_state.actor_state.params, env_state.obs)
        stds = jnp.exp(log_stds)

        actions = jnp.stack([
            nn.tanh(means + stds * jax.random.normal(k, shape=means.shape, dtype=means.dtype))
            for k in keys
        ])

        state = env_state.obs[:, :args.obs_dim]
        goal = env_state.obs[:, args.obs_dim:]

        sa_reprs = jax.vmap(
            lambda a: sa_encoder.apply(
                training_state.critic_state.params["sa_encoder"],
                state,
                a
            )
        )(actions)

        g_repr = g_encoder.apply(
            training_state.critic_state.params["g_encoder"],
            goal
        )

        q_values = -jnp.sqrt(
            jnp.sum((sa_reprs - g_repr) ** 2, axis=-1)
        )

        best_action_idx = jnp.argmax(q_values, axis=0)
        best_actions = jnp.take_along_axis(
            actions,
            best_action_idx[None, :, None],
            axis=0
        )[0]

        # Step environment with best actions
        nstate = env.step(env_state, best_actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}

        return nstate, Transition(
            observation=env_state.obs,
            action=best_actions,
            reward=nstate.reward,
            discount=1-nstate.done,
            extras={"state_extras": state_extras},
        )



    @jax.jit
    def get_experience(training_state, env_state, buffer_state, key):
        candidate_goals = None
        candidate_available = None
        if args.goal_sampler != "none":
            if args.expl_actor != 1:
                raise ValueError("Goal exploration currently requires stochastic expl_actor=1")
            key, goal_key = jax.random.split(key)
            if args.goal_sampler == "discover":
                selection_inputs = (replay_buffer, buffer_state, env_state.obs[:, args.obs_dim:],
                    env_state.info["first_obs"][:, :args.obs_dim], actor,
                    training_state.actor_state.params, training_state.discover_state, goal_key, args)
                if args.discover_revision in ("stable_v2", "lbs_discover_v3"):
                    candidate_goals, candidate_available, selection_stats = discover.choose_goals(
                        *selection_inputs, training_state.env_steps)
                    training_state = training_state.replace(discover_state=training_state.discover_state.replace(
                        selection_stats=selection_stats))
                else:
                    candidate_goals, candidate_available = discover.choose_goals(*selection_inputs)
            else:
                candidate_goals = select_behavior_goals(
                    replay_buffer, buffer_state, env_state.obs[:, args.obs_dim:], goal_key, args,
                    reset_states=env_state.info["first_obs"][:, :args.obs_dim] if args.goal_sampler == "trajectory_novelty" else None,
                )
        @jax.jit
        def f(carry, unused_t): #conducts a single actor step in environment
            env_state, current_key = carry
            current_key, next_key = jax.random.split(current_key)
            behavior_goal = None
            random_mask = None
            if candidate_goals is not None:
                # Preserve a commanded goal across unrolls until this episode ends.
                behavior_goal = episode_behavior_goals(
                    env_state.info["behavior_goal"], candidate_goals,
                    env_state.info["steps"], env_state.done,
                )
                goal_changes = env_state.info["behavior_goal_changes"] + jnp.any(
                    behavior_goal != env_state.info["behavior_goal"], axis=-1
                ).astype(jnp.int32)
            if args.goal_sampler == "discover":
                new_episode = (env_state.info["steps"] == 0) | (env_state.done > 0)
                completed = (env_state.done > 0) & env_state.info["discover_commanded"]
                completed_success = env_state.info["discover_reached"].astype(jnp.float32)
                commanded = jnp.where(new_episode, candidate_available, env_state.info["discover_commanded"])
                if args.discover_revision == "lbs_discover_v3":
                    from experiments import lbs
                    selected = jax.random.bernoulli(jax.random.fold_in(current_key, 233), lbs.episode_probability(training_state.env_steps, args.total_env_steps), (args.num_envs,))
                    lbs_episode = jnp.where(new_episode, selected, env_state.info["lbs_episode"])
                    env_state = env_state.replace(info={**env_state.info, "lbs_episode": lbs_episode})
                    commanded = commanded & ~lbs_episode
                reached_now = jnp.linalg.norm(env_state.obs[:, args.goal_start_idx:args.goal_end_idx] - behavior_goal, axis=-1) < .5
                reached = jnp.where(new_episode, False, env_state.info["discover_reached"]) | reached_now
                random_mask = commanded & reached
            action_goal = behavior_goal
            if args.goal_sampler == "discover" and args.discover_revision in ("stable_v2", "lbs_discover_v3"):
                action_goal = discover.action_goal(env_state.obs[:, args.obs_dim:], behavior_goal, commanded, reached)
                random_mask = jnp.zeros_like(commanded)
            if args.expl_actor == 1:
                env_state, transition = actor_step(training_state, env, env_state, current_key, extra_fields=("truncation", "seed"), behavior_goal=action_goal, random_mask=random_mask)
            elif args.expl_actor == 0:
                env_state, transition = deterministic_actor_step(training_state, env, env_state, extra_fields=("truncation", "seed"))
            else:
                env_state, transition = multi_sample_actor_step(training_state, env, env_state, current_key, args.expl_actor, extra_fields=("truncation", "seed"))
            if behavior_goal is not None:
                env_state = env_state.replace(info={**env_state.info, "behavior_goal": behavior_goal,
                                                     "behavior_goal_changes": goal_changes})
            if args.goal_sampler == "discover":
                env_state = env_state.replace(info={**env_state.info, "discover_reached": reached,
                                                     "discover_commanded": commanded})
                if args.discover_revision in ("stable_v2", "lbs_discover_v3"):
                    fields = [commanded, random_mask, new_episode & commanded & reached_now,
                              new_episode & commanded, commanded & reached]
                    if args.discover_revision == "lbs_discover_v3":
                        fields.append(env_state.info["lbs_episode"])
                    collection = jnp.stack(fields, axis=-1).astype(jnp.float32)
                    return (env_state, next_key), (transition, completed_success, completed, collection)
                return (env_state, next_key), (transition, completed_success, completed)
            return (env_state, next_key), transition

        (env_state, _), data = jax.lax.scan(f, (env_state, key), (), length=args.unroll_length)
        if args.goal_sampler == "discover":
            if args.discover_revision in ("stable_v2", "lbs_discover_v3"):
                data, successes, completed, collection = data
                stats = jnp.array([collection[..., 0].mean(), collection[..., 1].mean(),
                    collection[..., 2].sum() / jnp.maximum(collection[..., 3].sum(), 1.),
                    collection[..., 4].mean()])
                auxiliary = training_state.discover_state.replace(collection_stats=stats)
                if args.discover_revision == "lbs_discover_v3":
                    auxiliary = auxiliary.replace(lbs_step_fraction=collection[..., 5].mean())
                training_state = training_state.replace(discover_state=auxiliary)
            else:
                data, successes, completed = data
            training_state = training_state.replace(discover_state=discover.update_history(
                training_state.discover_state, successes, completed, args))

        if args.goal_sampler == "discover" and args.discover_revision == "lbs_discover_v3":
            auxiliary = discover.record_coverage(training_state.discover_state, data.observation)
            training_state = training_state.replace(discover_state=auxiliary)
        buffer_state = replay_buffer.insert(buffer_state, data)
        if args.goal_sampler == "discover":
            return training_state, env_state, buffer_state
        return env_state, buffer_state

    def prefill_replay_buffer(training_state, env_state, buffer_state, key):
        @jax.jit
        def f(carry, unused):
            del unused
            training_state, env_state, buffer_state, key = carry
            key, new_key = jax.random.split(key)
            experience = get_experience(training_state, env_state, buffer_state, key)
            if args.goal_sampler == "discover":
                training_state, env_state, buffer_state = experience
            else:
                env_state, buffer_state = experience
            training_state = training_state.replace(
                env_steps=training_state.env_steps + args.env_steps_per_actor_step,
            )
            return (training_state, env_state, buffer_state, new_key), ()

        return jax.lax.scan(f, (training_state, env_state, buffer_state, key), (), length=args.num_prefill_actor_steps)[0]

    if args.donate_replay:
        # Transfer ownership during initial filling too; otherwise the large zero
        # buffer remains live alongside the scan's working and output buffers.
        prefill_replay_buffer = jax.jit(prefill_replay_buffer, donate_argnums=(2,))

    @jax.jit
    def update_actor_and_alpha(transitions, training_state, key):
        actor_batch_size = args.batch_size
        transitions = jax.tree_util.tree_map(
            lambda x: x[:actor_batch_size],
            transitions
        )
        def actor_loss(actor_params, critic_params, log_alpha, transitions, key):
            obs = transitions.observation           # expected_shape = batch_size, obs_size + goal_size
            state = obs[:, :args.obs_dim]
            future_state = transitions.extras["future_state"]
            goal = future_state[:, args.goal_start_idx : args.goal_end_idx]
            observation = jnp.concatenate([state, goal], axis=1)

            means, log_stds = actor.apply(actor_params, observation)
            stds = jnp.exp(log_stds)
            x_ts = means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype)
            action = nn.tanh(x_ts)
            log_prob = jax.scipy.stats.norm.logpdf(x_ts, loc=means, scale=stds)
            log_prob -= jnp.log((1 - jnp.square(action)) + 1e-6)
            log_prob = log_prob.sum(-1)           # dimension = B

            sa_encoder_params, g_encoder_params = critic_params["sa_encoder"], critic_params["g_encoder"]
            sa_repr = sa_encoder.apply(sa_encoder_params, state, action)
            g_repr = g_encoder.apply(g_encoder_params, goal)

            qf_pi = -jnp.sqrt(jnp.sum((sa_repr - g_repr) ** 2, axis=-1))

            if args.disable_entropy:
                actor_loss = -jnp.mean(qf_pi)
            else:
                actor_loss = jnp.mean( jnp.exp(log_alpha) * log_prob - (qf_pi) )
            bc_loss = jnp.array(0., dtype=actor_loss.dtype)
            if args.training_mode == "offline":
                from experiments.objectives import frozen_actor_objective
                actor_loss, bc_loss = frozen_actor_objective(
                    args.offline_actor_objective, actor_loss, qf_pi,
                    nn.tanh(means), transitions.action, args.offline_bc_coeff)

            saturation = jnp.mean(jnp.abs(nn.tanh(means)) > .99)
            return actor_loss, (log_prob, bc_loss, -jnp.mean(qf_pi), saturation)

        def alpha_loss(alpha_params, log_prob):
            alpha = jnp.exp(alpha_params["log_alpha"])
            alpha_loss = alpha * jnp.mean(jax.lax.stop_gradient(-log_prob - target_entropy))
            return jnp.mean(alpha_loss)

        (actorloss, (log_prob, bc_loss, q_loss, saturation)), actor_grad = jax.value_and_grad(actor_loss, has_aux=True)(training_state.actor_state.params, training_state.critic_state.params, training_state.alpha_state.params['log_alpha'], transitions, key)
        new_actor_state = training_state.actor_state.apply_gradients(grads=actor_grad)

        if args.training_mode == "offline" and args.offline_actor_objective in ("gcbc", "normalized_crl_bc"):
            alphaloss = jnp.array(0.)
            new_alpha_state = training_state.alpha_state
        else:
            alphaloss, alpha_grad = jax.value_and_grad(alpha_loss)(training_state.alpha_state.params, log_prob)
            new_alpha_state = training_state.alpha_state.apply_gradients(grads=alpha_grad)

        training_state = training_state.replace(actor_state=new_actor_state, alpha_state=new_alpha_state)

        gcbc = args.training_mode == "offline" and args.offline_actor_objective == "gcbc"
        normalized = args.training_mode == "offline" and args.offline_actor_objective == "normalized_crl_bc"
        q_objective = jnp.array(0.) if gcbc else (q_loss / jnp.maximum(q_loss, 1e-3) if normalized else q_loss)
        bc_penalty = bc_loss * (1. if gcbc else (args.offline_bc_coeff if args.training_mode == "offline" else 0.))
        metrics = {
            "sample_entropy": -log_prob,
            "actor_loss": actorloss,
            "actor_saturation_fraction": saturation,
            "bc_loss": bc_loss,
            "actor_q_loss": q_loss,
            "actor_q_objective": q_objective,
            "actor_bc_penalty": bc_penalty,
            "actor_entropy_term": jnp.array(0.) if gcbc or normalized else actorloss - q_objective - bc_penalty,
            "alph_aloss": alphaloss,
            "log_alpha": training_state.alpha_state.params["log_alpha"],
        }

        return training_state, metrics

    @jax.jit
    def update_critic(transitions, training_state, key):
        critic_batch_size = args.batch_size
        transitions = jax.tree_util.tree_map(
            lambda x: x[:critic_batch_size],
            transitions
        )
        def critic_loss(critic_params, transitions, key):
            sa_encoder_params, g_encoder_params = critic_params["sa_encoder"], critic_params["g_encoder"]

            obs = transitions.observation[:, :args.obs_dim]
            action = transitions.action

            sa_repr = sa_encoder.apply(sa_encoder_params, obs, action)
            g_repr = g_encoder.apply(g_encoder_params, transitions.observation[:, args.obs_dim:])

            # InfoNCE
            logits = -jnp.sqrt(jnp.sum((sa_repr[:, None, :] - g_repr[None, :, :]) ** 2, axis=-1))       # shape = BxB
            critic_loss = -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1))

            # logsumexp regularisation
            logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
            critic_loss += args.logsumexp_penalty_coeff * jnp.mean(logsumexp**2)

            I = jnp.eye(critic_batch_size)
            correct = jnp.argmax(logits, axis=1) == jnp.arange(critic_batch_size)
            logits_pos = jnp.mean(jnp.diag(logits))
            logits_neg = jnp.sum(logits * (1 - I)) / max(critic_batch_size * (critic_batch_size - 1), 1)


            return critic_loss, (logsumexp, I, correct, logits_pos, logits_neg)

        (loss, (logsumexp, I, correct, logits_pos, logits_neg)), grad = jax.value_and_grad(critic_loss, has_aux=True)(training_state.critic_state.params, transitions, key)
        new_critic_state = training_state.critic_state.apply_gradients(grads=grad)
        training_state = training_state.replace(critic_state = new_critic_state)

        metrics = {
            "categorical_accuracy": jnp.mean(correct),
            "logits_pos": logits_pos,
            "logits_neg": logits_neg,
            "logsumexp": logsumexp.mean(),
            "critic_loss": loss,
        }

        return training_state, metrics

    @jax.jit
    def sgd_step(carry, transitions):
        training_state, key = carry
        key, critic_key, actor_key, = jax.random.split(key, 3)

        training_state, actor_metrics = update_actor_and_alpha(transitions, training_state, actor_key)

        training_state, critic_metrics = update_critic(transitions, training_state, critic_key)
        if args.goal_sampler == "discover":
            auxiliary = jax.lax.cond(
                training_state.gradient_steps.astype(jnp.int32) % args.discover_update_every == 0,
                lambda state: discover.update_ensemble(state, transitions, actor,
                    training_state.actor_state.params, jax.random.fold_in(critic_key, 901), args),
                lambda state: state, training_state.discover_state)
            training_state = training_state.replace(discover_state=auxiliary)
            critic_metrics["discover_td_loss"] = auxiliary.last_loss
            critic_metrics["discover_updates"] = auxiliary.updates.astype(jnp.float32)
            critic_metrics["discover_achievability_weight"] = auxiliary.coefficients[0]
            critic_metrics["discover_relevance_weight"] = auxiliary.coefficients[1]
            critic_metrics["discover_command_success_rate"] = auxiliary.recent_success.sum() / jnp.maximum(auxiliary.recent_valid.sum(), 1)
            if args.discover_revision in ("stable_v2", "lbs_discover_v3"):
                for index, name in enumerate(discover.SELECTION_METRICS):
                    critic_metrics["discover_" + name] = auxiliary.selection_stats[index]
                for index, name in enumerate(discover.COLLECTION_METRICS):
                    critic_metrics["discover_" + name] = auxiliary.collection_stats[index]

        if args.goal_sampler == "discover" and args.discover_revision == "lbs_discover_v3":
            from experiments import lbs
            auxiliary = training_state.discover_state
            intrinsic = jax.lax.cond(training_state.gradient_steps.astype(jnp.int32) % 25 == 0,
                lambda state: lbs.update(state, transitions, jax.random.fold_in(critic_key, 4101), args.obs_dim),
                lambda state: state, auxiliary.lbs)
            training_state = training_state.replace(discover_state=auxiliary.replace(lbs=intrinsic))
            for i, name in enumerate(["lbs_surprise", "lbs_model_loss", "lbs_critic_loss", "lbs_actor_loss"]):
                critic_metrics[name] = intrinsic.metrics[i]
            critic_metrics["lbs_step_fraction"] = auxiliary.lbs_step_fraction
            critic_metrics["visited_xy_bins"] = auxiliary.coverage.sum().astype(jnp.float32)

        training_state = training_state.replace(gradient_steps = training_state.gradient_steps + 1)

        metrics = {}
        metrics.update(actor_metrics)
        metrics.update(critic_metrics)

        return (training_state, key,), metrics

    @jax.jit
    def training_step(training_state, env_state, buffer_state, key, t):
        experience_key1, experience_key2, sampling_key, training_key, sgd_batches_key = jax.random.split(key, 5)

        if args.training_mode == "online":
            experience = get_experience(training_state, env_state, buffer_state, experience_key1)
            if args.goal_sampler == "discover":
                training_state, env_state, buffer_state = experience
            else:
                env_state, buffer_state = experience
            training_state = training_state.replace(
                env_steps=training_state.env_steps + args.env_steps_per_actor_step,
            )

        transitions_list = []
        for _ in range(args.num_episodes_per_env):
            buffer_state, new_transitions = replay_buffer.sample(buffer_state)
            transitions_list.append(new_transitions)

        # Concatenate all sampled transitions
        transitions = jax.tree_util.tree_map(
            lambda *arrays: jnp.concatenate(arrays, axis=0),
            *transitions_list
        )

        # process transitions for training
        batch_keys = jax.random.split(sampling_key, transitions.observation.shape[0])
        flatten = discover.flatten_with_next if args.goal_sampler == "discover" else TrajectoryUniformSamplingQueue.flatten_crl_fn
        if args.fast_goal_sampling:
            from experiments.fast_goal_sampling import flatten_with_next
            flatten = flatten_with_next
        transitions = jax.vmap(flatten, in_axes=(None, 0, 0))(
            (args.gamma, args.obs_dim, args.goal_start_idx, args.goal_end_idx), transitions, batch_keys
        )

        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1,) + x.shape[2:], order="F"),
            transitions,
        )


        permutation = jax.random.permutation(experience_key2, len(transitions.observation))
        transitions = jax.tree_util.tree_map(lambda x: x[permutation], transitions)

        # I added this code, so as to ensure len(transitions.observation) is divisible by batch_size
        num_full_batches = len(transitions.observation) // args.batch_size
        transitions = jax.tree_util.tree_map(lambda x: x[:num_full_batches * args.batch_size], transitions)

        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1, args.batch_size) + x.shape[1:]),
            transitions,
        )

        if args.use_all_batches == 0:
            num_total_batches = transitions.observation.shape[0]
            batch_count = args.num_sgd_batches_per_training_step
            if args.training_mode == "offline":
                batch_count = math.gcd(batch_count, args.offline_updates // args.num_epochs)
            selected_indices = jax.random.permutation(
                sgd_batches_key,
                num_total_batches
            )[:batch_count]
            transitions = jax.tree_util.tree_map(
                lambda x: x[selected_indices],
                transitions
            )

        # take actor-step worth of training-step
        (training_state, _,), metrics = jax.lax.scan(sgd_step, (training_state, training_key), transitions)

        return (training_state, env_state, buffer_state,), metrics

    @partial(jax.jit, static_argnames=("epoch_steps",), donate_argnums=(2,) if args.donate_replay else ())
    def training_epoch(
        training_state,
        env_state,
        buffer_state,
        key,
        epoch_steps,
    ):
        @jax.jit
        def f(carry, t):
            ts, es, bs, k = carry
            k, train_key = jax.random.split(k, 2)
            (ts, es, bs,), metrics = training_step(ts, es, bs, train_key, t)
            return (ts, es, bs, k), metrics

        if args.training_mode == "offline":
            updates_per_epoch = args.offline_updates // args.num_epochs
            # Ensure exact update budgets, including the last partial group.
            # Offline jobs use an SGD group that divides the epoch budget.
            group_size = math.gcd(args.num_sgd_batches_per_training_step, updates_per_epoch)
            if args.use_all_batches:
                raise ValueError("Offline jobs require use_all_batches=0")
            steps = updates_per_epoch // group_size
        else:
            steps = epoch_steps * args.training_steps_multiplier
        (training_state, env_state, buffer_state, key), metrics = jax.lax.scan(f, (training_state, env_state, buffer_state, key), jnp.arange(steps))


        metrics["buffer_current_size"] = replay_buffer.size(buffer_state)
        return training_state, env_state, buffer_state, metrics

    def persist_metrics(metrics,epoch,video=None):
        if not all(np.isfinite(np.asarray(value)).all() for value in metrics.values()):
            raise FloatingPointError("Non-finite training or evaluation metrics")
        with (save_path / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metrics,default=json_default)+"\n")
        if args.track:
            payload=training_log_payload(metrics,video=video)
            wandb.log(payload,step=epoch-1,commit=True)
            if args.wandb_mode == 'offline':trigger_sync()
        print(f"evaluation {epoch} recorded. metrics: {metrics}",flush=True)

    async_client = None
    if args.async_eval:
        from experiments.async_eval import AsyncEvaluation
        async_client=AsyncEvaluation(args,save_path,persist_metrics)
        ready=json.loads((Path(args.eval_service_dir)/'service.json').read_text())
        write_json(save_path/'evaluation_protocol.json',{
            'mode':args.evaluation_protocol,'num_eval_envs':args.num_eval_envs,'episode_length':1000,
            'bank_path':args.eval_bank_path,'bank_sha256':args.eval_bank_sha256,
            'service_pid':ready['pid'],'preloaded_at_epoch':ready['preloaded_at_epoch'],
            'learner_prefill_started_at_epoch':time.time(),'same_panel_at_every_evaluation':args.evaluation_protocol == 'fixed64'})

    if args.resume:
        prefill_key = jax.random.fold_in(key, 20261207)
    else:
        key, prefill_key = jax.random.split(key, 2)

    if args.training_mode == "online" and (not args.resume or resume_plan['kind'] != 'full_state'):
        training_state, env_state, buffer_state, _ = prefill_replay_buffer(
            training_state, env_state, buffer_state, prefill_key
        )
        if args.resume:
            refill_debt = args.num_prefill_actor_steps
            print(f'Rebuilt live FIFO with {args.num_prefill_env_steps} counted interactions; deducting these from remaining collection steps', flush=True)


    if args.async_eval:
        evaluator = None
    elif args.eval_actor == 0:
        '''Setting up evaluator'''
        evaluator = CrlEvaluator(
            deterministic_actor_step,
            eval_env,
            num_eval_envs=args.num_eval_envs,
            episode_length=args.episode_length,
            key=eval_env_key,
        )

    elif args.eval_actor == 1:
        key, eval_actor_key = jax.random.split(key)
        evaluator = CrlEvaluator(
            lambda training_state, env, env_state, extra_fields: actor_step(
                training_state,
                env,
                env_state,
                eval_actor_key,
                extra_fields
            ),
            eval_env,
            num_eval_envs=args.num_eval_envs,
            episode_length=args.episode_length,
            key=eval_env_key,
        )

    elif args.eval_actor > 1:
        key, eval_actor_key = jax.random.split(key)
        evaluator = CrlEvaluator(
            # Replace deterministic_actor_step with a partial function of multi_sample_actor_step
            lambda training_state, env, env_state, extra_fields: multi_sample_actor_step(
                training_state,
                env,
                env_state,
                eval_actor_key,
                args.eval_actor,
                extra_fields
            ),
            eval_env,
            num_eval_envs=args.num_eval_envs,
            episode_length=args.episode_length,
            key=eval_env_key,
        )


    training_walltime = restored_walltime
    print('starting training....', flush=True)
    start_time = time.time()
    if args.benchmark_gate_dir:
        from experiments.benchmark_runtime import run_timed_benchmark
        initial_states=[training_state,env_state,buffer_state]
        del training_state,env_state,buffer_state
        run_timed_benchmark(args,save_path,training_epoch,initial_states,key,async_client)
        raise SystemExit(0)

    stratified = None
    if args.dataset_export_path and args.dataset_retention == "time_stratified":
        from experiments.stratified_replay import StratifiedReplay
        stratified = StratifiedReplay(save_path, args, buffer_state, resume_epoch=start_epoch if args.resume else None)

    if args.resume and args.checkpoint and args.resume_checkpoint_every:
        from experiments.recovery import save_full
        save_full(save_path, training_state, env_state, buffer_state, key, start_epoch, training_walltime, args.training_mode, refill_debt)

    for ne in range(start_epoch, args.num_epochs):
        if async_client is not None:async_client.check()

        t = time.time()

        key, epoch_key = jax.random.split(key)
        epoch_steps = args.num_training_steps_per_epoch
        if args.training_mode == "online" and args.balance_epoch_steps:
            remaining_steps = (args.total_env_steps - args.num_prefill_env_steps) // args.env_steps_per_actor_step
            epoch_steps += int(ne < remaining_steps % args.num_epochs)
        if refill_debt:
            paid = min(refill_debt, max(0, epoch_steps-1))
            epoch_steps -= paid
            refill_debt -= paid
        training_state, env_state, buffer_state, metrics = training_epoch(training_state, env_state, buffer_state, epoch_key, epoch_steps)

        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        metrics = jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

        if stratified is not None:
            stratified.observe(ne+1, buffer_state)
        epoch_training_time = time.time() - t
        training_walltime += epoch_training_time
        with (save_path/'training_intervals.jsonl').open('a') as stream:
            stream.write(json.dumps({'epoch':ne+1,'started_at_epoch':t,'finished_at_epoch':time.time(),
                                     'env_steps':int(training_state.env_steps)})+'\n')

        sps = (args.env_steps_per_actor_step * epoch_steps * args.training_steps_multiplier) / epoch_training_time if args.training_mode == "online" else 0.0
        metrics = {
            "training/sps": sps,
            "training/walltime": training_walltime,
            "training/envsteps": training_state.env_steps.item(),
            "training/gradient_steps": training_state.gradient_steps.item(),
            "training/updates_per_second": (args.offline_updates / args.num_epochs / epoch_training_time) if args.training_mode == "offline" else 0.0,
            **{f"training/{name}": value for name, value in metrics.items()},
        }

        video_meta = None
        overlapping_history = ne + 1 <= logged_through_epoch
        record_video = video_due(ne + 1, args.video_every) and not overlapping_history
        if not args.async_eval and not overlapping_history:
            metrics = evaluator.run_evaluation(training_state, metrics, record_video=record_video)
        if record_video and not args.async_eval:
            video_path = save_path / "videos" / f"eval_{ne + 1:04d}.mp4"
            video_meta = save_episode_video(eval_env.sys, evaluator.last_video_qpos, video_path,
                                            args.eval_env_id, eval_env.dt, args.video_width, args.video_height)
            video_meta.update(evaluation_count=ne + 1, env_steps=int(training_state.env_steps),
                              eval_env_id=args.eval_env_id,
                              gradient_steps=int(training_state.gradient_steps), source="same evaluation batch, first episode of env 0")
            write_json(video_path.with_suffix(".json"), video_meta)
            metrics["video/render_seconds"] = video_meta["render_seconds"]
            metrics["video/frames"] = video_meta["frames"]
            print(f"Saved evaluation episode video: {video_path}", flush=True)
        if args.training_mode == "online" and args.goal_sampler != "none":
            metrics["training/behavior_goal_changes"] = int(jnp.sum(env_state.info["behavior_goal_changes"]))
            metrics["training/behavior_goal_differs_from_environment_fraction"] = float(jnp.mean(
                jnp.any(env_state.info["behavior_goal"] != env_state.obs[:, args.obs_dim:], axis=-1)
            ))
        metrics["epoch"] = ne + 1
        if not all(np.isfinite(np.asarray(value)).all() for value in metrics.values()):
            raise FloatingPointError("Non-finite training or evaluation metrics")
        if overlapping_history:
            with (Path(resume_plan['session_directory'])/'overlap_training_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics, default=json_default)+'\n')
            print(f'epoch {ne+1} recovery overlap complete; historical evaluation and W&B row preserved', flush=True)
        elif async_client is not None:
            async_client.submit(training_state.actor_state.params,metrics,ne+1)
            print(f"epoch {ne+1} training complete; fixed evaluation submitted without waiting for rollout",flush=True)
        else:
            persist_metrics(metrics,ne+1,video=video_meta)

        if args.checkpoint:
            if ne < 5 or ne >= args.num_epochs - 5 or ne % 10 == 0:
                # Save current policy and critic params.
                params = (training_state.alpha_state.params, training_state.actor_state.params, training_state.critic_state.params)
                counter = int(training_state.gradient_steps) if args.training_mode == "offline" else int(training_state.env_steps)
                path = f"{save_path}/step_{counter}.pkl"
                save_params(path, params)
                if args.goal_sampler == "discover" and args.discover_revision in ("stable_v2", "lbs_discover_v3"):
                    auxiliary = training_state.discover_state
                    save_params(f"{save_path}/discover_step_{counter}.pkl", {
                        "critic_params": auxiliary.critic.params, "target_params": auxiliary.target_params,
                        "optimizer_state": auxiliary.critic.opt_state, "coefficients": auxiliary.coefficients,
                        "recent_success": auxiliary.recent_success, "recent_valid": auxiliary.recent_valid,
                        "updates": auxiliary.updates, "selection_stats": auxiliary.selection_stats,
                        "collection_stats": auxiliary.collection_stats,
                    })


        if args.goal_sampler == "discover" and args.discover_revision == "lbs_discover_v3" and args.checkpoint and (ne % 10 == 0 or ne == args.num_epochs-1):
            from experiments import lbs
            save_params(f"{save_path}/lbs_latest.pkl", lbs.checkpoint(training_state.discover_state.lbs))

        if args.checkpoint and args.resume_checkpoint_every and ((ne+1) % args.resume_checkpoint_every == 0 or ne == args.num_epochs-1):
            if async_client is not None:
                async_client.flush()
            from experiments.recovery import save_full
            save_full(save_path, training_state, env_state, buffer_state, key, ne+1, training_walltime, args.training_mode, refill_debt)

        hours_passed = (time.time() - start_time) / 3600
        print(f"Time elapsed: {hours_passed:.3f} hours", flush=True)


    if async_client is not None:async_client.close()

    if args.checkpoint:
        # Save current policy and critic params.
        params = (training_state.alpha_state.params, training_state.actor_state.params, training_state.critic_state.params)
        path = f"{save_path}/final.pkl"
        save_params(path, params)

    # After training is complete, render the final policy
    if args.capture_vis:
        def render_policy(training_state, save_path):
            """Renders the policy and saves it as an HTML file."""
            @jax.jit
            def policy_step(env_state, actor_params):
                means, _ = actor.apply(actor_params, env_state.obs)
                actions = nn.tanh(means)
                next_state = env.step(env_state, actions)
                return next_state, env_state

            rollout_states = []
            for i in range(args.num_render):
                env = make_env(args.eval_env_id)

                rng = jax.random.PRNGKey(seed=i+1)
                env_state = jax.jit(env.reset)(rng)

                for _ in range(args.vis_length):
                    env_state, current_state = policy_step(env_state, training_state.actor_state.params)
                    rollout_states.append(current_state.pipeline_state)

            # Render and save
            html_string = html.render(env.sys, rollout_states)
            render_path = f"{save_path}/vis.html"
            with open(render_path, "w") as f:
                f.write(html_string)

        print("Rendering final policy...", flush=True)
        try:
            render_policy(training_state, save_path)
        except Exception as e:
            print(f"Error rendering final policy: {e}", flush=True)

    #After training is complete, save the Args
    if args.checkpoint:
        with open(f"{save_path}/args.pkl", 'wb') as f:
            pickle.dump(args, f)
        print(f"Saved args to {save_path}/args.pkl", flush=True)

    args.actual_env_steps = int(training_state.env_steps)
    if args.dataset_export_path:
        if args.training_mode != "online":
            raise ValueError("Only online collectors may export datasets")
        export_replay(args.dataset_export_path, buffer_state, args, data_override=stratified.finish() if stratified is not None else None)
    if args.track:
        wandb_run.summary.update({"actual_env_steps": args.actual_env_steps,
                                  "actual_gradient_steps": int(training_state.gradient_steps)})
        wandb.finish()
    write_json(save_path / "complete.json", {
        "env_steps": args.actual_env_steps,
        "gradient_steps": int(training_state.gradient_steps),
        "epochs": args.num_epochs,
        "training_mode": args.training_mode,
        "completed_evaluations":len({int(json.loads(line)['epoch']) for line in (save_path/'metrics.jsonl').read_text().splitlines()}) if args.async_eval else args.num_epochs,
        "evaluation_bank_sha256":args.eval_bank_sha256 if args.async_eval else None,
        "jax_gpu_memory": [
            {"device": str(device), **{
                key: int(value) for key, value in (device.memory_stats() or {}).items()
                if key in ("bytes_in_use", "peak_bytes_in_use", "bytes_reserved", "peak_bytes_reserved", "bytes_limit")
            }}
            for device in jax.local_devices() if device.platform == "gpu"
        ],
    })

    #After training is complete, save the replay buffer (if save_buffer is 1, this takes a lot of memory)
    if args.checkpoint:
        if args.save_buffer:
            print("Saving final buffer_state and buffer data (everything needed to recreate replay_buffer)...", flush=True)
            try:
                buffer_path = f"{save_path}/final_buffer.pkl"
                buffer_data = {
                    'buffer_state': buffer_state,
                    'max_replay_size': args.max_replay_size,
                    'batch_size': args.batch_size,
                    'num_envs': args.num_envs,
                    'episode_length': args.episode_length,
                }
                with open(buffer_path, 'wb') as f:
                    pickle.dump(buffer_data, f)
                print(f"Saved replay_buffer to {buffer_path}", flush=True)
            except Exception as e:
                print(f"Error saving final replay buffer: {e}", flush=True)
