"""Local logs, immutable replay snapshots, and achieved-goal exploration.

The novelty sampler is inspired by MEGA; it is not a reproduction of MEGA's
KDE, goal relabeling, or OMEGA machinery. It only changes behavior goals.
"""
import hashlib
import json
from pathlib import Path


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=json_default) + "\n")
    temp.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_provenance(output_path):
    import importlib.metadata
    import subprocess
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import jax

    root = Path(__file__).resolve().parents[1]
    files = [root / "train.py", root / "buffer.py", root / "evaluator.py",
             *sorted((root / "experiments").glob("*.py")),
             *sorted((root / "envs").rglob("*.py")),
             *sorted((root / "envs/assets").rglob("*.xml"))]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                            text=True, capture_output=True, check=True).stdout.strip()
    upstream = subprocess.run(["git", "merge-base", "HEAD", "refs/remotes/origin/main"],
                              cwd=root, text=True, capture_output=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                            text=True, capture_output=True, check=True)
    write_json(output_path, {
        "created_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "git_commit": commit,
        "git_dirty": bool(status.stdout.strip()),
        "upstream_commit": upstream.stdout.strip() if upstream.returncode == 0 else None,
        "source_sha256": {str(p.relative_to(root)): file_sha256(p) for p in files},
        "versions": {p: importlib.metadata.version(p) for p in
                     ("jax", "jaxlib", "flax", "optax", "brax", "mujoco", "mujoco-mjx", "wandb",
                      "mediapy", "imageio-ffmpeg")},
        "devices": [str(device) for device in jax.devices()],
    })


def export_replay(path, buffer_state, args, data_override=None):
    import jax
    import numpy as np

    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    data_path = path / "data.npy"
    # Export only initialized rows, in the queue's chronological order.
    stop = int(buffer_state.insert_position)
    start = int(buffer_state.sample_position)
    data = np.asarray(jax.device_get(buffer_state.data[start:stop])) if data_override is None else data_override
    if len(data) <= args.episode_length:
        raise ValueError("Replay snapshot needs more than one episode of rows")
    np.save(data_path, data, allow_pickle=False)
    metadata = {
        "schema_version": 1,
        "env_id": args.env_id,
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "num_envs": int(data.shape[1]),
        "training_num_envs": args.num_envs,
        "episode_length": args.episode_length,
        "obs_dim": args.obs_dim,
        "goal_start_idx": args.goal_start_idx,
        "goal_end_idx": args.goal_end_idx,
        "collector_depth": args.actor_depth,
        "collector_seed": args.seed,
        "collector_goal_sampler": args.goal_sampler,
        "collector_discover_revision": getattr(args, "discover_revision", "v1") if args.goal_sampler == "discover" else None,
        "collector_env_steps": args.actual_env_steps,
        "retention": getattr(args, "dataset_retention", "final_fifo"),
        "reward_semantics": "Original environment reward; may refer to a different goal than the behavior command. CRL does not use it.",
        "sha256": file_sha256(data_path),
    }
    write_json(path / "metadata.json", metadata)
    return metadata


def load_replay(path, replay_buffer, key, args):
    import jax.numpy as jnp
    import numpy as np
    from buffer import ReplayBufferState

    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    if meta.get("capacity_only") and not getattr(args, "capacity_probe", False):
        raise ValueError("Synthetic capacity data cannot be used for a main experiment")
    required_revision = getattr(args, "offline_discover_revision", "")
    if required_revision and (meta.get("collector_discover_revision") != required_revision or
                              meta.get("collector_goal_sampler") != "discover"):
        raise ValueError("Dataset DISCOVER revision differs from this frozen-data comparison")
    for field in ("env_id", "num_envs", "episode_length", "obs_dim",
                  "goal_start_idx", "goal_end_idx"):
        if meta[field] != getattr(args, field):
            raise ValueError(f"Dataset {field}: {meta[field]} != {getattr(args, field)}")
    if file_sha256(path / "data.npy") != meta["sha256"]:
        raise ValueError("Dataset SHA256 mismatch")
    data = np.load(path / "data.npy", mmap_mode="r", allow_pickle=False)
    if list(data.shape) != meta["shape"] or str(data.dtype) != meta["dtype"]:
        raise ValueError("Dataset shape/dtype differs from metadata")
    if data.shape != replay_buffer._data_shape:
        raise ValueError(f"Dataset shape {data.shape} != replay {replay_buffer._data_shape}")
    return ReplayBufferState(
        data=jnp.asarray(data), insert_position=jnp.array(len(data), jnp.int32),
        sample_position=jnp.zeros((), jnp.int32), key=key,
    ), meta


def episode_behavior_goals(previous, candidates, steps, done):
    """Brax resets observations on done before resetting its step counter."""
    import jax.numpy as jnp
    new_episode = (steps == 0) | (done > 0)
    return jnp.where(new_episode[:, None], candidates, previous)


def select_behavior_goals(replay_buffer, buffer_state, default_goals, key, args, reset_states=None):
    """Prepare candidate commands per unroll; caller adopts them at episode resets."""
    import jax
    import jax.numpy as jnp
    if args.goal_sampler == "trajectory_novelty":
        from experiments.goal_curriculum import trajectory_goals
        if reset_states is None:
            raise ValueError("Trajectory goals require actual reset-state observations")
        return trajectory_goals(replay_buffer, buffer_state, default_goals, reset_states, key, args)

    def sample(_):
        kt, ke, kc, km = jax.random.split(key, 4)
        n = args.goal_candidates + args.goal_reference_size
        times = jax.random.randint(kt, (n,), 0, buffer_state.insert_position)
        envs = jax.random.randint(ke, (n,), 0, args.num_envs)
        raw = buffer_state.data[times, envs]
        observations = replay_buffer._unflatten_fn(raw[None]).observation[0]
        goals = observations[:, args.goal_start_idx:args.goal_end_idx]
        candidates = goals[:args.goal_candidates]
        references = goals[args.goal_candidates:]
        valid = jnp.all(jnp.isfinite(candidates), axis=1)
        # Humanoid commanded goals have standing height; density uses XY only.
        if "humanoid" in args.env_id:
            valid &= (candidates[:, 2] >= 1.0) & (candidates[:, 2] <= 2.0)
            candidates = candidates.at[:, 2].set(1.25)
            features, ref_features = candidates[:, :2], references[:, :2]
        elif args.env_id.startswith("ant_") and "maze" in args.env_id:
            # Ant commands contain XY only; observation index 2 is torso height.
            heights = observations[:args.goal_candidates, 2]
            valid &= (heights >= 0.2) & (heights <= 1.0)
            features, ref_features = candidates, references
        else:
            features, ref_features = candidates, references
        if args.goal_sampler == "uniform":
            scores = jnp.zeros((args.goal_candidates,))
        else:
            scale = jnp.maximum(jnp.std(ref_features, axis=0), 0.05)
            squared = jnp.sum(((features[:, None] - ref_features[None]) / scale) ** 2, axis=-1)
            nearest, _ = jax.lax.top_k(-squared, args.goal_knn_k)
            scores = jnp.log(jnp.maximum(-nearest[:, -1], 1e-6))
            # Bounded log-density proxy avoids a single distant point dominating.
            scores = jnp.clip(scores, -8.0, 8.0) / args.goal_temperature
        scores = jnp.where(valid, scores, -jnp.inf)
        # Keep categorical well-defined even when all candidates are invalid.
        scores = jnp.where(jnp.any(valid), scores, jnp.zeros_like(scores))
        indices = jax.random.categorical(kc, scores, shape=(args.num_envs,))
        selected = candidates[indices]
        use = jax.random.bernoulli(km, args.exploration_goal_fraction, (args.num_envs,))
        use &= jnp.any(valid)
        return jnp.where(use[:, None], selected, default_goals)

    # No zero-filled buffer values enter candidate selection during bootstrap.
    return jax.lax.cond(buffer_state.insert_position >= args.min_replay_size,
                        sample, lambda _: default_goals, operand=None)
