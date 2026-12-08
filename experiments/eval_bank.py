"""A policy-independent, diverse, immutable panel of 64 evaluation resets."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.runtime import file_sha256, write_json


def make_env(env_id,reset_noise_scale=None):
    from experiments.compat import install
    install()
    options={} if reset_noise_scale is None else {'reset_noise_scale':reset_noise_scale}
    if env_id.startswith("ant_"):
        from envs.ant_maze import AntMaze
        return AntMaze(backend="spring", exclude_current_positions_from_observation=False,
                       terminate_when_unhealthy=True, maze_layout_name=env_id[4:],**options)
    if env_id.startswith("humanoid_"):
        from envs.humanoid_maze import HumanoidMaze
        return HumanoidMaze(backend="spring", maze_layout_name=env_id[9:],**options)
    raise ValueError(f"Unsupported evaluation task: {env_id}")


def farthest_order(points, count):
    points = np.asarray(points, np.float64)
    scale = np.maximum(points.std(axis=0), 1e-6)
    points = (points - points.mean(axis=0)) / scale
    chosen, distances = [], np.full(len(points), np.inf)
    for _ in range(min(count, len(points))):
        scores = ((points - points.mean(axis=0)) ** 2).sum(axis=1) if not chosen else distances.copy()
        scores[chosen] = -np.inf
        index = int(scores.argmax())
        chosen.append(index)
        distances = np.minimum(distances, ((points - points[index]) ** 2).sum(axis=1))
    return np.asarray(chosen)


def select_diverse(features, groups, group_coordinates, count=64):
    """Balance valid start/goal strata, then greedily maximize reset-state separation."""
    features = np.asarray(features, np.float64)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    coordinates = np.asarray([group_coordinates[np.flatnonzero(groups == g)[0]] for g in unique])
    ordered = unique[farthest_order(coordinates, min(count, len(unique)))]
    normalized = (features - features.mean(axis=0)) / np.maximum(features.std(axis=0), 1e-6)
    selected = []
    distances = np.full(len(features), np.inf)
    while len(selected) < count:
        progressed = False
        for group in ordered:
            pool = np.flatnonzero(groups == group)
            pool = pool[~np.isin(pool, selected)]
            if not len(pool):
                continue
            scores = distances[pool] if selected else ((normalized[pool] - normalized[pool].mean(axis=0)) ** 2).sum(axis=1)
            index = int(pool[np.argmax(scores)])
            selected.append(index)
            distances = np.minimum(distances, ((normalized - normalized[index]) ** 2).sum(axis=1))
            progressed = True
            if len(selected) == count:
                break
        if not progressed:
            raise ValueError("Not enough distinct reset candidates")
    return np.asarray(selected)


def prepare(env_id, output, seed=0, pool_size=4096, count=64,reset_noise_scale=None):
    import jax
    from brax import envs
    output = Path(output)
    if output.exists():
        meta = json.loads(output.with_suffix(".json").read_text())
        if (meta["eval_env_id"], meta["seed"], meta["pool_size"], meta["num_envs"]) != (env_id, seed, pool_size, count):
            raise ValueError("Existing evaluation bank has a different protocol")
        assert file_sha256(output) == meta["sha256"]
        if reset_noise_scale is not None and meta.get('reset_noise_scale')!=reset_noise_scale:
            raise ValueError('Existing bank has a different evaluation reset-noise protocol')
        return meta
    if count != 64 or pool_size < count or pool_size % 64:
        raise ValueError("Use exactly 64 cases and a candidate pool divisible by 64")
    base = make_env(env_id,reset_noise_scale)
    goals = np.asarray(base.possible_goals)
    starts = np.asarray(getattr(base, "possible_starts", [np.asarray(base.sys.init_q)[:2]]))
    wrapped = envs.training.wrap(base, episode_length=1000)
    reset = jax.jit(wrapped.reset)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(np.arange(pool_size, dtype=np.uint32))
    observations, positions, velocities = [], [], []
    for first in range(0, pool_size, 64):
        state = reset(keys[first:first+64])
        observations.append(np.asarray(state.obs))
        positions.append(np.asarray(state.pipeline_state.q))
        velocities.append(np.asarray(state.pipeline_state.qd))
    observations = np.concatenate(observations)
    positions, velocities = np.concatenate(positions), np.concatenate(velocities)
    goal_dim = 2 if env_id.startswith("ant_") else 3
    target_xy = observations[:, -goal_dim:][:, :2]
    start_ids = np.square(positions[:, None, :2] - starts[None, :, :2]).sum(axis=-1).argmin(axis=1)
    goal_ids = np.square(target_xy[:, None] - goals[None, :, :2]).sum(axis=-1).argmin(axis=1)
    groups = start_ids * len(goals) + goal_ids
    features = np.concatenate([positions, velocities], axis=-1)
    coordinates = np.concatenate([starts[start_ids, :2], goals[goal_ids, :2]], axis=-1)
    _,unique_indices=np.unique(features,axis=0,return_index=True)
    if len(unique_indices)<count:
        raise ValueError(f'Reset distribution produced only {len(unique_indices)} distinct states; cannot form a diverse 64-case panel')
    unique_indices=np.sort(unique_indices)
    indices = unique_indices[select_diverse(features[unique_indices], groups[unique_indices], coordinates[unique_indices], count)]
    assert len(np.unique(features[indices], axis=0)) == 64
    selected = (features[indices] - features.mean(axis=0)) / np.maximum(features.std(axis=0), 1e-6)
    distances = np.sqrt(np.square(selected[:, None] - selected[None]).sum(axis=-1))
    np.fill_diagonal(distances, np.inf)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, keys=np.asarray(keys)[indices], observation=observations[indices],
                        q=positions[indices], qd=velocities[indices], indices=indices,
                        start_ids=start_ids[indices], goal_ids=goal_ids[indices])
    group_counts = np.unique(groups[indices], return_counts=True)[1]
    meta = {"schema_version":1, "selection":"balanced_start_goal_then_greedy_maxmin_v1",
            "eval_env_id":env_id,"seed":seed,"num_envs":64,"episode_length":1000,
            "pool_size":pool_size,"sha256":file_sha256(output),"unique_reset_states":64,
            "reset_noise_scale":float(base._reset_noise_scale),
            "available_start_positions":len(starts),"available_goal_positions":len(goals),
            "observed_start_goal_pairs":int(len(np.unique(groups))),
            "selected_start_goal_pairs":int(len(group_counts)),
            "selected_unique_goals":int(len(np.unique(goal_ids[indices]))),
            "selected_unique_starts":int(len(np.unique(start_ids[indices]))),
            "cases_per_selected_pair_min":int(group_counts.min()),
            "cases_per_selected_pair_max":int(group_counts.max()),
            "minimum_standardized_reset_distance":float(distances.min()),
            "target_goals":observations[indices, -goal_dim:].tolist(),
            "start_xy":positions[indices, :2].tolist(),"policy_independent":True,
            "same_panel_for_all_methods_depths_and_evaluation_times":True}
    write_json(output.with_suffix(".json"), meta)
    return meta


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="experiments/study.json")
    args=parser.parse_args()
    config=json.loads((ROOT/args.config).read_text())
    config['evaluation']['bank_sha256']={}
    for env,spec in config["environments"].items():
        path=ROOT/config["evaluation"]["banks"][env]
        result=prepare(spec["eval_env_id"],path,config["evaluation"]["seed"],config["evaluation"]["pool_size"],
                       reset_noise_scale=config['evaluation']['reset_noise_scales'][env])
        config['evaluation']['bank_sha256'][env]=result['sha256']
        print(json.dumps({k:v for k,v in result.items() if k not in ("target_goals","start_xy")}),flush=True)
    write_json(ROOT/args.config,config)
