"""Select rare goals demonstrated by short trajectories from nearby reset states."""
import jax
import jax.numpy as jnp


def trajectory_goals(buffer, state, defaults, reset_states, key, args):
    def sample(_):
        kt, kh, ke, kr, kc, km = jax.random.split(key, 6)
        n = args.goal_candidates
        starts = jax.random.randint(kt, (n,), 0, state.insert_position - 1)
        offsets = jax.random.randint(kh, (n,), 1, args.goal_horizon + 1)
        ends = jnp.minimum(starts + offsets, state.insert_position - 1)
        env_ids = jax.random.randint(ke, (n,), 0, args.num_envs)
        source = buffer._unflatten_fn(state.data[starts, env_ids][None])
        target = buffer._unflatten_fn(state.data[ends, env_ids][None])
        source_states = source.observation[0, :, :args.obs_dim]
        goals = target.observation[0, :, args.goal_start_idx:args.goal_end_idx]
        valid = (ends > starts) & (source.extras["state_extras"]["seed"][0] == target.extras["state_extras"]["seed"][0])
        valid &= jnp.isfinite(goals).all(axis=-1) & jnp.isfinite(source_states).all(axis=-1)
        if "humanoid" in args.env_id:
            valid &= (goals[:, 2] >= 1) & (goals[:, 2] <= 2)
        else:
            valid &= (target.observation[0, :, 2] >= .2) & (target.observation[0, :, 2] <= 1)
        # Preserve the actual achieved 3D goal; no wall mask or forced Z plane.
        times = jax.random.randint(kr, (args.goal_reference_size,), 0, state.insert_position)
        ref_ids = jax.random.randint(jax.random.fold_in(kr, 1), (args.goal_reference_size,), 0, args.num_envs)
        reference = buffer._unflatten_fn(state.data[times, ref_ids][None]).observation[0]
        features = goals[:, :2]
        ref_features = reference[:, args.goal_start_idx:args.goal_start_idx + 2]
        scale = jnp.maximum(jnp.std(ref_features, axis=0), .05)
        distances = jnp.sum(((features[:, None] - ref_features[None]) / scale) ** 2, axis=-1)
        nearest, _ = jax.lax.top_k(-distances, args.goal_knn_k)
        novelty = jnp.clip(jnp.log(jnp.maximum(-nearest[:, -1], 1e-6)), -8, 8)
        state_scale = jnp.maximum(jnp.std(reference[:, :args.obs_dim], axis=0), .05)
        similarity = jnp.mean(((reset_states[:, None] - source_states[None]) / state_scale) ** 2, axis=-1)
        similarity = jnp.where(valid[None], similarity, jnp.inf)
        k = min(args.goal_neighbors, n)
        closest, _ = jax.lax.top_k(-similarity, k)
        eligible = valid[None] & (similarity <= -closest[:, -1:])
        logits = (novelty[None] - similarity) / args.goal_temperature
        logits = jnp.where(eligible, logits, -jnp.inf)
        available = eligible.any(axis=-1)
        logits = jnp.where(available[:, None], logits, jnp.zeros_like(logits))
        indices = jax.random.categorical(kc, logits, axis=-1)
        selected = goals[indices]
        use = jax.random.bernoulli(km, args.exploration_goal_fraction, (args.num_envs,)) & available
        return jnp.where(use[:, None], selected, defaults)
    return jax.lax.cond(state.insert_position >= args.min_replay_size, sample, lambda _: defaults, None)
