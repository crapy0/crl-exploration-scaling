"""DISCOVER goal selection adapted to a CRL learner.

Reference: LeanderDiazBone/discover, 52c14285, TD3 UCB/simple settings.
The CRL actor and InfoNCE critics are unchanged. A separate, fixed-capacity
six-critic TD ensemble evaluates the current CRL policy for goal selection.
This is an adaptation, not a reproduction of the paper's TD3 backbone.
"""
import flax
from flax.training.train_state import TrainState
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax


class ValueEnsemble(nn.Module):
    size: int = 6
    width: int = 256

    @nn.compact
    def __call__(self, states, actions, goals):
        inputs = jnp.concatenate([states, actions, goals], axis=-1)
        values = []
        for member in range(self.size):
            x = inputs
            for layer in range(2):
                x = nn.relu(nn.Dense(self.width, name=f"q{member}_h{layer}")(x))
            values.append(-nn.softplus(nn.Dense(1, name=f"q{member}_out")(x))[..., 0])
        return jnp.stack(values)


@flax.struct.dataclass
class DiscoverState:
    critic: TrainState
    target_params: object
    coefficients: object
    recent_success: object
    recent_valid: object
    updates: object
    last_loss: object


def initialize(key, obs_dim, action_dim, goal_dim, args):
    network = ValueEnsemble(args.discover_ensemble_size, args.discover_width)
    params = network.init(key, jnp.zeros((1, obs_dim)), jnp.zeros((1, action_dim)), jnp.zeros((1, goal_dim)))
    critic = TrainState.create(apply_fn=network.apply, params=params, tx=optax.adam(args.discover_lr))
    return DiscoverState(critic, params, jnp.array([0., 1., 1., 0.]),
                         jnp.zeros(args.discover_lookback), jnp.zeros(args.discover_lookback, bool),
                         jnp.array(0, jnp.int32), jnp.array(0.))


def ucb_score(initial_values, relevance_values, coefficients):
    """Member axis first; official implementation keeps relevance std at zero."""
    a, r, u, v = coefficients
    return (a * initial_values.mean(axis=0) + r * relevance_values.mean(axis=0)
            + u * initial_values.std(axis=0) + v * relevance_values.std(axis=0))


def adapt_coefficients(coefficients, achievement_rate, adaptation_rate=25.):
    """Official simple rule: low success favors achievability, high favors direction."""
    delta = (achievement_rate > .7).astype(jnp.float32) - (achievement_rate < .3).astype(jnp.float32)
    relevance = jnp.clip(coefficients[1] + .5 / adaptation_rate * delta, 0., 1.)
    return coefficients.at[0].set(1. - relevance).at[1].set(relevance)


def update_history(state, successes, completed, args):
    """Keep the latest real completed episodes, including asynchronous resets."""
    values = jnp.concatenate([state.recent_success, successes.reshape(-1)])
    valid = jnp.concatenate([state.recent_valid, completed.reshape(-1)])
    indices = jnp.where(valid, jnp.arange(valid.size), -1)
    latest, _ = jax.lax.top_k(indices, args.discover_lookback)
    # Store chronological order so the next append has the same semantics.
    latest = latest[::-1]
    recent_valid = latest >= 0
    recent = jnp.where(recent_valid, values[jnp.maximum(latest, 0)], 0.)
    count = recent_valid.sum()
    achievement_rate = recent.sum() / jnp.maximum(count, 1)
    coefficients = jax.lax.cond(
        completed.any() & (count >= args.discover_adaptation_warmup),
        lambda c: adapt_coefficients(c, achievement_rate, args.discover_adaptation_rate),
        lambda c: c, state.coefficients)
    return state.replace(coefficients=coefficients, recent_success=recent, recent_valid=recent_valid)


def choose_goals(buffer, buffer_state, defaults, reset_states, actor, actor_params, state, key, args):
    """Use actual full achieved observations for the relevance source states."""
    def sample(_):
        kt, ke, km = jax.random.split(key, 3)
        times = jax.random.randint(kt, (args.goal_candidates,), 0, buffer_state.insert_position)
        envs = jax.random.randint(ke, (args.goal_candidates,), 0, args.num_envs)
        observations = buffer._unflatten_fn(buffer_state.data[times, envs][None]).observation[0]
        sources = observations[:, :args.obs_dim]
        goals = sources[:, args.goal_start_idx:args.goal_end_idx]
        valid = jnp.isfinite(sources).all(axis=-1)
        if "humanoid" in args.env_id:
            valid &= (goals[:, 2] >= 1) & (goals[:, 2] <= 2)
        else:
            valid &= (sources[:, 2] >= .2) & (sources[:, 2] <= 1)
        n, c = defaults.shape[0], goals.shape[0]
        initial_states = jnp.broadcast_to(reset_states[:, None], (n, c, args.obs_dim))
        candidate_goals = jnp.broadcast_to(goals[None], (n, c, goals.shape[-1]))
        relevance_states = jnp.broadcast_to(sources[None], (n, c, args.obs_dim))
        targets = jnp.broadcast_to(defaults[:, None], candidate_goals.shape)

        def values(states, commands):
            states = states.reshape(-1, args.obs_dim)
            commands = commands.reshape(-1, commands.shape[-1])
            # Inference only; no gradients from curriculum scores to the CRL actor.
            means, _ = actor.apply(actor_params, jnp.concatenate([states, commands], axis=-1))
            q = state.critic.apply_fn(state.target_params, states, jnp.tanh(means), commands)
            return q.reshape(args.discover_ensemble_size, n, c)

        scores = ucb_score(values(initial_states, candidate_goals), values(relevance_states, targets), state.coefficients)
        scores = jnp.where(valid[None], scores, -jnp.inf)
        indices = jnp.argmax(scores, axis=-1)
        available = jnp.broadcast_to(valid.any(), (n,)) & jax.random.bernoulli(km, args.exploration_goal_fraction, (n,))
        return jnp.where(available[:, None], goals[indices], defaults), available

    return jax.lax.cond(buffer_state.insert_position >= args.min_replay_size, sample,
                        lambda _: (defaults, jnp.zeros(defaults.shape[0], bool)), None)


def flatten_with_next(buffer_config, transition, sample_key):
    """Preserve CRL relabeling and add consecutive states only for the auxiliary TD loss."""
    from buffer import TrajectoryUniformSamplingQueue
    _, obs_dim, _, _ = buffer_config
    result = TrajectoryUniformSamplingQueue.flatten_crl_fn(buffer_config, transition, sample_key)
    seeds = transition.extras["state_extras"]["seed"]
    continuation = transition.discount[:-1] * (seeds[:-1] == seeds[1:])
    extras = {**result.extras, "discover_next_state": transition.observation[1:, :obs_dim],
              "discover_continuation": continuation}
    return result._replace(extras=extras)


def td_targets(next_values, achieved, continuation, gamma, pairs):
    """An achieved goal is absorbing; reset boundaries never bootstrap."""
    boot = jnp.min(next_values[pairs], axis=1)
    return jnp.where(achieved[None], 0., -1. + gamma * continuation[None] * boot)


def update_ensemble(state, transitions, actor, actor_params, key, args):
    states = transitions.observation[:, :args.obs_dim]
    goals = transitions.observation[:, args.obs_dim:]
    following = transitions.extras["discover_next_state"]
    means, _ = actor.apply(actor_params, jnp.concatenate([following, goals], axis=-1))
    next_values = state.critic.apply_fn(state.target_params, following, jnp.tanh(means), goals)
    kp, km = jax.random.split(key)
    # Independent target pairs and bootstrap masks provide diversity beyond initialization.
    pairs = jax.vmap(lambda k: jax.random.choice(k, args.discover_ensemble_size, (2,), replace=False))(
        jax.random.split(kp, args.discover_ensemble_size))
    achieved = jnp.linalg.norm(states[:, args.goal_start_idx:args.goal_end_idx] - goals, axis=-1) < .5
    target = jax.lax.stop_gradient(td_targets(next_values, achieved,
        transitions.extras["discover_continuation"], args.gamma, pairs))
    mask = jax.random.bernoulli(km, .8, target.shape)

    def loss(params):
        predictions = state.critic.apply_fn(params, states, transitions.action, goals)
        per_head = jnp.sum(mask * jnp.square(predictions - target), axis=1) / jnp.maximum(mask.sum(axis=1), 1)
        return .5 * per_head.mean()

    value, grads = jax.value_and_grad(loss)(state.critic.params)
    critic = state.critic.apply_gradients(grads=grads)
    target_params = optax.incremental_update(critic.params, state.target_params, args.discover_tau)
    return state.replace(critic=critic, target_params=target_params, updates=state.updates + 1, last_loss=value)
