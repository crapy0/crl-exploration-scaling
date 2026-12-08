"""LBS exploration followed by directed DISCOVER; a versioned CRL adaptation."""
import dataclasses
import flax
import jax
import jax.numpy as jnp
from experiments import discover_stable as stable, lbs

SELECTION_METRICS = stable.SELECTION_METRICS
COLLECTION_METRICS = stable.COLLECTION_METRICS
choose_goals = stable.choose_goals
action_goal = stable.action_goal
update_history = stable.update_history
update_ensemble = stable.update_ensemble


@flax.struct.dataclass
class State(stable.DiscoverState):
    lbs: object
    coverage: object
    lbs_step_fraction: object


def initialize(key, obs_dim, action_dim, goal_dim, args):
    state = stable.initialize(key, obs_dim, action_dim, goal_dim, args)
    return State(**{field.name: getattr(state, field.name) for field in dataclasses.fields(state)},
                 lbs=lbs.initialize(jax.random.fold_in(key, 4096), obs_dim, action_dim),
                 coverage=jnp.zeros(128*128, bool), lbs_step_fraction=jnp.array(0.))


def flatten_with_next(config, transition, key):
    result = stable.flatten_with_next(config, transition, key)
    seeds = transition.extras['state_extras']['seed']
    return result._replace(extras={**result.extras, 'discover_same_episode': (seeds[:-1] == seeds[1:]).astype(jnp.float32)})


def record_coverage(state, observations):
    xy = observations[..., :2].reshape(-1, 2)
    cells = jnp.floor(xy/.5).astype(jnp.int32)
    valid = jnp.isfinite(xy).all(-1)&(cells >= 0).all(-1)&(cells < 128).all(-1)
    indices = jnp.clip(cells[:, 0], 0, 127)*128+jnp.clip(cells[:, 1], 0, 127)
    counts = jnp.bincount(indices, weights=valid.astype(jnp.int32), length=128*128)
    return state.replace(coverage=state.coverage|(counts > 0))
