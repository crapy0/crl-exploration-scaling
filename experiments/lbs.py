"""Latent Bayesian surprise with an independent intrinsic-reward SAC collector.

Adapted from mazpie/lbs-exploration: KL(q(z|s,a,s') || p(z|s,a)),
variational reconstruction of frozen features. No intrinsic reward enters CRL.
"""
import flax
from flax import linen as nn
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import optax


class MLP(nn.Module):
    output: int
    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = nn.silu(nn.Dense(128)(x))
        return nn.Dense(self.output)(x)


class Dynamics(nn.Module):
    features: int
    latent: int = 16
    @nn.compact
    def __call__(self, s, a, following, key):
        prior = MLP(2*self.latent, name='prior')(jnp.concatenate([s, a], -1))
        posterior = MLP(2*self.latent, name='posterior')(jnp.concatenate([s, a, following], -1))
        pm, pl = jnp.split(prior, 2, -1)
        qm, ql = jnp.split(posterior, 2, -1)
        pl, ql = jnp.clip(pl, -5., 2.), jnp.clip(ql, -5., 2.)
        z = qm+jnp.exp(ql)*jax.random.normal(key, qm.shape)
        prediction = nn.Dense(self.features, name='decoder')(z)
        return pm, pl, qm, ql, prediction


class TwinQ(nn.Module):
    @nn.compact
    def __call__(self, s, a):
        inputs = jnp.concatenate([s, a], -1)
        return jnp.stack([MLP(1, name=f'q{i}')(inputs)[..., 0] for i in range(2)])


def gaussian_kl(qm, ql, pm, pl):
    return jnp.maximum(jnp.sum(pl-ql+.5*(jnp.exp(2*(ql-pl))+(qm-pm)**2*jnp.exp(-2*pl)-1.), -1), 0.)


@flax.struct.dataclass
class State:
    model: object
    actor: object
    critic: object
    target: object
    projection: object
    mean: object
    second: object
    count: object
    reward_second: object
    metrics: object


def initialize(key, obs_dim, action_dim):
    km, ka, kq, kp = jax.random.split(key, 4)
    features = min(64, obs_dim)
    s, a = jnp.zeros((1, obs_dim)), jnp.zeros((1, action_dim))
    model, actor, critic = Dynamics(features), MLP(2*action_dim), TwinQ()
    def state(module, params):
        return TrainState.create(apply_fn=module.apply, params=params,
                                 tx=optax.chain(optax.clip_by_global_norm(1.), optax.adam(3e-4)))
    m = state(model, model.init(km, s, a, s, km))
    pi = state(actor, actor.init(ka, s))
    q = state(critic, critic.init(kq, s, a))
    return State(m, pi, q, q.params,
                 jax.random.normal(kp, (obs_dim, features))/jnp.sqrt(float(obs_dim)),
                 jnp.zeros(obs_dim), jnp.ones(obs_dim), jnp.array(1.), jnp.array(1.), jnp.zeros(4))


def normalize(state, s):
    return jnp.clip((s-state.mean)/jnp.sqrt(jnp.maximum(state.second-state.mean**2, .01)), -10., 10.)


def policy(actor, params, s, key):
    mean, log_std = jnp.split(actor.apply_fn(params, s), 2, -1)
    log_std = jnp.clip(log_std, -5., 1.)
    noise = jax.random.normal(key, mean.shape)
    raw = mean+jnp.exp(log_std)*noise
    action = jnp.tanh(raw)
    # Stable tanh Jacobian, including both tails.
    correction = 2*(jnp.log(2.)-raw-jax.nn.softplus(-2*raw))
    logprob = jnp.sum(-.5*(noise**2+jnp.log(2*jnp.pi))-log_std-correction, -1)
    return action, logprob


def actions(state, observations, key):
    return policy(state.actor, state.actor.params, normalize(state, observations), key)[0]


def update(state, transitions, key, obs_dim):
    """Use real consecutive transitions only; never learn reset jumps as dynamics."""
    km, kn, ka = jax.random.split(key, 3)
    s = transitions.observation[:256, :obs_dim]
    following = transitions.extras['discover_next_state'][:256]
    a = transitions.action[:256]
    valid = transitions.extras['discover_same_episode'][:256]
    continuation = transitions.extras['discover_continuation'][:256]
    count = valid.sum()
    total = state.count+count
    mean = (state.mean*state.count+jnp.sum(valid[:, None]*s, 0))/total
    second = (state.second*state.count+jnp.sum(valid[:, None]*s*s, 0))/total
    state = state.replace(mean=mean, second=second, count=total)
    s, following = normalize(state, s), normalize(state, following)
    def average(x):
        return jnp.sum(valid*x)/jnp.maximum(count, 1.)
    target_features = jax.lax.stop_gradient(jnp.tanh(following@state.projection))
    def model_loss(params):
        pm, pl, qm, ql, pred = state.model.apply_fn(params, s, a, following, km)
        kl = gaussian_kl(qm, ql, pm, pl)
        reconstruction = .5*jnp.sum((pred-target_features)**2, -1)
        return average(kl+reconstruction), kl
    (model_loss_value, kl), grad = jax.value_and_grad(model_loss, has_aux=True)(state.model.params)
    model = state.model.apply_gradients(grads=grad)
    # Surprise is measured before fitting the transition, detached from policy gradients.
    rms = .99*state.reward_second+.01*average(kl**2)
    reward = jax.lax.stop_gradient(valid*jnp.clip(kl/jnp.sqrt(rms+1e-6), 0., 10.))
    next_action, next_logprob = policy(state.actor, state.actor.params, following, kn)
    target_q = state.critic.apply_fn(state.target, following, next_action).min(0)
    target = jax.lax.stop_gradient(reward+.99*continuation*(target_q-.1*next_logprob))
    def q_loss(params):
        values = state.critic.apply_fn(params, s, a)
        return sum(jnp.mean(optax.huber_loss(v, target)) for v in values)
    qvalue, qgrad = jax.value_and_grad(q_loss)(state.critic.params)
    critic = state.critic.apply_gradients(grads=qgrad)
    def actor_loss(params):
        action, logprob = policy(state.actor, params, s, ka)
        return jnp.mean(.1*logprob-state.critic.apply_fn(critic.params, s, action).min(0))
    avalue, agrad = jax.value_and_grad(actor_loss)(state.actor.params)
    actor = state.actor.apply_gradients(grads=agrad)
    return state.replace(model=model, actor=actor, critic=critic,
                         target=optax.incremental_update(critic.params, state.target, .005),
                         reward_second=rms, metrics=jnp.array([average(kl), model_loss_value, qvalue, avalue]))


def episode_probability(env_steps, horizon):
    # Early independent exploration, gradual handoff, nonzero late frontier discovery.
    phase = jnp.clip((env_steps/horizon-.05)/.15, 0., 1.)
    return .5-.4*phase


def checkpoint(state):
    result = {name: {'params': getattr(state, name).params, 'opt_state': getattr(state, name).opt_state,
                     'step': getattr(state, name).step} for name in ['model', 'actor', 'critic']}
    for name in ['target', 'projection', 'mean', 'second', 'count', 'reward_second', 'metrics']:
        result[name] = getattr(state, name)
    return jax.device_get(result)
