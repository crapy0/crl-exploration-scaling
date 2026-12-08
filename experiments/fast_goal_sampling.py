"""Linear-space sampling of the original CRL finite geometric future distribution.

The previous categorical implementation materializes a T by T matrix per
environment. Inverse-CDF sampling keeps its gamma**offset weights and tiny
same-state mass, with a different (still seeded) realization of random draws.
"""
import jax
import jax.numpy as jnp


def episode_ends(seeds):
    """Episode IDs form consecutive, non-reappearing runs in this collector's slices."""
    indices=jnp.arange(seeds.shape[0]);last=seeds.shape[0]-1
    boundaries=jnp.concatenate([jnp.where(seeds[:-1]!=seeds[1:],indices[:-1],last),jnp.array([last])])
    return jax.lax.associative_scan(jnp.minimum,boundaries,reverse=True)


def offsets_from_uniform(uniform,length,gamma,epsilon=1e-5):
    """Weights are epsilon at offset zero and gamma**k for 1 <= k <= length."""
    if gamma==1.:
        normalizer=length.astype(jnp.float32)
    elif 0.<gamma<1.:
        tail=-jnp.expm1(length*jnp.log(gamma))
        normalizer=gamma*tail/(1.-gamma)
    else:raise ValueError('Fast geometric goals require 0 < gamma <= 1')
    self_probability=epsilon/(normalizer+epsilon)
    conditional=jnp.clip((uniform-self_probability)/jnp.maximum(1.-self_probability,1e-7),0.,1.-1e-7)
    if gamma==1.:
        offset=1+jnp.floor(conditional*length).astype(jnp.int32)
    else:
        offset=jnp.ceil(jnp.log1p(-conditional*tail)/jnp.log(gamma)).astype(jnp.int32)
    offset=jnp.clip(offset,1,jnp.maximum(length,1))
    return jnp.where((length==0)|(uniform<self_probability),0,offset)


def geometric_indices(seeds,key,gamma):
    current=jnp.arange(seeds.shape[0]-1)
    remaining=episode_ends(seeds)[:-1]-current
    uniform=jax.random.uniform(key,current.shape)
    return current+offsets_from_uniform(uniform,remaining,gamma)


def flatten_with_next(buffer_config,transition,sample_key):
    """Keep the original CRL fields and stable-v2 auxiliary HER distribution."""
    from experiments.discover_stable import uniform_future_indices
    gamma,obs_dim,start,end=buffer_config
    seeds=transition.extras['state_extras']['seed']
    future=geometric_indices(seeds,sample_key,gamma)
    future_obs=transition.observation[future];states=transition.observation[:-1,:obs_dim]
    extras={'policy_extras':{},'state_extras':{
        'truncation':jnp.squeeze(transition.extras['state_extras']['truncation'][:-1]),
        'seed':jnp.squeeze(seeds[:-1])},'state':states,'future_state':future_obs[:,:obs_dim],
        'future_action':transition.action[future],
        'discover_next_state':transition.observation[1:,:obs_dim],
        'discover_continuation':transition.discount[:-1]*(seeds[:-1]==seeds[1:])}
    kf,km=jax.random.split(jax.random.fold_in(sample_key,20261120))
    uniform_future=uniform_future_indices(seeds,kf)
    original=transition.observation[:-1,obs_dim:]
    hindsight=transition.observation[uniform_future,start:end]
    use_original=jax.random.bernoulli(km,.3,(original.shape[0],))
    extras['discover_goal']=jnp.where(use_original[:,None],original,hindsight)
    return transition._replace(observation=jnp.squeeze(jnp.concatenate([states,future_obs[:,start:end]],axis=1)),
        action=jnp.squeeze(transition.action[:-1]),reward=jnp.squeeze(transition.reward[:-1]),
        discount=jnp.squeeze(transition.discount[:-1]),extras=extras)
