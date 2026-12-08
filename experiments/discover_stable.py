"""Conservative DISCOVER-to-CRL revision; explicitly distinct from the paper and v1.

Preserve the CRL learner. Stabilize data collection with target-task rollouts,
independent candidate pools, nontrivial goals, and target-policy continuation.
Train only the auxiliary estimator with a separate 70/30 HER mixture.
"""
import flax
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import optax
from experiments import discover as legacy

REVISION='stable_v2'
SELECTION_METRICS=('candidate_valid_fraction','selected_goal_distance','selected_unique_fraction','requested_command_fraction')
COLLECTION_METRICS=('commanded_step_fraction','random_action_fraction','immediate_goal_hit_rate','postgoal_target_fraction')


@flax.struct.dataclass
class DiscoverState(legacy.DiscoverState):
    selection_stats: object
    collection_stats: object


def initialize(key,obs_dim,action_dim,goal_dim,args):
    base=legacy.initialize(key,obs_dim,action_dim,goal_dim,args)
    critic=TrainState.create(apply_fn=base.critic.apply_fn,params=base.critic.params,
        tx=optax.chain(optax.clip_by_global_norm(args.discover_grad_clip),optax.adam(args.discover_lr)))
    return DiscoverState(critic=critic,target_params=base.target_params,coefficients=base.coefficients,
        recent_success=base.recent_success,recent_valid=base.recent_valid,updates=base.updates,
        last_loss=base.last_loss,selection_stats=jnp.zeros(4),collection_stats=jnp.zeros(4))


update_history=legacy.update_history


def command_probability(env_steps,args):
    ramp=jnp.clip((env_steps-args.discover_warmup_steps)/max(args.discover_ramp_steps,1),0.,1.)
    return args.exploration_goal_fraction*ramp


def estimate_values(states,goals,actor,actor_params,state,args):
    """Bound forward-pass workspace independently of env count and candidate count."""
    shape=states.shape[:-1];states=states.reshape(-1,args.obs_dim);goals=goals.reshape(-1,goals.shape[-1])
    size=states.shape[0];chunk=args.discover_score_batch;pad=(-size)%chunk
    states=jnp.pad(states,((0,pad),(0,0))).reshape(-1,chunk,args.obs_dim)
    goals=jnp.pad(goals,((0,pad),(0,0))).reshape(-1,chunk,goals.shape[-1])
    def evaluate(_,data):
        source,commands=data
        means,_=actor.apply(actor_params,jnp.concatenate([source,commands],axis=-1))
        values=state.critic.apply_fn(state.target_params,source,jnp.tanh(means),commands)
        return None,jnp.clip(values,-1./(1.-args.gamma),0.)
    _,values=jax.lax.scan(evaluate,None,(states,goals))
    return values.transpose(1,0,2).reshape(args.discover_ensemble_size,-1)[:,:size].reshape(
        args.discover_ensemble_size,*shape)


def choose_goals(buffer,buffer_state,defaults,reset_states,actor,actor_params,state,key,args,env_steps):
    n=defaults.shape[0];c=args.discover_candidates_per_env
    probability=command_probability(env_steps,args)
    def sample(_):
        kt,ke,km=jax.random.split(key,3)
        # Independent pools prevent identical reset/target groups sharing one argmax.
        times=jax.random.randint(kt,(n,c),0,buffer_state.insert_position)
        envs=jax.random.randint(ke,(n,c),0,args.num_envs)
        observations=buffer._unflatten_fn(buffer_state.data[times,envs]).observation
        sources=observations[:,:,:args.obs_dim]
        goals=sources[:,:,args.goal_start_idx:args.goal_end_idx]
        initial=jnp.broadcast_to(reset_states[:,None],sources.shape)
        targets=jnp.broadcast_to(defaults[:,None],goals.shape)
        distance=jnp.linalg.norm(goals-reset_states[:,None,args.goal_start_idx:args.goal_end_idx],axis=-1)
        valid=jnp.isfinite(sources).all(axis=-1)&(distance>=args.discover_min_goal_distance)
        if 'humanoid' in args.env_id:valid&=(goals[:,:,2]>=1.)&(goals[:,:,2]<=2.)
        else:valid&=(sources[:,:,2]>=.2)&(sources[:,:,2]<=1.)
        scores=legacy.ucb_score(estimate_values(initial,goals,actor,actor_params,state,args),
            estimate_values(sources,targets,actor,actor_params,state,args),state.coefficients)
        indices=jnp.argmax(jnp.where(valid,scores,-jnp.inf),axis=-1)
        selected=goals[jnp.arange(n),indices]
        available=valid.any(axis=-1)&jax.random.bernoulli(km,probability,(n,))
        selected_distance=distance[jnp.arange(n),indices]
        same=jnp.all(selected[:,None]==selected[None,:],axis=-1)&available[:,None]&available[None,:]
        duplicates=(same&jnp.tril(jnp.ones((n,n),bool),k=-1)).any(axis=1)
        count=jnp.maximum(available.sum(),1)
        stats=jnp.array([valid.mean(),jnp.sum(jnp.where(available,selected_distance,0.))/count,
            jnp.sum(available&~duplicates)/count,available.mean()])
        return jnp.where(available[:,None],selected,defaults),available,stats
    return jax.lax.cond((buffer_state.insert_position>=args.min_replay_size)&(probability>0),
        sample,lambda _:(defaults,jnp.zeros(n,bool),jnp.zeros(4)),None)


def action_goal(defaults,commands,commanded,reached):
    """Return to the actual task after the exploratory subgoal, using the CRL policy."""
    return jnp.where((commanded&reached)[:,None],defaults,commands)


def uniform_future_indices(seeds,key):
    """Uniform strictly-future HER within each episode, without a quadratic mask."""
    length=seeds.shape[0];indices=jnp.arange(length)
    ends=jnp.concatenate([jnp.where(seeds[:-1]!=seeds[1:],indices[:-1],length-1),jnp.array([length-1])])
    ends=jax.lax.associative_scan(jnp.minimum,ends,reverse=True)
    first=jnp.minimum(indices[:-1]+1,ends[:-1])
    return jax.random.randint(key,(length-1,),first,ends[:-1]+1)


def flatten_with_next(buffer_config,transition,sample_key):
    result=legacy.flatten_with_next(buffer_config,transition,sample_key)
    _,obs_dim,start,end=buffer_config
    kf,km=jax.random.split(jax.random.fold_in(sample_key,20261120))
    future=uniform_future_indices(transition.extras['state_extras']['seed'],kf)
    hindsight=transition.observation[future,start:end]
    original=transition.observation[:-1,obs_dim:]
    use_original=jax.random.bernoulli(km,.3,(original.shape[0],))
    goals=jnp.where(use_original[:,None],original,hindsight)
    return result._replace(extras={**result.extras,'discover_goal':goals})


def td_targets(next_values,achieved,continuation,gamma,pairs):
    floor=-1./(1.-gamma)
    boot=jnp.min(jnp.clip(next_values,floor,0.)[pairs],axis=1)
    # A failed episode must not become cheaper than continuing toward a real goal.
    failed_or_truncated=jnp.where(continuation[None]>0,-1.+gamma*boot,floor)
    return jnp.where(achieved[None],0.,failed_or_truncated)


def update_ensemble(state,transitions,actor,actor_params,key,args):
    states=transitions.observation[:,:args.obs_dim]
    goals=transitions.extras['discover_goal'];following=transitions.extras['discover_next_state']
    means,_=actor.apply(actor_params,jnp.concatenate([following,goals],axis=-1))
    next_values=state.critic.apply_fn(state.target_params,following,jnp.tanh(means),goals)
    kp,km=jax.random.split(key)
    pairs=jax.vmap(lambda k:jax.random.choice(k,args.discover_ensemble_size,(2,),replace=False))(
        jax.random.split(kp,args.discover_ensemble_size))
    achieved=jnp.linalg.norm(states[:,args.goal_start_idx:args.goal_end_idx]-goals,axis=-1)<.5
    target=jax.lax.stop_gradient(td_targets(next_values,achieved,transitions.extras['discover_continuation'],args.gamma,pairs))
    mask=jax.random.bernoulli(km,.8,target.shape)
    def loss(params):
        predictions=state.critic.apply_fn(params,states,transitions.action,goals)
        values=optax.huber_loss(predictions,target,delta=1.)
        per_head=jnp.sum(mask*values,axis=1)/jnp.maximum(mask.sum(axis=1),1)
        return per_head.mean()
    value,grads=jax.value_and_grad(loss)(state.critic.params)
    critic=state.critic.apply_gradients(grads=grads)
    return state.replace(critic=critic,target_params=optax.incremental_update(critic.params,state.target_params,args.discover_tau),
        updates=state.updates+1,last_loss=value)
