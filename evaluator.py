# Project adaptation of Scaling CRL; see NOTICE for attribution and changes.
import jax
import time
import numpy as np
import jax.numpy as jnp
import flax.linen as nn

from brax import envs
from envs.ant import Ant
from typing import NamedTuple
from collections import namedtuple
from experiments.video import first_episode

def generate_unroll(actor_step, training_state, env, env_state, unroll_length, extra_fields=()):
  """Collect trajectories of given unroll_length."""

  @jax.jit
  def f(carry, unused_t):
    state = carry
    nstate, transition = actor_step(training_state, env, state, extra_fields=extra_fields)
    return nstate, transition

  final_state, data = jax.lax.scan(f, env_state, (), length=unroll_length)
  return final_state, data

class CrlEvaluator():

    def __init__(self, actor_step, eval_env, num_eval_envs, episode_length, key, fixed_reset_keys=None):

      self._key = key
      self._eval_walltime = 0.

      eval_env = envs.training.EvalWrapper(eval_env)
      self.initial_state = None if fixed_reset_keys is None else jax.jit(eval_env.reset)(fixed_reset_keys)

      def generate_eval_unroll(training_state, key, initial_state):
        reset_keys = jax.random.split(key, num_eval_envs)
        eval_first_state = eval_env.reset(reset_keys) if initial_state is None else initial_state
        return generate_unroll(
            actor_step,
            training_state,
            eval_env,
            eval_first_state,
            unroll_length=episode_length)[0]

      def generate_eval_with_video(training_state, key, initial_state):
        reset_keys = jax.random.split(key, num_eval_envs)
        first = eval_env.reset(reset_keys) if initial_state is None else initial_state

        def step(state, _):
          pipeline = state.pipeline_state
          pose = pipeline.qpos[0] if hasattr(pipeline, "qpos") else pipeline.q[0]
          active = state.info["eval_metrics"].active_episodes[0]
          next_state, _ = actor_step(training_state, eval_env, state, extra_fields=())
          return next_state, (pose, active)

        final, (poses, active) = jax.lax.scan(step, first, None, length=episode_length)
        return final, poses, active

      self._generate_eval_unroll = jax.jit(generate_eval_unroll)
      self._generate_eval_with_video = jax.jit(generate_eval_with_video)
      self.last_video_qpos = None
      self.last_episode_success = None
      self.last_episode_steps = None
      self._steps_per_unroll = episode_length * num_eval_envs
      self._episode_length = episode_length

    def run_evaluation(self, training_state, training_metrics, aggregate_episodes = True, record_video=False):
      """Run one epoch of evaluation."""
      if self.initial_state is None:
        self._key, unroll_key = jax.random.split(self._key)
      else:
        unroll_key = self._key

      t = time.time()
      self.last_video_qpos = None
      if record_video:
        eval_state, poses, active = self._generate_eval_with_video(training_state, unroll_key, self.initial_state)
        self.last_video_qpos = first_episode(poses, active)
      else:
        eval_state = self._generate_eval_unroll(training_state, unroll_key, self.initial_state)
      eval_metrics = eval_state.info["eval_metrics"]
      eval_metrics.active_episodes.block_until_ready()
      self.last_episode_steps=np.asarray(eval_metrics.episode_steps)
      self.last_episode_success=(np.asarray(eval_metrics.episode_metrics['success'])
                                 if 'success' in eval_metrics.episode_metrics else None)
      epoch_eval_time = time.time() - t
      metrics = {}
      aggregating_fns = [
          (np.mean, ""),
          # (np.std, "_std"),
          # (np.max, "_max"),
          # (np.min, "_min"),
      ]

      print("Available keys in episode_metrics:", eval_metrics.episode_metrics.keys())
      for (fn, suffix) in aggregating_fns:
          metrics.update(
              {
                  f"eval/episode_{name}{suffix}": (
                      fn(eval_metrics.episode_metrics[name]) if aggregate_episodes else eval_metrics.episode_metrics[name]
                  )
                  for name in ['reward', 'success', 'success_easy', 'success_hard', 'dist', 'distance_from_origin']
                  if name in eval_metrics.episode_metrics #THIS WAS ADDED BY ME (for arm tasks, may not be)
              }
          )

      # We check in how many env there was at least one step where there was success
      if "success" in eval_metrics.episode_metrics:
          metrics["eval/episode_success_any"] = np.mean(
              eval_metrics.episode_metrics["success"] > 0.0
          )
          time_at_goal = np.mean(eval_metrics.episode_metrics["success"])
          metrics["eval/time_at_goal"] = time_at_goal
          metrics["eval/time_at_goal_fraction"] = time_at_goal / self._episode_length
          if self._episode_length == 1000:
              # Early termination leaves the rest of the fixed horizon at zero.
              metrics["eval/time_at_goal_1000"] = time_at_goal

      metrics["eval/avg_episode_length"] = np.mean(eval_metrics.episode_steps)
      metrics["eval/epoch_eval_time"] = epoch_eval_time
      metrics["eval/sps"] = self._steps_per_unroll / epoch_eval_time
      self._eval_walltime = self._eval_walltime + epoch_eval_time
      metrics = {"eval/walltime": self._eval_walltime, **training_metrics, **metrics}

      return metrics
