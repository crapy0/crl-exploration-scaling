"""Timed diagnostic training chunks; never write a main-run completion marker."""
import json
import os
from pathlib import Path
import time
from experiments.runtime import write_json


def await_start(directory,ready,timeout=1800):
    directory=Path(directory)
    write_json(directory/f'{os.getpid()}.ready.json',ready)
    deadline=time.monotonic()+timeout
    while not (directory/'GO.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Benchmark start barrier timed out')
        time.sleep(.1)
    window=json.loads((directory/'GO.json').read_text())
    if window['stop_at_epoch']<=window['start_at_epoch'] or time.time()>=window['stop_at_epoch']:
        raise ValueError('Invalid or expired benchmark measurement window')
    while time.time()<window['start_at_epoch']:time.sleep(.01)
    return window


def run_timed_benchmark(args,output,training_epoch,initial_states,key,client):
    import jax
    import jax.numpy as jnp
    import numpy as np
    if client is None or args.benchmark_eval_interval_updates<1:
        raise ValueError('Benchmark requires resident fixed64 evaluation and an explicit main-job evaluation cadence')
    # Transfer ownership: the caller must not retain the original replay state,
    # which would artificially pin an extra full replay allocation during probes.
    buffer_state=initial_states.pop();env_state=initial_states.pop();training_state=initial_states.pop()
    output=Path(output);evaluations=0;chunks=0
    def evaluate(state,raw):
        nonlocal evaluations
        evaluations+=1
        metrics={f'training/{k}':float(np.asarray(jnp.mean(v))) for k,v in raw.items()}
        metrics.update({'training/envsteps':float(state.env_steps),'training/gradient_steps':float(state.gradient_steps),
                        'training/sps':0.,'training/updates_per_second':0.,'epoch':evaluations})
        client.submit(state.actor_state.params,metrics,evaluations)
    key,warmup_key=jax.random.split(key)
    training_state,env_state,buffer_state,metrics=training_epoch(training_state,env_state,buffer_state,warmup_key,1)
    jax.block_until_ready(training_state)
    evaluate(training_state,metrics);client.flush()
    initial_env=int(training_state.env_steps);initial_grad=int(training_state.gradient_steps)
    ready={'pid':os.getpid(),'output':str(output),'warmup_env_steps':initial_env,'warmup_gradient_steps':initial_grad,
           'warmup_excluded':True,'buffer_rows':args.max_replay_size,'min_replay_rows':args.min_replay_size,
           'jax_memory':jax.devices()[0].memory_stats()}
    window=await_start(args.benchmark_gate_dir,ready)
    next_evaluation=initial_grad+args.benchmark_eval_interval_updates
    with (output/'benchmark_progress.jsonl').open('w',buffering=1) as stream:
        while time.time()<window['stop_at_epoch']:
            client.check();key,chunk_key=jax.random.split(key);started=time.time()
            prior_env=int(training_state.env_steps);prior_grad=int(training_state.gradient_steps)
            training_state,env_state,buffer_state,metrics=training_epoch(training_state,env_state,buffer_state,chunk_key,1)
            jax.block_until_ready(training_state)
            chunks+=1;finished=time.time()
            stream.write(json.dumps({'started_at_epoch':started,'finished_at_epoch':finished,
                'env_steps':int(training_state.env_steps),'gradient_steps':int(training_state.gradient_steps),
                'env_steps_delta':int(training_state.env_steps)-prior_env,
                'gradient_steps_delta':int(training_state.gradient_steps)-prior_grad})+'\n')
            if int(training_state.gradient_steps)>=next_evaluation:
                evaluate(training_state,metrics)
                next_evaluation=int(training_state.gradient_steps)+args.benchmark_eval_interval_updates
    evaluate(training_state,metrics);client.close()
    write_json(output/'benchmark_complete.json',{'benchmark_only':True,'chunks':chunks,
        'initial_env_steps':initial_env,'initial_gradient_steps':initial_grad,
        'final_env_steps':int(training_state.env_steps),'final_gradient_steps':int(training_state.gradient_steps),
        'completed_evaluations':evaluations,'window':window,'main_run_completion_written':False})
