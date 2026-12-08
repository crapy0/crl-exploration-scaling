"""Recover existing runs without replacing their identity or historical records."""
from datetime import datetime
import json
import os
from pathlib import Path
import pickle
import shutil
import time

from experiments.runtime import file_sha256, write_json


def history(output):
    path = Path(output) / 'metrics.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def remote_next_step(run, api):
    # Some servers return 0 from Run.step immediately after resume, even though
    # their history already contains hundreds of rows. Query persisted history.
    saved = api.run(f'{run.entity}/{run.project}/{run.id}')
    last = saved.lastHistoryStep
    return 0 if last is None else int(last)+1


def plan(args, backup=True):
    output = Path(args.output_dir)
    config = json.loads((output / 'config.json').read_text())
    # Resume switches are runtime controls; every existing experiment setting stays fixed.
    for key, value in config.items():
        if key not in ('resume', 'resume_checkpoint_every') and hasattr(args, key):
            actual = getattr(args, key)
            if actual != value and key not in ('obs_dim', 'goal_start_idx', 'goal_end_idx'):
                raise ValueError(f'Resume configuration mismatch: {key}: {actual!r} != {value!r}')
    if (output / 'complete.json').exists():
        raise ValueError('This run is already complete')
    identity = json.loads((output / 'wandb.json').read_text()) if args.track else None
    if identity and (identity['id'] != args.wandb_run_id or identity['project'] != args.wandb_project_name
                     or (args.wandb_entity and identity['entity'] != args.wandb_entity)):
        raise ValueError('W&B resume identity differs from the saved run')
    rows = history(output)
    logged_epoch = max((int(row['epoch']) for row in rows), default=0)
    latest = output / 'resume_latest.json'
    if latest.exists():
        source = json.loads(latest.read_text())
        checkpoint = output / source['file']
        if file_sha256(checkpoint) != source['sha256']:
            raise ValueError('Full recovery checkpoint checksum mismatch')
        result = dict(source, kind='full_state', checkpoint=str(checkpoint))
    else:
        counter = 'training/gradient_steps' if args.training_mode == 'offline' else 'training/envsteps'
        available = []
        for row in rows:
            step = int(row[counter])
            checkpoint = output / f'step_{step}.pkl'
            auxiliary = output / f'discover_step_{step}.pkl'
            if checkpoint.exists() and (args.goal_sampler != 'discover' or auxiliary.exists()):
                available.append((int(row['epoch']), step, row))
        if not available:
            raise ValueError('No matching saved learner/auxiliary checkpoint is available')
        epoch, step, row = max(available)
        result = {'kind': 'legacy_warm_start', 'epoch': epoch, 'counter': step,
                  'checkpoint': str(output / f'step_{step}.pkl'), 'training_metrics': row,
                  'optimizer_reset': True, 'environment_reset': args.training_mode == 'online',
                  'online_fifo_refilled': args.training_mode == 'online',
                  'coverage_diagnostic_reset': args.goal_sampler == 'discover' and args.discover_revision == 'lbs_discover_v3'}
        if args.goal_sampler == 'discover':
            result['auxiliary'] = str(output / f'discover_step_{step}.pkl')
        if args.goal_sampler == 'discover' and args.discover_revision == 'lbs_discover_v3':
            lbs_path = output / 'lbs_latest.pkl'
            if not lbs_path.exists() or lbs_path.stat().st_mtime_ns < Path(result['checkpoint']).stat().st_mtime_ns:
                raise ValueError('The latest LBS state does not match the last policy save')
            result['lbs'] = str(lbs_path)
    result.update(logged_through_epoch=logged_epoch, created_at_epoch=time.time(), wandb=identity)
    if backup:
        session = output / 'recovery_attempts' / datetime.now().strftime('%Y%m%dT%H%M%S_%f')
        session.mkdir(parents=True)
        for name in ['config.json', 'provenance.json', 'wandb.json', 'metrics.jsonl',
                     'training_intervals.jsonl', 'time_stratified_replay.json', 'resume_latest.json']:
            if (output / name).exists():
                shutil.copy2(output / name, session / name)
        result['session_directory'] = str(session)
        result['source_hashes'] = {name: file_sha256(result[name]) for name in ['checkpoint', 'auxiliary', 'lbs'] if name in result}
        write_json(session / 'recovery.json', result)
    return result


def restore_legacy(training_state, source):
    import jax
    import jax.numpy as jnp
    def load(path):
        with Path(path).open('rb') as stream:
            return jax.tree_util.tree_map(jnp.asarray, pickle.load(stream))
    alpha, actor, critic = load(source['checkpoint'])
    row = source['training_metrics']
    steps = int(row['training/gradient_steps'])
    state = training_state.replace(
        env_steps=jnp.asarray(row['training/envsteps'], training_state.env_steps.dtype),
        gradient_steps=jnp.asarray(steps, training_state.gradient_steps.dtype),
        actor_state=training_state.actor_state.replace(params=actor, step=steps),
        critic_state=training_state.critic_state.replace(params=critic, step=steps),
        alpha_state=training_state.alpha_state.replace(params=alpha, step=steps))
    if 'auxiliary' in source:
        data = load(source['auxiliary'])
        auxiliary = state.discover_state
        auxiliary = auxiliary.replace(critic=auxiliary.critic.replace(params=data['critic_params'],
            opt_state=data['optimizer_state'], step=data['updates']),
            **{key: data[key] for key in ['target_params', 'coefficients', 'recent_success', 'recent_valid',
                                         'updates', 'selection_stats', 'collection_stats']})
        if 'lbs' in source:
            saved = load(source['lbs'])
            fields = {key: getattr(auxiliary.lbs, key).replace(**saved[key]) for key in ['model', 'actor', 'critic']}
            fields.update({key: value for key, value in saved.items() if key not in fields})
            auxiliary = auxiliary.replace(lbs=auxiliary.lbs.replace(**fields))
        state = state.replace(discover_state=auxiliary)
    return state


def save_full(output, training_state, env_state, buffer_state, key, epoch, walltime, mode, refill_debt=0):
    import flax.serialization as serialization
    import jax
    output = Path(output)
    name = f'resume_epoch_{epoch:04d}.pkl'
    destination = output / name
    temporary = destination.with_suffix('.pkl.tmp')
    buffer = serialization.to_state_dict(buffer_state)
    if mode == 'offline':
        buffer.pop('data')  # The frozen dataset is loaded and verified by the ordinary loader.
    payload = {'training_state': serialization.to_state_dict(training_state),
               'env_state': serialization.to_state_dict(env_state), 'buffer_state': buffer,
               'key': key, 'epoch': epoch, 'walltime': walltime, 'mode': mode, 'refill_debt': refill_debt}
    with temporary.open('wb') as stream:
        pickle.dump(jax.device_get(payload), stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(destination)
    descriptor = {'file': name, 'epoch': epoch, 'sha256': file_sha256(destination),
                  'bytes': destination.stat().st_size, 'created_at_epoch': time.time()}
    write_json(output / 'resume_latest.json', descriptor)
    with (output / 'resume_latest.json').open('rb') as stream:
        os.fsync(stream.fileno())
    directory = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    for obsolete in sorted(output.glob('resume_epoch_*.pkl'))[:-2]:
        obsolete.unlink()
    print(f'Saved full recovery checkpoint at epoch {epoch}: {destination}', flush=True)


def restore_full(source, training_state, env_state, buffer_state):
    import flax.serialization as serialization
    import jax
    import jax.numpy as jnp
    with Path(source['checkpoint']).open('rb') as stream:
        saved = pickle.load(stream)
    training_state = serialization.from_state_dict(training_state, saved['training_state'])
    env_state = serialization.from_state_dict(env_state, saved['env_state'])
    buffer = saved['buffer_state']
    if saved['mode'] == 'offline':
        buffer = {**buffer, 'data': buffer_state.data}
    buffer_state = serialization.from_state_dict(buffer_state, buffer)
    states = jax.tree_util.tree_map(jnp.asarray, (training_state, env_state, buffer_state, saved['key']))
    return (*states, saved['walltime'], saved.get('refill_debt', 0))
