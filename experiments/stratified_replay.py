"""Retain ten contiguous trajectory windows spread across collection time."""
import numpy as np
import json
import jax
import jax.numpy as jnp
from experiments.runtime import write_json


class StratifiedReplay:
    def __init__(self, output, args, buffer_state, resume_epoch=None):
        self.path = output/'time_stratified_replay.npy'
        self.rows = args.episode_length
        if args.max_replay_size != 10*self.rows:
            raise ValueError('Time-stratified export requires ten episode-length windows')
        fractions = [0., .02, .05, .10, .20, .35, .50, .65, .80, 1.]
        self.epochs = [round(f*args.num_epochs) for f in fractions]
        if len(set(self.epochs)) != 10:
            raise ValueError('Epoch budget is too small for time-stratified export')
        train_envs = buffer_state.data.shape[1]
        export_envs = getattr(args, 'dataset_export_envs', 0) or train_envs
        if not 0 < export_envs <= train_envs:
            raise ValueError('Export environment count exceeds collector')
        self.env_indices = np.linspace(0, train_envs-1, export_envs, dtype=np.int32)
        shape = (args.max_replay_size, export_envs, buffer_state.data.shape[2])
        if resume_epoch is None:
            self.data = np.lib.format.open_memmap(self.path, mode='w+', dtype=np.float32, shape=shape)
            self.saved = []
            self.observe(0, buffer_state)
        else:
            metadata = json.loads(self.path.with_suffix('.json').read_text())
            if metadata['epochs'] != self.epochs or metadata['environment_indices'] != self.env_indices.tolist():
                raise ValueError('Retained-data schedule differs from the original collection run')
            self.data = np.lib.format.open_memmap(self.path, mode='r+')
            if self.data.shape != shape or self.data.dtype != np.float32:
                raise ValueError('Retained replay shape/dtype differs from the original run')
            self.saved = [epoch for epoch in metadata['saved'] if epoch <= resume_epoch]
            if self.saved != [epoch for epoch in self.epochs if epoch <= resume_epoch]:
                raise ValueError('Previously retained trajectory windows are incomplete')

    def observe(self, epoch, buffer_state):
        if epoch not in self.epochs:
            return
        stop = int(buffer_state.insert_position)
        if stop < self.rows:
            raise ValueError('Insufficient continuous history for a trajectory window')
        i = self.epochs.index(epoch)
        window = buffer_state.data[stop-self.rows:stop]
        window = jnp.take(window, self.env_indices, axis=1)
        self.data[i*self.rows:(i+1)*self.rows] = np.asarray(jax.device_get(window))
        self.data.flush()
        self.saved.append(epoch)
        write_json(self.path.with_suffix('.json'), {'epochs': self.epochs, 'saved': self.saved,
                   'rows_per_window': self.rows, 'environment_indices': self.env_indices.tolist(),
                   'selection': 'last contiguous window at fixed training fractions; policy-independent environment subset'})

    def finish(self):
        if self.saved != self.epochs:
            raise RuntimeError('Incomplete time-stratified dataset')
        self.data.flush()
        return self.data
