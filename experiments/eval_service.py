"""Resident GPU evaluator: preload a fixed 64-case bank before learners start."""
import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.runtime import file_sha256,write_json
from experiments.video import save_episode_video
from experiments.compat import install
install()
import jax
import jax.numpy as jnp
import numpy as np
from brax import envs
from evaluator import CrlEvaluator
from experiments.eval_bank import make_env
from train import Actor


@jax.jit
def advance_key(key, count):
    return jax.lax.fori_loop(0, count, lambda _, k: jax.random.split(k)[0], key)

def upstream_epoch_key(seed, epoch):
    """Key before the evaluator split, exactly matching upstream train.py's key stream."""
    if epoch < 1:
        raise ValueError('Evaluation epoch must be positive')
    key = jax.random.split(jax.random.PRNGKey(seed), 7)[3]
    return advance_key(key, epoch-1)


class ResidentEvaluator:
    def __init__(self, bank_path, expected_sha, depths, width=256, prewarm_video=False):
        self.bank_path=Path(bank_path)
        self.meta=json.loads(self.bank_path.with_suffix('.json').read_text())
        self.upstream = self.meta.get("mode") == "upstream128"
        self.num_envs = 128 if self.upstream else 64
        self.sha=file_sha256(self.bank_path)
        if expected_sha and self.sha!=expected_sha:
            raise ValueError('Evaluation bank SHA256 mismatch')
        bank=None if self.upstream else np.load(self.bank_path,allow_pickle=False)
        if bank is not None and len(bank['keys'])!=64:
            raise ValueError('Evaluation bank must contain exactly 64 reset keys')
        self.env=envs.training.wrap(make_env(self.meta['eval_env_id'],self.meta.get('reset_noise_scale')),episode_length=1000)
        self.env.step=jax.jit(self.env.step)
        self.width=width
        self.entries={}
        self.initial_state=None
        for depth in depths:
            actor=Actor(action_size=self.env.action_size,network_width=width,network_depth=depth,
                        skip_connections=0,use_relu=0)
            def step(params,environment,state,extra_fields=(),actor=actor):
                mean,_=actor.apply(params,state.obs)
                return environment.step(state,jnp.tanh(mean)),None
            evaluator=CrlEvaluator(step,self.env,self.num_envs,1000,jax.random.PRNGKey(0),fixed_reset_keys=None if self.upstream else jnp.asarray(bank['keys']))
            if self.upstream:
                pass
            elif self.initial_state is None:
                self.initial_state=evaluator.initial_state
                np.testing.assert_array_equal(np.asarray(self.initial_state.obs),bank['observation'])
                np.testing.assert_array_equal(np.asarray(self.initial_state.pipeline_state.q),bank['q'])
                np.testing.assert_array_equal(np.asarray(self.initial_state.pipeline_state.qd),bank['qd'])
            else:
                # All compiled policies share the exact same resident reset-state object.
                evaluator.initial_state=self.initial_state
            params=actor.init(jax.random.PRNGKey(0),np.ones((1,self.env.observation_size)))
            evaluator.run_evaluation(params,{})
            if prewarm_video:
                evaluator.run_evaluation(params,{},record_video=True)
            self.entries[depth]=(actor,evaluator)
            print('PREWARMED',self.meta['eval_env_id'],'depth',depth,flush=True)

    def evaluate(self,request):
        if request['bank_sha256']!=self.sha:
            raise ValueError('Request uses a different evaluation panel')
        if request['num_eval_envs']!=self.num_envs or request['episode_length']!=1000:
            raise ValueError('Evaluation protocol mismatch')
        if request['actor_network_width']!=self.width or request['actor_skip_connections']!=0 or request['use_relu']!=0:
            raise ValueError('Policy architecture differs from prewarmed evaluator')
        snapshot=Path(request['snapshot'])
        if file_sha256(snapshot)!=request['snapshot_sha256']:
            raise ValueError('Policy snapshot SHA256 mismatch')
        with snapshot.open('rb') as stream:params=pickle.load(stream)
        params=jax.tree_util.tree_map(jnp.asarray,params)
        _,evaluator=self.entries[request['actor_depth']]
        evaluator._eval_walltime=0.
        if self.upstream:
            evaluator._key = upstream_epoch_key(self.meta.get('seed', 0), request['epoch'])
        metrics=evaluator.run_evaluation(params,{},record_video=request.get('record_video',False))
        result={'metrics':{key:float(np.asarray(value)) for key,value in metrics.items()},
                'case_success_steps':evaluator.last_episode_success.tolist(),
                'case_episode_steps':evaluator.last_episode_steps.tolist()}
        if request.get('record_video'):
            path=Path(request['video_path'])
            video=save_episode_video(self.env.sys,evaluator.last_video_qpos,path,
                self.meta['eval_env_id'],self.env.dt,request['video_width'],request['video_height'])
            video.update(evaluation_count=request['epoch'],env_steps=request['env_steps'],
                gradient_steps=request['gradient_steps'],eval_env_id=self.meta['eval_env_id'],
                snapshot_sha256=request['snapshot_sha256'],bank_sha256=self.sha,
                sha256=file_sha256(path),source='same evaluation batch, first episode of env 0')
            write_json(path.with_suffix('.json'),video)
            result['video']=video
            print('SAVED VIDEO',path,flush=True)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',required=True)
    parser.add_argument('--bank-sha',required=True)
    parser.add_argument('--directory',required=True)
    parser.add_argument('--depths',nargs='+',type=int,default=[4,8,16,32,64])
    parser.add_argument('--width',type=int,default=256)
    parser.add_argument('--prewarm-video',action='store_true')
    args=parser.parse_args()
    directory=Path(args.directory);requests=directory/'requests';results=directory/'results'
    requests.mkdir(parents=True,exist_ok=True);results.mkdir(exist_ok=True)
    state={'pid':os.getpid(),'status':'preloading','bank_sha256':args.bank_sha,'num_envs':64,'started_at_epoch':time.time()}
    write_json(directory/'service.json',state)
    try:
        evaluator=ResidentEvaluator(args.bank,args.bank_sha,args.depths,args.width,args.prewarm_video)
        state.update(status='ready',preloaded_at_epoch=time.time(),depths=args.depths,num_envs=evaluator.num_envs,
                     eval_env_id=evaluator.meta['eval_env_id'],unique_reset_states=evaluator.meta.get('unique_reset_states'))
        write_json(directory/'service.json',state)
        print('READY',json.dumps(state),flush=True)
        while True:
            pending=sorted(requests.glob('*.json'),key=lambda p:p.stat().st_mtime_ns)
            if not pending:
                time.sleep(.1)
                continue
            for path in pending:
                request=json.loads(path.read_text());result_path=results/path.name
                if result_path.exists():
                    path.unlink();continue
                started=time.time()
                try:
                    evaluation=evaluator.evaluate(request)
                    result={'status':'complete','request_id':request['request_id'],**evaluation}
                except Exception as error:
                    result={'status':'failed','request_id':request['request_id'],'error':repr(error)}
                result.update(bank_sha256=args.bank_sha,snapshot_sha256=request['snapshot_sha256'],
                              evaluation_started_at_epoch=started,evaluation_finished_at_epoch=time.time(),
                              num_eval_envs=evaluator.num_envs,episode_length=1000,service_pid=os.getpid())
                write_json(result_path,result)
                path.unlink()
    except BaseException as error:
        state.update(status='failed',error=repr(error));write_json(directory/'service.json',state)
        raise


if __name__=='__main__':main()
