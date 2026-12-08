"""Start and supervise resident evaluation workers before any learner process."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from experiments.runtime import file_sha256,write_json

ROOT=Path(__file__).resolve().parents[1]


def start_services(config,python):
    if config.get('evaluation',{}).get('mode') not in ('persistent_async','upstream128'):return {}
    workers={}
    try:
        for env in config['environments']:
            bank=ROOT/config['evaluation']['banks'][env]
            sha=file_sha256(bank)
            if sha!=config['evaluation']['bank_sha256'][env]:raise ValueError('Fixed evaluation bank changed')
            meta=json.loads(bank.with_suffix('.json').read_text())
            if meta['eval_env_id']!=config['environments'][env]['eval_env_id'] or (meta.get('mode')!='upstream128' and meta['unique_reset_states']!=64):
                raise ValueError('Evaluation task or distinct-case count does not match the study')
            directory=ROOT/'runs'/config['study']/'evaluation'/env
            directory.mkdir(parents=True,exist_ok=True)
            variables=dict(os.environ,XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='8',MUJOCO_GL='egl',
                PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=str(config['execution'].get('gpu_id','0')),
                XLA_CLIENT_MEM_FRACTION=str(config['evaluation']['memory_fractions'][env]),
                JAX_COMPILATION_CACHE_DIR=str(ROOT/'.jax_cache'),JAX_ENABLE_COMPILATION_CACHE='true')
            variables.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
            command=[python,'experiments/eval_service.py','--bank',str(bank),'--bank-sha',sha,
                     '--directory',str(directory),'--depths',*[str(d) for d in config.get('evaluation',{}).get('warmup_depths',[4,8,16,32,64])],
                     '--width',str(config['common']['actor_network_width'])]
            if config['common'].get('video_every',0)>0:
                command.append('--prewarm-video')
            with (directory/'service.log').open('a') as log:
                log.write(f'\nEVALUATOR START {time.time()}\n'); log.flush()
                process=subprocess.Popen(command,cwd=ROOT,env=variables,stdin=subprocess.DEVNULL,
                                         stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            workers[env]={'process':process,'directory':directory,'bank_sha256':sha}
        deadline=time.monotonic()+1800
        for env,worker in workers.items():
            while True:
                if worker['process'].poll() is not None:
                    raise RuntimeError(f'Evaluation preload failed for {env}; inspect {worker["directory"]}/service.log')
                path=worker['directory']/'service.json'
                if path.exists():
                    state=json.loads(path.read_text())
                    if state['pid']==worker['process'].pid and state['status']=='ready':
                        if state['bank_sha256']!=worker['bank_sha256']:raise ValueError('Evaluation worker panel mismatch')
                        worker['ready']=state
                        break
                if time.monotonic()>deadline:raise TimeoutError('Evaluation preload deadline exceeded')
                time.sleep(.5)
        return workers
    except BaseException:
        stop_services(workers)
        raise


def stop_services(workers):
    for worker in workers.values():
        process=worker['process']
        if process.poll() is None:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    for worker in workers.values():
        process=worker['process']
        try:process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.wait()
        state_path=worker['directory']/'service.json'
        if state_path.exists():
            state=json.loads(state_path.read_text())
            state.update(status='stopped',stopped_at_epoch=time.time(),returncode=process.returncode)
            write_json(state_path,state)
