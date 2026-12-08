"""Print or execute sequential CRL collection and frozen-data training commands."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['ant','humanoid'],required=True)
    p.add_argument('--methods',nargs='+',choices=['baseline','discover','lbs_discover'],default=['baseline','lbs_discover'])
    p.add_argument('--depths',nargs='+',type=int,choices=[4,8,16,32,64],default=[64,32,16,8,4])
    p.add_argument('--mode',choices=['online','offline','both'],default='both')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--run-root',type=Path,default=Path('runs/reproduction'))
    p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--track',action='store_true')
    p.add_argument('--wandb-entity',default='')
    p.add_argument('--wandb-project',default='crl-exploration-scaling')
    p.add_argument('--memory-fraction',type=float,default=.90)
    a=p.parse_args()
    if not 0<a.memory_fraction<=.90:p.error('--memory-fraction must be in (0, 0.90]')
    return a

def plan(a,method):
    template=json.loads((ROOT/'configs'/f'{a.task}_{method}.json').read_text())
    env=template['env_id'];dataset=a.run_root/'datasets'/method/env/f's{a.seed}'
    depths=sorted(set(a.depths),reverse=True)
    if a.mode=='both' and 64 not in depths:
        raise ValueError('--mode both requires depth64 to produce the frozen collector dataset')
    jobs=[]
    for mode in (['online','offline'] if a.mode=='both' else [a.mode]):
        for depth in depths:
            args=template.copy()
            args.update(seed=a.seed,training_mode=mode,actor_depth=depth,critic_depth=depth,
                output_dir=str(a.run_root/f'{mode}_{method}'/env/f'd{depth}'/f's{a.seed}'),
                track=a.track,wandb_entity=a.wandb_entity,wandb_project_name=a.wandb_project,
                wandb_group=f'{a.task}-{method}',resume=False)
            if mode=='online':
                args['dataset_export_path']=str(dataset) if depth==64 else ''
                if a.task=='humanoid' and method=='lbs_discover' and depth in [4,8]:
                    args.update(num_envs=1024,num_sgd_batches_per_training_step=1600)
            else:
                args.update(num_envs=256,num_sgd_batches_per_training_step=400,goal_sampler='none',
                    offline_buffer_path=str(dataset),offline_updates=1000000,
                    num_epochs=50 if a.task=='ant' and method=='discover' else 100,
                    offline_actor_objective='normalized_crl_bc',offline_bc_coeff=1.,disable_entropy=1,
                    fast_goal_sampling=False,dataset_export_path='')
                if method=='lbs_discover':args['offline_discover_revision']='lbs_discover_v3'
            jobs.append(args)
    return jobs

def command(args):
    result=[sys.executable,'train.py']
    for key,value in args.items():
        if isinstance(value,bool):result.append('--'+('' if value else 'no-')+key)
        else:result.extend(['--'+key,str(value)])
    return result

def protocol(a,template):
    env=template['env_id'];directory=a.run_root/'protocols';directory.mkdir(parents=True,exist_ok=True)
    if template['evaluation_protocol']=='upstream128':
        bank=directory/f'{env}_upstream128_s{a.seed}.json'
        value={'mode':'upstream128','eval_env_id':env,'seed':a.seed,'num_envs':128,
               'episode_length':1000,'reset_noise_scale':None,
               'epoch_key_stream':'split(PRNGKey(seed),7)[3]; sequential evaluator splits',
               'paired_across_depths_and_methods':True}
        encoded=json.dumps(value,indent=2)+'\n'
        if bank.exists() and bank.read_text()!=encoded:raise ValueError('Existing evaluation protocol differs')
        bank.write_text(encoded)
    else:
        bank=directory/f'{env}_fixed64_s{a.seed}.npz'
        code='from experiments.eval_bank import prepare; import sys; prepare(sys.argv[1],sys.argv[2],seed=int(sys.argv[3]),reset_noise_scale=float(sys.argv[4]))'
        subprocess.run([sys.executable,'-c',code,env,str(bank),str(a.seed),'.01' if a.task=='humanoid' else '.1'],
            cwd=ROOT,env=dict(os.environ,JAX_PLATFORMS='cpu'),check=True)
    return bank,hashlib.sha256(bank.read_bytes()).hexdigest()

def main():
    a=arguments();os.chdir(ROOT)
    os.environ.setdefault('MUJOCO_GL','egl')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    os.environ.setdefault('XLA_CLIENT_MEM_FRACTION',str(a.memory_fraction))
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
    os.environ.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
    for method in a.methods:
        jobs=plan(a,method)
        if not a.execute:
            for args in jobs:print(shlex.join(command(args)))
            continue
        pending=[args for args in jobs if not (Path(args['output_dir'])/'complete.json').exists()]
        if not pending:continue
        bank,digest=protocol(a,pending[0]);env=pending[0]['env_id'];mode=pending[0]['evaluation_protocol']
        from experiments.eval_runtime import start_services,stop_services
        cfg={'study':str(a.run_root.resolve()/'eval'/method),'common':{'actor_network_width':256,'video_every':10},
             'execution':{'gpu_id':os.environ.get('CUDA_VISIBLE_DEVICES','0')},
             'environments':{env:{'eval_env_id':env}},
             'evaluation':{'mode':mode if mode=='upstream128' else 'persistent_async',
                'banks':{env:str(bank)},'bank_sha256':{env:digest},'memory_fractions':{env:.04},
                'warmup_depths':sorted({j['actor_depth'] for j in pending})}}
        workers=start_services(cfg,sys.executable)
        try:
            for args in pending:
                output=Path(args['output_dir'])
                if args['training_mode']=='offline' and not (Path(args['offline_buffer_path'])/'metadata.json').is_file():
                    raise FileNotFoundError('Run the matching depth64 online collector before offline training')
                if output.exists():
                    if not a.resume:raise FileExistsError(f'{output}: use --resume to recover an interrupted run')
                    args['resume']=True
                args.update(eval_bank_path=str(bank),eval_bank_sha256=digest,
                    eval_service_dir=str(workers[env]['directory']))
                output.parent.mkdir(parents=True,exist_ok=True)
                with output.with_suffix('.log').open('a') as log:
                    subprocess.run(command(args),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        finally:stop_services(workers)

if __name__=='__main__':main()
