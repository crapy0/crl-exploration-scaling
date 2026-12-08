"""Submit immutable policy snapshots; log matching results while training continues."""
import json
import os
from pathlib import Path
import pickle
import queue
import threading
import time
import uuid
import numpy as np
from experiments.runtime import file_sha256,write_json
from experiments.video import video_due


class AsyncEvaluation:
    def __init__(self,args,output,consume,timeout=600):
        self.args=args;self.output=Path(output);self.consume=consume;self.timeout=timeout
        self.directory=Path(args.eval_service_dir)
        self.pending=queue.Queue(maxsize=2)
        self.error=None;self.submitted=0;self.completed=0
        self._check_service()
        self.worker=threading.Thread(target=self._run,name='fixed-evaluation-logger',daemon=True)
        self.worker.start()

    def _check_service(self):
        state=json.loads((self.directory/'service.json').read_text())
        if state['status']!='ready' or state['bank_sha256']!=self.args.eval_bank_sha256:
            raise RuntimeError('Fixed evaluation service is not ready for this panel')
        os.kill(state['pid'],0)

    def check(self):
        if self.error is not None:raise RuntimeError('Asynchronous evaluation failed') from self.error
        self._check_service()

    def submit(self,params,metrics,epoch):
        import jax
        self.check()
        request_id=f"{self.args.wandb_run_id or self.output.name}-{epoch:04d}-{uuid.uuid4().hex[:8]}"
        snapshots=self.output/'evaluation_snapshots';snapshots.mkdir(exist_ok=True)
        snapshot=snapshots/f'{request_id}.pkl';temp=snapshot.with_suffix('.tmp')
        with temp.open('wb') as stream:pickle.dump(jax.device_get(params),stream)
        temp.replace(snapshot)
        request={'request_id':request_id,'snapshot':str(snapshot.resolve()),'snapshot_sha256':file_sha256(snapshot),
                 'bank_sha256':self.args.eval_bank_sha256,'num_eval_envs':getattr(self.args,'num_eval_envs',64),'episode_length':1000,
                 'actor_depth':self.args.actor_depth,'actor_network_width':self.args.actor_network_width,
                 'actor_skip_connections':self.args.actor_skip_connections,'use_relu':self.args.use_relu,
                 'epoch':epoch,'submitted_at_epoch':time.time()}
        request['record_video']=video_due(epoch,getattr(self.args,'video_every',0))
        if request['record_video']:
            request.update(video_path=str((self.output/'videos'/f'eval_{epoch:04d}.mp4').resolve()),
                           video_width=self.args.video_width,video_height=self.args.video_height,
                           env_steps=float(np.asarray(metrics['training/envsteps'])),
                           gradient_steps=float(np.asarray(metrics['training/gradient_steps'])))
        host_metrics={key:float(np.asarray(value)) for key,value in metrics.items()}
        while True:
            self.check()
            try:self.pending.put((request,host_metrics),timeout=.2);break
            except queue.Full:continue
        write_json(self.directory/'requests'/f'{request_id}.json',request)
        self.submitted+=1

    def _run(self):
        try:
            while True:
                item=self.pending.get()
                if item is None:
                    self.pending.task_done();return
                request,training_metrics=item
                result_path=self.directory/'results'/f"{request['request_id']}.json"
                deadline=time.monotonic()+self.timeout
                while not result_path.exists():
                    self._check_service()
                    if time.monotonic()>deadline:raise TimeoutError('Evaluation result deadline exceeded')
                    time.sleep(.1)
                result=json.loads(result_path.read_text())
                if result['status']!='complete':raise RuntimeError(result.get('error','Evaluation failed'))
                if (result['snapshot_sha256']!=request['snapshot_sha256'] or
                    result['bank_sha256']!=self.args.eval_bank_sha256 or result['request_id']!=request['request_id']):
                    raise RuntimeError('Evaluation result does not match submitted policy and fixed panel')
                combined={**training_metrics,**result['metrics']}
                if request.get('record_video'):
                    video=result.get('video')
                    if (not video or video['path']!=request['video_path'] or
                        video['evaluation_count']!=request['epoch'] or
                        video['snapshot_sha256']!=request['snapshot_sha256'] or
                        video['bank_sha256']!=self.args.eval_bank_sha256 or
                        video['evaluation_env_index']!=0 or not 0<video['frames']<=1000 or
                        file_sha256(video['path'])!=video['sha256']):
                        raise RuntimeError('Evaluation video does not match the requested snapshot and fixed case')
                    self.consume(combined,request['epoch'],video=video)
                else:
                    self.consume(combined,request['epoch'])
                write_json(self.output/'evaluation_results'/f"epoch_{request['epoch']:04d}.json",result)
                Path(request['snapshot']).unlink()
                self.completed+=1
                self.pending.task_done()
        except BaseException as error:self.error=error

    def flush(self):
        while self.completed<self.submitted:
            self.check();time.sleep(.1)
        self.check()

    def close(self):
        self.flush();self.pending.put(None);self.worker.join(timeout=10)
        if self.worker.is_alive():raise RuntimeError('Evaluation logging thread did not stop')
