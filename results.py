"""Load local training histories and export completed-run top-five scores."""
import argparse
import csv
import json
from pathlib import Path
import statistics

def collect(root):
    rows=[]
    for history in sorted(Path(root).rglob('metrics.jsonl')):
        run=history.parent
        if not (run/'complete.json').is_file() or not (run/'config.json').is_file():continue
        cfg=json.loads((run/'config.json').read_text());evaluations=[]
        for line in history.read_text().splitlines():
            d=json.loads(line)
            if 'eval/time_at_goal_1000' in d:evaluations.append(d)
        if len(evaluations)<5:continue
        best=sorted(evaluations,key=lambda d:(-d['eval/time_at_goal_1000'],d['epoch']))[:5]
        values=[d['eval/time_at_goal_1000'] for d in best]
        method='baseline' if cfg.get('goal_sampler')=='none' and not cfg.get('offline_discover_revision') else 'discover'
        if cfg.get('discover_revision')=='lbs_discover_v3' and (cfg.get('goal_sampler')=='discover' or cfg.get('offline_discover_revision')):method='lbs_discover'
        # Offline baseline configs may carry an unused default auxiliary revision.
        stage=next((p for p in run.parts if p.startswith(('online_','offline_'))),None)
        if stage:method=stage.split('_',1)[1]
        rows.append({'run':str(run),'task':cfg['env_id'],'mode':cfg['training_mode'],'method':method,
            'depth':cfg['actor_depth'],'seed':cfg['seed'],'evaluation_protocol':cfg['evaluation_protocol'],
            'evaluations':len(evaluations),'top5_mean':statistics.mean(values),'top5_std_ddof1':statistics.stdev(values),
            'top5_epochs':json.dumps([d['epoch'] for d in best]),'top5_values':json.dumps(values)})
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('runs/reproduction'));p.add_argument('--output',type=Path,default=Path('results/scores.csv'));a=p.parse_args()
    rows=collect(a.root)
    if not rows:raise SystemExit('No completed runs with at least five evaluations under the requested root')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({'completed_runs':len(rows),'output':str(a.output)}))

if __name__=='__main__':main()
