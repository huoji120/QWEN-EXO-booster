"""Owned training subprocess plus committed-pair retention and loss monitoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from mid_lora_checkpoint_retention import CheckpointRetention
from summarize_mid_lora_loss import summary
from mid_lora_capacity import validate_capacity, validate_capacity_gpu


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);args=parser.parse_args()
    root=Path(args.root).resolve();approval=json.loads((root/'gpu-approval.json').read_text())
    if approval.get('authorized') is not True or approval.get('training_authorized') is not True:
        raise PermissionError('Training not approved')
    argv=json.loads((root/'training-argv.json').read_text());training=root/'training'
    capacity=json.loads((root/'capacity-verified.json').read_text())
    training_args=validate_capacity(capacity, argv)
    if approval.get('approved_data_sha256') is not None:
        data_path=Path(training_args.data)
        with data_path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=approval['approved_data_sha256']:
                raise PermissionError('Training data differs from the explicitly approved dataset')
    initial_cursor=training_args.start_sample_index
    continuation=root/'training-continuation.json'
    prior_elapsed=json.loads(continuation.read_text()).get('prior_monitor_elapsed_seconds',0.) if continuation.exists() else 0.
    if (root/'stop-training.json').exists():raise RuntimeError('Training stop marker exists')
    validate_capacity_gpu(capacity, training_args.device)
    initial_step=training_args.initial_optimizer_steps
    retention=CheckpointRetention(training,approval.get('retention_initial_step',initial_step),
        approval.get('retention_keep_recent',10),approval.get('retention_milestone_every',100))
    child=subprocess.Popen(argv,stdin=subprocess.DEVNULL)
    trainer_start=(Path('/proc')/str(child.pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
    save(root/'trainer-identity.json',{'pid':child.pid,'start':trainer_start,'wrapper_pid':os.getpid()})
    def interrupted(sig,frame):raise KeyboardInterrupt('Training wrapper interrupted')
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
    failure=None
    started=time.monotonic()
    try:
        while True:
            if (root/'stop-training.json').exists():raise KeyboardInterrupt('User requested training pause')
            code=child.poll()
            kept=retention.tick()
            events=training/'events.jsonl'
            loss=summary(events) if events.exists() else {'updates':0}
            snapshot={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                'trainer_pid':child.pid,'trainer_start':trainer_start,'trainer_alive':code is None,
                'trainer_exit_code':code,'retention':kept,'loss':loss,
                'elapsed_seconds':prior_elapsed+time.monotonic()-started,
                'prior_completed_updates':initial_cursor,
                'total_dataset_updates':initial_cursor+loss['updates'],
                'free_disk_bytes':__import__('shutil').disk_usage(root).free}
            save(root/'monitor-latest.json',snapshot)
            with (root/'monitor-history.jsonl').open('a') as stream:
                stream.write(json.dumps(snapshot)+'\n')
            if snapshot['elapsed_seconds'] >= 28800 and not (root/'eight-hour-loss.json').exists():
                save(root/'eight-hour-loss.json',snapshot)
            if loss.get('invalid_loss_lines'):raise FloatingPointError('Nonfinite or malformed training loss')
            if code is not None:
                if code:raise RuntimeError('Trainer exited '+str(code))
                receipt=json.loads((training/'receipt.json').read_text())
                if receipt['status']!='completed':raise RuntimeError('Trainer did not complete')
                save(root/'completion-verified.json',{'passed':True,'retention':kept,'loss':loss})
                break
            time.sleep(30)
    except BaseException as error:
        failure=type(error).__name__+': '+str(error)
        raise
    finally:
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=90)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        if failure:save(root/'training-wrapper-error.json',{'error':failure})


if __name__=='__main__':main()
