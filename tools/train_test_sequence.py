"""Run explicit full-train experiments and then evaluate each newly saved weight."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def write_state(path, state):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(path)


def run_stage(command, repo, env, log_path, timeout):
    with log_path.open('x') as log:
        process = subprocess.Popen(command, cwd=repo, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({'command': command, 'pid': process.pid, 'log': str(log_path)}), flush=True)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return 124


def run_plan(plan, repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    specs = plan['models']
    names = [s['name'] for s in specs]
    if not names or len(names) != len(set(names)):
        raise ValueError('Plan needs distinct model names')
    for spec in specs:
        if not spec['name'].replace('_', '').isalnum():
            raise ValueError('Invalid model name')
        for field in ['train_script', 'test_script']:
            path = (repo / spec[field]).resolve()
            if not path.is_relative_to(repo / 'scripts') or not path.is_file():
                raise ValueError('Plan scripts must exist below repository scripts/')
        for field in ['epochs', 'gpus', 'timeout_seconds']:
            if not isinstance(spec[field], int) or spec[field] <= 0:
                raise ValueError(f'{field} must be a positive integer')
    output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'running', 'started': time.time(), 'models': []}
    status_path = output / 'status.json'
    write_state(status_path, state)
    for index, spec in enumerate(specs):
        folder = output / spec['name']
        folder.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith(('TRAIN_', 'TEST_'))}
        env.update(DRY_RUN='0', GPU_NUM_PER_NODE=str(spec['gpus']), MASTER_PORT=str(26940 + index),
                   TRAIN_PYTHON=spec['python'], TRAIN_LOCAL_CONFIG=spec['train_config'],
                   TRAIN_OUTPUT_DIR=str(folder / 'train'), TRAIN_EPOCHS=str(spec['epochs']),
                   TRAIN_CHECKPOINT_EVERY_STEPS=str(spec.get('checkpoint_every_steps', 500)), TRAIN_SEED='42')
        record = {'name': spec['name'], 'status': 'training', 'stages': [], 'started': time.time()}
        state['models'].append(record)
        write_state(status_path, state)
        for stage, script in [('train', spec['train_script']), ('test', spec['test_script'])]:
            if stage == 'test':
                env.update(TEST_PYTHON=spec['python'], TEST_LOCAL_CONFIG=spec['test_config'],
                           TEST_EXTRA_PYTHONPATH=spec.get('test_pythonpath', ''),
                           TEST_CHECKPOINT=str(folder / 'train/checkpoint.pt'),
                           TEST_OUTPUT_DIR=str(folder / 'test'))
            item = {'stage': stage, 'status': 'running', 'started': time.time()}
            record['status'] = 'training' if stage == 'train' else 'testing'
            record['stages'].append(item)
            write_state(status_path, state)
            try:
                code = run_stage(['bash', str(repo / script)], repo, env,
                                 folder / (stage + '.console.log'), spec['timeout_seconds'])
            except Exception as exc:
                item.update(status='failed', error=f'{type(exc).__name__}: {exc}', ended=time.time())
                record.update(status='failed', ended=time.time())
                state.update(status='failed', ended=time.time())
                write_state(status_path, state)
                # Cleanup failure could leave a child alive; do not launch the next model.
                return state
            manifest_path = folder / stage / 'run_manifest.json'
            try:
                manifest = json.loads(manifest_path.read_text())
            except (OSError, ValueError):
                manifest = {}
            passed = code == 0 and manifest.get('status') == 'completed'
            if stage == 'train':
                passed = passed and (folder / 'train/checkpoint.pt').is_file()
            item.update(status='passed' if passed else 'failed', exit_code=code, ended=time.time())
            write_state(status_path, state)
            if not passed:
                record['status'] = 'failed'
                break
        else:
            record['status'] = 'completed'
        record['ended'] = time.time()
        write_state(status_path, state)
    state.update(status='completed' if all(r['status'] == 'completed' for r in state['models']) else 'failed',
                 ended=time.time())
    write_state(status_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    result = run_plan(json.loads(args.plan.read_text()), Path(__file__).resolve().parents[1], args.output_dir)
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
