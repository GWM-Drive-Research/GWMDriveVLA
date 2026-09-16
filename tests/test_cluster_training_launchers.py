"""Execute cluster launchers with isolated Conda/torchrun command boundaries."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ACTIVATE = '/file_system/goosefsx/whu/users/qian.zhou/miniconda3/bin/activate'
CASES = [
    ('train_autovla_navsim.sh', 'sft', 'cwm-navsim-autovla', 'autovla/navsim_sft_train.yaml'),
    ('train_autovla_navsim.sh', 'grpo', 'cwm-navsim-autovla', 'autovla/navsim_grpo_train.yaml'),
    ('train_opendrivevla_nuscenes.sh', '', 'cwm-navsim-opendrivevla', 'opendrivevla/nuscenes_train.yaml'),
    ('train_drivemoe_bench2drive.sh', '1', 'cwmdrivevla-drivemoe', 'drivemoe/bench2drive_stage1_train.yaml'),
    ('train_drivemoe_bench2drive.sh', '2', 'cwmdrivevla-drivemoe', 'drivemoe/bench2drive_stage2_train.yaml'),
    ('train_unidrivevla_nuscenes.sh', '1', 'cwmdrivevla-unidrivevla', 'unidrivevla/nuscenes_stage1_2b.yaml'),
    ('train_unidrivevla_nuscenes.sh', '2', 'cwmdrivevla-unidrivevla', 'unidrivevla/nuscenes_stage2_2b.yaml'),
    ('train_unidrivevla_bench2drive.sh', '1', 'cwmdrivevla-unidrivevla-b2d', 'unidrivevla/bench2drive_stage1_2b.yaml'),
    ('train_unidrivevla_bench2drive.sh', '2', 'cwmdrivevla-unidrivevla-b2d', 'unidrivevla/bench2drive_stage2_2b.yaml'),
]


def shell_path(path):
    value = Path(path).resolve().as_posix()
    return '/' + value[0].lower() + value[2:] if os.name == 'nt' else value


class ClusterTrainingLaunchers(unittest.TestCase):
    def setUp(self):
        self.bash = os.environ.get('TEST_BASH') or shutil.which('bash')
        if not self.bash:
            self.skipTest('Bash is required for launcher execution')
        self.temp = tempfile.TemporaryDirectory(prefix='cwm-launch-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'tools').mkdir()
        (self.root / 'tools/train.py').touch()
        for _, _, _, config in CASES:
            path = self.root / 'cfgs' / config
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('RUN: {MODE: train}\nDATA: {SPLIT: train}\n')
        bin_dir = self.root / 'bin'
        bin_dir.mkdir()
        torchrun = bin_dir / 'torchrun'
        torchrun.write_text('#!/usr/bin/env bash\nprintf "ENV:%s\\n" "$TRAIN_TEST_CONDA"\nprintf "ARG:%s\\n" "$@"\nexit "${LAUNCH_EXIT:-0}"\n', encoding='utf-8')
        torchrun.chmod(0o755)
        self.activate = self.root / 'activate'
        self.activate.write_text(
            'conda() { export TRAIN_TEST_CONDA="$2"; return "${ACTIVATION_EXIT:-0}"; }\n'
            + f'export PATH="{shell_path(bin_dir)}:$PATH"\n', encoding='utf-8')

    def run_script(self, name, **extra):
        path = ROOT / 'scripts' / name
        self.assertTrue(path.is_file(), f'Missing cluster training launcher: {name}')
        script = self.root / name
        # Replace only the external Conda installation, not launcher behavior.
        script.write_text(path.read_text(encoding='utf-8').replace(
            'source ' + ACTIVATE, 'source "' + shell_path(self.activate) + '"'), encoding='utf-8')
        env = {k: v for k, v in os.environ.items() if not k.startswith(
            ('TRAIN_', 'MASTER_', 'WORLD_SIZE', 'RANK', 'GPU_NUM_', 'RUN_TAG', 'REPO', 'DRY_RUN'))}
        env.update(REPO=shell_path(self.root), GPU_NUM_PER_NODE='8', WORLD_SIZE='1', RANK='0', RUN_TAG='unit')
        env.update(extra)
        result = subprocess.run([self.bash, shell_path(script)], env=env,
                                cwd=self.root, text=True, capture_output=True, timeout=15)
        args = [line[4:] for line in result.stdout.splitlines() if line.startswith('ARG:')]
        return result, args

    def test_all_stages_use_the_correct_environment_and_full_config(self):
        for name, stage, environment, config in CASES:
            with self.subTest(script=name, stage=stage):
                result, args = self.run_script(name, TRAIN_STAGE=stage)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('ENV:' + environment, result.stdout)
                self.assertIn('--nproc_per_node=8', args)
                self.assertIn('--nnodes=1', args)
                self.assertIn('--node_rank=0', args)
                self.assertIn('--master_addr=localhost', args)
                self.assertIn('--master_port=26787', args)
                self.assertIn('tools/train.py', args)
                self.assertEqual(args[args.index('--config') + 1], 'cfgs/' + config)
                self.assertNotIn('--max-steps', args)
                self.assertNotIn('--epochs', args)
                for unsupported in ('--cfg_file', '--dist_mode', '--cover_old_exp', '--extra_tag'):
                    self.assertNotIn(unsupported, args)

    def test_multiple_nodes_forward_user_supplied_topology(self):
        result, args = self.run_script(CASES[0][0], WORLD_SIZE='3', RANK='2',
                                       MASTER_ADDR='192.0.2.10', MASTER_PORT='29512')
        self.assertEqual(result.returncode, 0, result.stderr)
        for value in ('--nnodes=3', '--node_rank=2', '--master_addr=192.0.2.10', '--master_port=29512'):
            self.assertIn(value, args)

    def test_overrides_with_spaces_are_single_arguments(self):
        local = self.root / 'local settings.yaml'
        local.touch()
        checkpoint = self.root / 'saved weights.pt'
        checkpoint.touch()
        output = shell_path(self.root / 'new run')
        result, args = self.run_script(CASES[0][0], TRAIN_LOCAL_CONFIG=shell_path(local),
            TRAIN_RESUME=shell_path(checkpoint), TRAIN_OUTPUT_DIR=output, TRAIN_EPOCHS='3')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(args.count('--config'), 2)
        self.assertIn(shell_path(local), args)
        self.assertEqual(args[args.index('--resume') + 1], shell_path(checkpoint))
        self.assertEqual(args[args.index('--output-dir') + 1], output)
        self.assertEqual(args[args.index('--epochs') + 1], '3')

    def test_opt_in_smoke_limit_and_dry_run(self):
        result, args = self.run_script(CASES[0][0], TRAIN_MAX_STEPS='2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(args[args.index('--max-steps') + 1], '2')
        result, args = self.run_script(CASES[0][0], DRY_RUN='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(args, [])
        self.assertIn('torchrun', result.stdout)

    def test_explicit_legacy_overrides_are_forwarded(self):
        for name in dict.fromkeys(case[0] for case in CASES):
            with self.subTest(script=name):
                result, args = self.run_script(name,
                    TRAIN_PYTHON=shell_path(self.root / 'bin/torchrun'),
                    TRAIN_SEED='123', TRAIN_CHECKPOINT_EVERY_STEPS='200')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(args[:2], ['-m', 'torch.distributed.run'])
                self.assertEqual(args[args.index('--seed') + 1], '123')
                self.assertEqual(args[args.index('--checkpoint-every-steps') + 1], '200')

    def test_invalid_launch_is_rejected_before_torchrun(self):
        variants = [dict(TRAIN_STAGE='bad'), dict(GPU_NUM_PER_NODE='0'), dict(WORLD_SIZE='0'),
            dict(WORLD_SIZE='2', RANK='2', MASTER_ADDR='192.0.2.10'),
            dict(WORLD_SIZE='2'), dict(WORLD_SIZE='2', MASTER_ADDR='192.0.2.10', RUN_TAG=''),
            dict(TRAIN_EPOCHS='0'), dict(TRAIN_MAX_STEPS='-1'),
            dict(TRAIN_EPOCHS='2', TRAIN_MAX_STEPS='100'),
            dict(TRAIN_LOCAL_CONFIG='/missing/config.yaml'), dict(TRAIN_RESUME='/missing/model.pt')]
        for extra in variants:
            with self.subTest(extra=extra):
                result, args = self.run_script(CASES[0][0], **extra)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(args, [])

    def test_activation_or_training_failure_is_propagated(self):
        result, args = self.run_script(CASES[0][0], ACTIVATION_EXIT='9')
        self.assertEqual(result.returncode, 9)
        self.assertEqual(args, [])
        result, args = self.run_script(CASES[0][0], LAUNCH_EXIT='7')
        self.assertEqual(result.returncode, 7)
        self.assertIn('tools/train.py', args)


if __name__ == '__main__':
    unittest.main()
