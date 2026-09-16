"""Default benchmark rendering must retain CARLA's Epic camera appearance."""
import ast
from collections.abc import Mapping
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
from typing import Any
import unittest

DEFAULT_ROOT=next(p for p in [Path(__file__).parent/'closed_patch',*Path(__file__).resolve().parents]
                  if (p/'cwmdrivevla/simulation/bench2drive/carla_process.py').is_file())
ROOT=Path(os.environ.get('BENCH2DRIVE_REPO_ROOT',str(DEFAULT_ROOT)))
SOURCE=ROOT/'cwmdrivevla/simulation/bench2drive'

def process_namespace():
    tree=ast.parse((SOURCE/'carla_process.py').read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    ns=dict(globals(),CARLA_PORTS_PER_WORKER=3)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future]+nodes,type_ignores=[])),
                 'carla_process.py','exec'),ns)
    return ns

class RenderQualityTests(unittest.TestCase):
    def test_command_default_is_epic(self):
        ns=process_namespace()
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/'CarlaUE4.sh').touch()
            self.assertIn('-quality-level=Epic',ns['build_carla_command'](root,rpc_port=30000))

    def test_low_remains_an_explicit_opt_in(self):
        ns=process_namespace()
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/'CarlaUE4.sh').touch()
            self.assertIn('-quality-level=Low',ns['build_carla_command'](root,rpc_port=30000,quality_level='Low'))

    def test_owned_process_default_is_epic(self):
        ns=process_namespace()
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/'CarlaUE4.sh').touch()
            process=ns['OwnedCarlaProcess'](carla_root=root,rpc_port=30000)
            self.assertIn('-quality-level=Epic',process.command)

    def test_worker_fallback_preserves_epic(self):
        tree=ast.parse((SOURCE/'runner.py').read_text(encoding='utf-8'))
        defaults=[n.args[1].value for n in ast.walk(tree) if isinstance(n,ast.Call)
                  and isinstance(n.func,ast.Attribute) and n.func.attr=='get'
                  and len(n.args)==2 and isinstance(n.args[0],ast.Constant)
                  and n.args[0].value=='QUALITY_LEVEL' and isinstance(n.args[1],ast.Constant)]
        self.assertEqual(defaults,['Epic'])

    def check_config(self,model):
        lines=(ROOT/f'cfgs/{model}/bench2drive_closed_loop.yaml').read_text().splitlines()
        self.assertEqual([line.strip() for line in lines if line.strip().startswith('QUALITY_LEVEL:')],
                         ['QUALITY_LEVEL: Epic'])

    def test_drivemoe_benchmark_default(self): self.check_config('drivemoe')
    def test_unidrivevla_benchmark_default(self): self.check_config('unidrivevla')

if __name__=='__main__': unittest.main()
