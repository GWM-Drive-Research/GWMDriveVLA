"""Portable regression tests for worker failures and synchronous world setup."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

DEFAULT_REPO=next(p for p in [Path(__file__).parent/'closed_patch',*Path(__file__).resolve().parents]
                  if (p/'cwmdrivevla/simulation/bench2drive/runner.py').is_file())
ROOT=Path(os.environ.get('BENCH2DRIVE_SOURCE_ROOT',str(DEFAULT_REPO/'cwmdrivevla/simulation/bench2drive')))

def extract(file,names,namespace):
    tree=ast.parse((ROOT/file).read_text(encoding='utf-8'))
    nodes=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in names]
    assert {node.name for node in nodes}==set(names), 'missing lifecycle helper'
    compiled=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+nodes,type_ignores=[])
    exec(compile(ast.fix_missing_locations(compiled),str(file),'exec'),namespace)

class Process:
    def __init__(self,name,code): self.name=name; self.exitcode=code; self.joins=[]
    def join(self,timeout=None): self.joins.append(timeout)

class LifecycleTests(unittest.TestCase):
    def join_helper(self):
        ns={'time':SimpleNamespace(monotonic=lambda:0,sleep=lambda seconds:None)}
        extract('runner.py',['_join_worker_processes'],ns)
        return ns

    def test_later_native_abort_is_not_hidden_behind_first_running_worker(self):
        ns=self.join_helper(); first=Process('worker-0',None); failed=Process('worker-7',-6)
        with self.assertRaisesRegex(RuntimeError,'worker-7.*-6'):
            ns['_join_worker_processes']([first,failed],timeout_seconds=1)
        self.assertFalse(first.joins)

    def test_completed_workers_are_reaped(self):
        ns=self.join_helper(); processes=[Process('worker-0',0),Process('worker-1',0)]
        ns['_join_worker_processes'](processes,timeout_seconds=1)
        self.assertTrue(all(p.joins==[0] for p in processes))

    def test_running_worker_has_bounded_wait(self):
        ns=self.join_helper(); ticks=iter([0,2])
        ns['time'].monotonic=lambda:next(ticks)
        with self.assertRaises(TimeoutError):
            ns['_join_worker_processes']([Process('worker-0',None)],timeout_seconds=1)

    def test_run_uses_failure_aware_join(self):
        tree=ast.parse((ROOT/'runner.py').read_text(encoding='utf-8'))
        run=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='run')
        calls=[node.func.id for node in ast.walk(run) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name)]
        self.assertIn('_join_worker_processes',calls)

    def test_initial_world_is_synchronous_before_traffic_manager_and_town_load(self):
        events=[]
        world=SimpleNamespace(apply_settings=lambda setting:events.append(('world_settings',setting)))
        tm=SimpleNamespace(set_synchronous_mode=lambda mode:events.append(('tm_sync',mode)),set_hybrid_physics_mode=lambda mode:events.append(('tm_hybrid',mode)))
        client=SimpleNamespace(get_world=lambda:world,get_trafficmanager=lambda port:(events.append(('tm_create',port)) or tm))
        carla=SimpleNamespace(WorldSettings=lambda **kwargs:kwargs)
        ns={}; extract('runtime/leaderboard.py',['_world_settings','_initialize_traffic_manager'],ns)
        self.assertIs(ns['_initialize_traffic_manager'](client,carla,1234),tm)
        self.assertEqual([event[0] for event in events],['world_settings','tm_create','tm_sync','tm_hybrid'])
        self.assertTrue(events[0][1]['synchronous_mode'])
        self.assertEqual(events[0][1]['fixed_delta_seconds'],0.05)

    def test_route_executor_uses_initialization_helper(self):
        tree=ast.parse((ROOT/'runtime/leaderboard.py').read_text(encoding='utf-8'))
        run=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='run_routes')
        calls=[node.func.id for node in ast.walk(run) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name)]
        self.assertIn('_initialize_traffic_manager',calls)

if __name__=='__main__': unittest.main()
