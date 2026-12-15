"""Benchmark progress ownership, bounded telemetry and wrapper tests; no inference."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from tools.benchmark_guard import BenchmarkGate
ROOT=Path(__file__).resolve().parents[1]

class ProgressTests(unittest.TestCase):
    def test_active_owner_and_idle_status(self):
        with tempfile.TemporaryDirectory() as directory:
            gate=BenchmarkGate(directory);handle=gate.acquire(exclusive=True)
            try:
                run=gate.describe('test')
                with patch.dict(os.environ,QWEN_BENCHMARK_RUN_ID=run),patch('os.getppid',return_value=os.getpid()):
                    self.assertTrue(gate.publish_progress('Round 2',1,3))
                self.assertEqual(gate.status()['progress'],dict(phase='Round 2',completed_rounds=1,total_rounds=3))
            finally:handle.close()
            self.assertFalse(gate.status()['running']);self.assertNotIn('progress',gate.status())
            with patch.dict(os.environ,QWEN_BENCHMARK_RUN_ID=run),patch('os.getppid',return_value=os.getpid()):
                self.assertFalse(gate.publish_progress('stale',2,3))

    def test_stale_run_and_nonowner_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            gate=BenchmarkGate(directory);handle=gate.acquire(exclusive=True)
            try:
                old=gate.describe('old');new=gate.describe('new')
                with patch.dict(os.environ,QWEN_BENCHMARK_RUN_ID=old),patch('os.getppid',return_value=os.getpid()):
                    self.assertFalse(gate.publish_progress('old',1,3))
                with patch.dict(os.environ,QWEN_BENCHMARK_RUN_ID=new),patch('os.getppid',return_value=-1):
                    self.assertFalse(gate.publish_progress('other process',1,3))
                self.assertNotIn('progress',gate.status())
                # A stale writer after its ownership check can write only its
                # old run's filename; the active run never reads that file.
                Path(directory,f'progress-{old}.json').write_text(json.dumps(dict(run_id=old,phase='late',completed_rounds=3,total_rounds=3)))
                self.assertNotIn('progress',gate.status())
            finally:handle.close()

    def test_malformed_partial_oversized_progress_does_not_break_status(self):
        with tempfile.TemporaryDirectory() as directory:
            gate=BenchmarkGate(directory);handle=gate.acquire(exclusive=True)
            try:
                run=gate.describe('test');p=Path(directory,f'progress-{run}.json')
                for payload in ('{','[]','x'*4097,json.dumps(dict(run_id=run,phase='wrong',completed_rounds=True,total_rounds=3)),json.dumps(dict(run_id=run,phase='wrong',completed_rounds=4,total_rounds=3))):
                    p.write_text(payload);self.assertTrue(gate.status()['running']);self.assertNotIn('progress',gate.status())
                with patch.dict(os.environ,QWEN_BENCHMARK_RUN_ID=run),patch('os.getppid',return_value=os.getpid()):
                    self.assertFalse(gate.publish_progress('bad',4,3))
                    self.assertTrue(gate.publish_progress('Recovered',1,3))
                self.assertEqual(gate.status()['progress']['phase'],'Recovered')
            finally:handle.close()

    def test_wrapper_passes_owner_token_to_direct_child(self):
        with tempfile.TemporaryDirectory() as directory:
            child='from tools.benchmark_guard import BenchmarkGate; import sys; assert BenchmarkGate(sys.argv[1]).publish_progress("Preflight",0,3)'
            proc=subprocess.run([sys.executable,str(ROOT/'tools/benchmark_guard.py'),'--state-dir',directory,'--name','fixture','--',sys.executable,'-c',child,directory],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertFalse(BenchmarkGate(directory).status()['running'])
if __name__=='__main__':unittest.main()
