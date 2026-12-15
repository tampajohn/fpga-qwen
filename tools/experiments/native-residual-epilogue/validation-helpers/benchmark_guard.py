"""Run CPU benchmarks with a browser-visible, process-owned exclusion lock.

Use this wrapper from the serving checkout even when the command runs in a
different worktree: python tools/benchmark_guard.py --name 'Run name' -- COMMAND
The child inherits the lock: a wrapper crash cannot unlock a still-running job.
The OS releases it when its last owner exits; stale metadata never blocks chat.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import secrets
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkGate:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else ROOT / 'build/benchmark-status'

    def acquire(self, exclusive=False):
        self.directory.mkdir(parents=True, exist_ok=True)
        handle = (self.directory / 'activity.lock').open('a+')
        try:
            fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        return handle

    def status(self):
        handle = self.acquire()
        try:
            metadata = json.loads((self.directory / 'run.json').read_text())
            if not isinstance(metadata, dict):
                metadata = {}
        except (OSError, ValueError):
            metadata = {}
        if handle is not None:
            handle.close()
            last_run = {key: metadata.get(key) for key in ('name', 'started_at', 'finished_at', 'exit_code')}
            return dict(running=False, last_run=last_run if metadata.get('started_at') else None)
        result = dict(running=True, name=str(metadata.get('name', 'CPU benchmark')),
                      started_at=metadata.get('started_at'))
        progress = self.read_progress(metadata.get('run_id'))
        if progress is not None:
            result['progress'] = progress
        return result

    @staticmethod
    def valid_run_id(value):
        return isinstance(value, str) and len(value) == 32 and all(c in '0123456789abcdef' for c in value)

    def read_progress(self, run_id):
        if not self.valid_run_id(run_id):
            return None
        try:
            with (self.directory / f'progress-{run_id}.json').open() as stream:
                raw = stream.read(4097)
            if len(raw) > 4096:
                return None
            row = json.loads(raw)
            if not isinstance(row, dict) or row.get('run_id') != run_id:
                return None
            phase, completed, total = row.get('phase'), row.get('completed_rounds'), row.get('total_rounds')
            if (not isinstance(phase, str) or not phase.strip() or len(phase) > 120
                    or type(completed) is not int or type(total) is not int
                    or not 0 <= completed <= total <= 10000 or total == 0):
                return None
            return dict(phase=phase, completed_rounds=completed, total_rounds=total)
        except (OSError, ValueError, TypeError):
            return None

    def publish_progress(self, phase, completed_rounds, total_rounds):
        # Best-effort UI telemetry never changes benchmark acceptance or timings.
        # Separate per-run files prevent a stale writer racing a new run from
        # replacing that new run's progress, even after ownership is checked.
        run_id = os.environ.get('QWEN_BENCHMARK_RUN_ID')
        if not self.valid_run_id(run_id):
            return False
        if (not isinstance(phase, str) or not phase.strip() or len(phase) > 120
                or type(completed_rounds) is not int or type(total_rounds) is not int
                or not 0 <= completed_rounds <= total_rounds <= 10000 or total_rounds == 0):
            return False
        temporary = self.directory / f'progress-{run_id}.{os.getpid()}.tmp'
        try:
            metadata = json.loads((self.directory / 'run.json').read_text())
            if (metadata.get('run_id') != run_id or metadata.get('pid') != os.getppid()
                    or metadata.get('finished_at')):
                return False
            access = self.acquire()
            if access is not None:
                access.close()
                return False
            temporary.write_text(json.dumps(dict(run_id=run_id, phase=phase,
                completed_rounds=completed_rounds, total_rounds=total_rounds)) + '\n')
            temporary.replace(self.directory / f'progress-{run_id}.json')
            return True
        except (OSError, ValueError, TypeError, AttributeError):
            return False
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def describe(self, name):
        run_id = secrets.token_hex(16)
        temporary = self.directory / f'run.{os.getpid()}.tmp'
        temporary.write_text(json.dumps(dict(name=name, pid=os.getpid(), run_id=run_id,
                                             started_at=datetime.now(timezone.utc).isoformat())) + '\n')
        temporary.replace(self.directory / 'run.json')
        return run_id

    def finish(self, exit_code):
        metadata = json.loads((self.directory / 'run.json').read_text())
        metadata.update(finished_at=datetime.now(timezone.utc).isoformat(), exit_code=exit_code)
        temporary = self.directory / f'run.{os.getpid()}.tmp'
        temporary.write_text(json.dumps(metadata) + '\n')
        temporary.replace(self.directory / 'run.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--state-dir', type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not args.name.strip() or len(args.name) > 200:
        parser.error('Provide a short run name and a command after --')
    gate = BenchmarkGate(args.state_dir)
    handle = gate.acquire(exclusive=True)
    if handle is None:
        parser.exit(2, 'Chat or another benchmark is running; wait for it to finish.\n')
    process = None
    exit_code = 1
    described = False
    try:
        run_id = gate.describe(args.name)
        described = True
        environment = dict(os.environ, QWEN_BENCHMARK_RUN_ID=run_id)
        process = subprocess.Popen(command, pass_fds=(handle.fileno(),), start_new_session=True, env=environment)
        exit_code = process.wait()
        return exit_code
    except KeyboardInterrupt:
        exit_code = 130
        return 130
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        try:
            if described:
                gate.finish(exit_code)
        finally:
            handle.close()


if __name__ == '__main__':
    sys.exit(main())
