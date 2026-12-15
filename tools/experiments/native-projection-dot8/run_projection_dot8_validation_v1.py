#!/usr/bin/env python3
"""Root-run exploratory prerequisites; no timing or release acceptance claim."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / 'build/native-cpu'
TAG = 'projection-dot8-hidden-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def guarded(name, args):
    subprocess.run([sys.executable, str(ROOT / 'tools/benchmark_guard.py'),
                    '--name', name, '--', sys.executable, *map(str, args)],
                   cwd=ROOT, check=True)


reference = B / 'build-20/qwen_cpu'
candidate = B / (TAG + '-build/qwen_cpu')
source = B / (TAG + '-source')
output = B / (TAG + '-initial-validation.json')
exact_output = B / (TAG + '-initial36-exact.json')
api_dir = B / (TAG + '-verify-api')
rows = [
    (85, 8, ROOT / 'build/native-phase0/prompt-short.json', B / 'continuation-short.json'),
    (452, 4, ROOT / 'build/native-phase0/prompt-long.json', B / 'continuation-long.json'),
]
rows += [(n, 2, B / f'extended-tutorial-fixtures/context{n}.json',
          B / f'extended-tutorial-fixtures/context{n}-continuation1.json')
         for n in (1024, 2048, 3968)]
assert not output.exists() and not exact_output.exists() and not api_dir.exists()
old85 = B / (TAG + '-initial85-exact.json')
old85_data = read(old85)
assert old85_data['completed'] and old85_data['passed'] and old85_data['compared_arrays'] == 16
rowqueue_exact = B / 'projection-rowqueue-v1-initial-exact.json'
rowqueue_data = read(rowqueue_exact)
assert rowqueue_data['completed'] and rowqueue_data['passed'] and rowqueue_data['compared_arrays'] == 36
paths = [Path(__file__).resolve(), source / 'experiment.json', source / 'design.md', old85, rowqueue_exact]
reference_reports = []
for n, count, prompt, teacher in rows:
    report = B / f'projection-rowqueue-v1-initial-{n}-reference-logits/report.json'
    assert sha(report) == rowqueue_data['inputs'][str(report)]
    captured = read(report)
    assert captured['completed'] and captured['requested_steps'] == count and len(captured['runs']) == 2
    assert captured['inputs'][str(reference)] == sha(reference)
    reference_reports.append(report)
    paths.append(report)
old85_capture = B / (TAG + '-initial85-logits/report.json')
assert sha(old85_capture) == old85_data['inputs'][str(old85_capture)]
assert sha(reference_reports[0]) == old85_data['inputs'][str(reference_reports[0])]
assert old85_data['inputs'][str(candidate)] == sha(candidate)
paths.append(old85_capture)
paths += [ROOT / 'tools' / name for name in (
    'capture_native_cpu_logits.py', 'compare_native_cpu_captures.py',
    'native_cpu_chat.py', 'benchmark_guard.py', 'benchmark_native_phase0.py',
    'check_native_verify.py', 'native_verify_check.cpp')]
for binary in (reference, candidate):
    manifest = binary.parent / 'manifest.json'
    meta = read(manifest)
    assert meta['completed'] and meta['binary_sha256'] == sha(binary)
    paths.extend((binary, manifest))
    for path, digest in meta['source_sha256'].items():
        assert sha(path) == digest, path
        paths.append(Path(path))
for name in ('core.cpp', 'core.hpp', 'main.cpp'):
    assert read(candidate.parent / 'manifest.json')['source_sha256'][str(source / name)] == sha(source / name)
for n, count, prompt, teacher in rows:
    assert len(read(prompt)) == n and len(read(teacher)) == count - 1
    paths.extend((prompt, teacher))
    if n != 85:
        assert not (B / f'{TAG}-initial-{n}-candidate-logits').exists()
frozen = {str(path): sha(path) for path in paths}
record = dict(completed=False, passed=False, performance_claim_eligible=False,
              release_authorized=False, absolute_oracle_pass_claimed=False,
              source_and_input_sha256=frozen, executed=[],
              scope='Reuse immutable fresh build20 references and prior dot8 initial85 capture; fresh dot8 candidates452/1024/2048/3968, aggregate36-array comparison plus full B2 API matrix; exploratory prerequisites only.',
              limitations=['This is not the full historical100-array release gate, conversation quality, seeded sampler, prefix/suffix or browser acceptance.',
                           'Known build20 absolute63/64 oracle failures remain unresolved.',
                           'B2 API test compiles selected core with its own harness; it is not the chat executable.'])


def save():
    temp = output.with_suffix('.pending.json')
    temp.write_text(json.dumps(record, indent=2) + '\n')
    temp.replace(output)


def unchanged():
    assert all(sha(path) == digest for path, digest in frozen.items()), 'Frozen evidence changed'


save()
try:
    refs, cands = reference_reports, [old85_capture]
    record['reused'] = dict(initial85_exact=str(old85), candidate85_capture=str(old85_capture),
                            build20_reference_reports=[str(p) for p in reference_reports])
    save()
    for n, count, prompt, teacher in rows[1:]:
        unchanged()
        directory = B / f'{TAG}-initial-{n}-candidate-logits'
        guarded(f'Dot8 initial exact {n} candidate', [
            ROOT / 'tools/capture_native_cpu_logits.py', '--binary', candidate,
            '--weights', B / 'weights.bin', '--prompt', prompt, '--continuation', teacher,
            '--tokens', count, '--threads', 12, '--prefill-threads', 6,
            '--directory', directory])
        capture = read(directory / 'report.json')
        assert capture['completed'] and len(capture['runs']) == 2
        assert all(r['consumed_continuation_ids'] == read(teacher) for r in capture['runs'])
        cands.append(directory / 'report.json')
        record['executed'].append(dict(stage='capture', context=n, arm='candidate', report=str(directory / 'report.json')))
        save()
    guarded('Dot8 initial full-logit comparison', [ROOT / 'tools/compare_native_cpu_captures.py',
            '--reference', *refs, '--candidate', *cands, '--output', exact_output])
    exact = read(exact_output)
    assert exact['completed'] and exact['passed'] and exact['compared_arrays'] == 36
    record['exact'] = dict(report=str(exact_output), sha256=sha(exact_output), compared_arrays=36)
    save()
    unchanged()
    guarded('Dot8 full B2 API acceptance', [ROOT / 'tools/check_native_verify.py',
            '--source-directory', source, '--weights', B / 'weights.bin', '--directory', api_dir])
    api = read(api_dir / 'report.json')
    assert api['completed'] and api['passed'] and api['full_acceptance_matrix_passed'] and not api['smoke']
    assert api['workers'] == [1, 12, 64] and api['prefixes'] == [0, 1, 511, 512, 513, 3966] and api['commits'] == [1, 2]
    assert sum(r['result']['prefix_commit_cases'] for r in api['runs']) == 36
    for name in ('core.cpp', 'core.hpp'):
        assert api['source_hashes'][str(source / name)] == frozen[str(source / name)]
    record['api'] = dict(report=str(api_dir / 'report.json'), sha256=sha(api_dir / 'report.json'), cases=36)
    unchanged()
    record.update(completed=True, passed=True)
except BaseException as error:
    record['error'] = dict(type=type(error).__name__, message=str(error))
    raise
finally:
    save()
print(output)
