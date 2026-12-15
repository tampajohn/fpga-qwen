#!/usr/bin/env python3
"""Inspect emitted projection arithmetic; no model execution or speed claim."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / 'build/native-cpu'
OUT = B / 'projection-rowqueue-v1-assembly-review.json'
assert not OUT.exists()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(lines):
    registers = {}
    def replace(match):
        prefix, number = match.groups()
        if number not in registers:
            registers[number] = len(registers)
        return prefix + 'R' + str(registers[number])
    return [re.sub(r'\b([vs])(\d+)\b', replace, line) for line in lines]


def inspect(tag):
    binary = B / tag / 'qwen_cpu'
    manifest = json.loads((binary.parent / 'manifest.json').read_text())
    assert manifest['completed'] and manifest['binary_sha256'] == sha(binary)
    disassembly = subprocess.check_output(['otool', '-tvV', str(binary)], text=True)
    functions = []
    name, body = '', []
    for line in disassembly.splitlines():
        if line.endswith(':'):
            if body:
                functions.append((name, body))
            name, body = line[:-1], []
        elif re.match(r'[0-9a-f]{16}\s', line):
            body.append(line)
    if body:
        functions.append((name, body))
    selected = {}
    for name, body in functions:
        if 'Pool3run' not in name or 'verify' in name or '8_' not in name:
            continue
        if 'project_groupILm3' in name:
            role = 'group3'
        elif 'project_groupILm2' in name:
            role = 'group2'
        elif '4Impl7project' in name:
            role = 'project_queue' if 'projection_blocks' in name else 'project_static'
        else:
            continue
        fp = [line.split(None, 1)[1] for line in body if line.split()[1].startswith('f')]
        blocks = []
        i = 0
        while i < len(fp):
            if fp[i].split()[0] != 'fcvtl':
                i += 1
                continue
            kind, length = ('dot4', 28) if i + 4 < len(fp) and fp[i + 4].split()[0] == 'fcvtl' else ('scalar', 7)
            block = fp[i:i + length]
            assert len(block) == length and block[-1].split()[0] == 'faddp.2s'
            blocks.append(dict(kind=kind, instructions=block, normalized=normalize(block)))
            i += length
        selected[role] = dict(symbol=name, instruction_count=len(body),
                              floating_instruction_count=len(fp),
                              atomic_claim_instructions=[line for line in body if '\tldadd\t' in line],
                              arithmetic_blocks=blocks)
    return dict(binary=str(binary), binary_sha256=sha(binary), compiler=manifest['compiler'],
                command=manifest['command'], disassembly_sha256=hashlib.sha256(disassembly.encode()).hexdigest(),
                functions=selected)


reference = inspect('build-20')
candidate = inspect('projection-rowqueue-v1-build')
comparisons = []
for left, right in [('group3', 'group3'), ('group2', 'group2'), ('project_static', 'project_queue'), ('project_static', 'project_static')]:
    a = reference['functions'][left]['arithmetic_blocks']
    b = candidate['functions'][right]['arithmetic_blocks']
    assert len(a) == len(b)
    equal = all(x['kind'] == y['kind'] and x['normalized'] == y['normalized'] for x, y in zip(a, b))
    comparisons.append(dict(reference_role=left, candidate_role=right, block_count=len(a), register_renamed_arithmetic_equal=equal))
    assert equal
report = dict(completed=True, passed=True, source_sha256=sha(__file__), reference=reference, candidate=candidate,
              compiler_metadata_identical=reference['compiler'] == candidate['compiler'], comparisons=comparisons,
              scope='Compiled scalar/dot4 FP conversion/FMA/reduction subsequences in ordinary projection and grouped projection callbacks, compared after consistent SIMD register renaming within each subsequence.',
              limitations=['This is not whole-function binary equivalence, a formal proof, or model correctness/performance evidence.',
                           'Register normalization preserves repeated register identity and scalar/vector aliases but does not prove surrounding address, branch or lifetime semantics.',
                           'Zero-column fallback reductions are excluded; supported model tensors have positive widths1024/3072.',
                           'Scheduling/control flow and instruction allocation differ; full-logit comparisons and API qualification remain necessary.',
                           'Manifest compiler identity matches exactly; this does not establish identical OS or runtime library state.'])
OUT.write_text(json.dumps(report, indent=2) + '\n')
print(OUT)
