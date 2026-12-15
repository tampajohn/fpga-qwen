#!/usr/bin/env python3
"""Fixed exploratory streaming dot4 hidden screen; root invokes, each workload is guarded."""
from pathlib import Path
import hashlib
import json
import math
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / 'build/native-cpu'
TAG = 'streaming-dot4-hidden-v1'
DESIGN = B / 'streaming_dot4_hidden_discovery_design_v1.md'
QUALIFIER = B / 'check_streaming_dot4_hidden_qualification_v1.py'
CONTROLLER = B / (TAG + '-discovery-controller.json')
DECISION = B / (TAG + '-discovery-decision.json')
REFERENCE = B / 'build-20/qwen_cpu'
CANDIDATE = B / (TAG + '-build/qwen_cpu')
CHECKPOINT = Path('/Users/jadams/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca')
SUITES = [('standard', 32, {'short': ROOT / 'build/native-phase0/prompt-short.json',
                            'long': ROOT / 'build/native-phase0/prompt-long.json'}),
          ('extended', 128, {f'context{n}': B / f'extended-tutorial-fixtures/context{n}.json'
                             for n in (1024, 2048, 3968)})]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    temporary = path.with_suffix('.pending.json')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def guarded(name, arguments):
    subprocess.run([sys.executable, str(ROOT / 'tools/benchmark_guard.py'), '--name', name,
                    '--', sys.executable, *map(str, arguments)], cwd=ROOT, check=True)


def unchanged(frozen):
    assert all(sha(path) == digest for path, digest in frozen.items()), 'Frozen input changed'


def analyze():
    # Called only through its own guard, after both immutable raw reports exist.
    sys.path.insert(0, str(ROOT / 'tools'))
    from benchmark_native_phase0 import guard
    guard(ROOT / 'build/benchmark-status')
    assert not DECISION.exists()
    controller = read(CONTROLLER)
    assert controller['completed'] and not controller.get('error')
    assert controller['executed_suites'] == ['standard', 'extended']
    unchanged(controller['frozen_sha256'])
    from check_streaming_dot4_hidden_qualification_v1 import validate
    assert controller['qualification'] == validate(full=True)
    names = ['native-reference-build-20', 'native-candidate-streaming-dot4-hidden-v1-build']
    rows, raw_inputs = [], {}
    for suite, tokens, fixtures in SUITES:
        path = B / f'{TAG}-{suite}-discovery.json'
        raw_inputs[str(path)] = sha(path)
        report = read(path)
        assert report['completed'] and not report.get('error') and not report.get('cleanup_error')
        assert report['mode'] == 'discovery' and report['rounds'] == 3 and report['tokens'] == tokens
        assert report['context_suite'] == suite and report['warmups_per_visit_profile'] == 1
        assert report['preflight_same_precision_ids_passed'] and len(report['visits']) == 6
        assert [c['name'] for c in report['configurations']] == names
        assert [c['binary'] for c in report['configurations']] == [str(REFERENCE), str(CANDIDATE)]
        assert all(c['decode_threads'] == 12 and c['prefill_threads'] == 6 for c in report['configurations'])
        assert set(report['prompts']) == set(fixtures)
        for input_group in ('inputs', 'source_hashes'):
            for input_path, digest in report[input_group].items():
                assert controller['frozen_sha256'][input_path] == digest, input_path
        for profile, fixture in fixtures.items():
            assert report['prompts'][profile]['ids'] == read(fixture)
            expected = report['expected_output_ids'][profile]
            assert len(expected) == tokens
            pairs = []
            for index in range(3):
                visits = report['visits'][2 * index:2 * index + 2]
                assert [v['config'] for v in visits] == (names if index % 2 == 0 else names[::-1])
                for order, visit in enumerate(visits):
                    assert visit['round'] == index and visit['order_index'] == order and visit['phase'] == 'scored'
                    assert set(visit['profiles']) == set(fixtures)
                    part = visit['profiles'][profile]
                    assert len(part['warmups']) == 1
                    for result in [*part['warmups'], part['scored']]:
                        assert result['output_token_ids'] == expected and result['finish_reason'] == 'length'
                        assert not result['eos_observed'] and result['output_token_count'] == tokens
                by_name = {v['config']: v['profiles'][profile]['scored'] for v in visits}
                left, right = [by_name[name] for name in names]
                ratios = dict(decode=right['steady_decode_tokens_per_second'] / left['steady_decode_tokens_per_second'],
                              ttft=left['first_token_seconds'] / right['first_token_seconds'],
                              request=left['request_seconds'] / right['request_seconds'])
                assert all(math.isfinite(value) and value > 0 for value in ratios.values())
                pairs.append(dict(round=index, reference_before_candidate=index % 2 == 0, ratios=ratios))
            rows.append(dict(profile=profile, context_tokens=len(read(fixture)), output_tokens=tokens,
                             raw_pairs=pairs, median_paired_ratios={metric: statistics.median(p['ratios'][metric] for p in pairs)
                                                                   for metric in ('decode', 'ttft', 'request')}))
    assert [row['context_tokens'] for row in rows] == [85, 452, 1024, 2048, 3968]
    geometric_mean = math.exp(sum(math.log(row['median_paired_ratios']['decode']) for row in rows) / 5)
    request_floor = all(row['median_paired_ratios']['request'] >= .95 for row in rows)
    advance = geometric_mean > 1 and request_floor
    unchanged(controller['frozen_sha256'])
    unchanged(raw_inputs)
    save(DECISION, dict(completed=True, decision='advance_to_independent_confirmation' if advance else 'park',
         advancement_gate_passed=advance, geometric_mean_five_median_decode_ratios=geometric_mean,
         every_median_request_at_least_point95=request_floor, contexts=rows, raw_report_sha256=raw_inputs,
         controller_report_sha256=sha(CONTROLLER), analyzer_sha256=sha(__file__),
         performance_claim_eligible=False, release_authorized=False, absolute_oracle_pass_claimed=False,
         limitations=['Three pairs are exploratory; no confidence or performance claim.',
                     'Standard32 and extended128 are separate sequential runs, each baseline-first alternating three pairs.',
                     'All pairs and contexts retained; no tile-size tuning, thresholds, affinity or exclusions.',
                     'Full qualification preceded timing; favorable triage still requires fresh independent confirmation before any release.',
                     'Known build20 absolute63/64 oracle failures remain unresolved.',
                     'Candidate adds840MiB packed payload; startup and resident-memory tradeoffs are outside timed requests.',
                     'Streaming eligibility is hardware-specific; wrong-vector-length execution remains untested.']))
    print(DECISION)


def main():
    assert not CONTROLLER.exists() and not DECISION.exists()
    validation_path = B / f'{TAG}-initial-validation.json'
    observation_path = ROOT / 'reports/native-cpu-streaming-dot4-hidden-initial-validation.json'
    qualification_path = B / f'{TAG}-qualification.json'
    from check_streaming_dot4_hidden_qualification_v1 import validate
    qualification = read(qualification_path)
    assert qualification == validate(full=True) and qualification['full']
    validation, observation = read(validation_path), read(observation_path)
    assert validation['completed'] and validation['passed'] and observation['completed']
    standalone = observation['standalone']
    assert standalone['passed'] and standalone['streaming_enabled'] is True
    assert standalone['cases'] == 240 and standalone['pool_jobs'] == 1680
    assert standalone['streamed_ranges'] == 1644 and standalone['fallback_ranges'] == 8688
    assert standalone['guard_page_cases'] == 24 and standalone['invalid_shape_cases'] == 7
    assert standalone['forced_wrong_vl_tested'] is False
    assert standalone['compile_exit_code'] == 0 and standalone['run_exit_code'] == 0
    inspection = observation['assembly_review']
    assert all(inspection[key] for key in ('two_independent_16_lane_fmla_chains',
        'even_odd_half_conversion', 'replicated_activation_loads',
        'separate_low_high_then_pairwise_reduction', 'column_loop_has_no_stack_spills_or_calls',
        'one_normal_streaming_transition_pair_per_range', 'worker_lane_guard_before_output_writes'))
    assert observation['build'] == read(CANDIDATE.parent / 'manifest.json')
    assert observation['build']['completed'] and observation['build']['binary_sha256'] == sha(CANDIDATE)
    observed_artifacts = {str((ROOT / path).resolve()): digest
                          for path, digest in observation['artifact_sha256'].items()}
    unchanged(observed_artifacts)
    semantic_path = ROOT / 'reports/native-cpu-streaming-dot4-semantics.json'
    semantic = read(semantic_path)
    assert semantic['completed'] and semantic['passed']
    assert semantic['compile_exit_code'] == 0 and semantic['run_exit_code'] == 0
    result = semantic['observed_result']
    assert result['streaming_f32_lanes'] == 16 and result['finite_conversions'] == 63488
    assert result['infinity_conversions'] == 2 and result['nan_classifications'] == 2046
    assert result['reduction_cases'] == 256 and result['kernel_cases'] == 192
    semantic_artifacts = {str((ROOT / path).resolve()): digest
                         for path, digest in semantic['artifact_sha256'].items()}
    unchanged(semantic_artifacts)
    assert validation['exact']['compared_arrays'] == 36 and validation['api']['cases'] == 36
    assert sha(validation['exact']['report']) == validation['exact']['sha256']
    assert sha(validation['api']['report']) == validation['api']['sha256']
    unchanged(validation['source_and_input_sha256'])
    paths = [Path(__file__).resolve(), DESIGN, QUALIFIER, qualification_path, validation_path, observation_path, semantic_path,
             Path(validation['exact']['report']), Path(validation['api']['report']),
             B / f'{TAG}-source/design.md', B / f'{TAG}-source/experiment.json']
    for entry in qualification['reports'].values():
        assert sha(entry['path']) == entry['sha256']
        paths.append(Path(entry['path']))
    paths += [Path(path) for path in observed_artifacts]
    paths += [Path(path) for path in semantic_artifacts]
    paths += [ROOT / 'tools' / name for name in ('benchmark_native_cpu.py', 'native_cpu_chat.py',
              'benchmark_native_phase0.py', 'benchmark_matched.py', 'check_native_phase0_quality.py',
              'conversation_eval.py', 'chat_protocol.py', 'benchmark_guard.py', 'experiment.py')]
    paths += [B / name for name in ('weights.bin', 'weights.bin.index', 'weights.bin.manifest.json')]
    paths += [CHECKPOINT / name for name in ('tokenizer.json', 'tokenizer_config.json', 'config.json', 'model.safetensors')]
    for binary in (REFERENCE, CANDIDATE):
        manifest = binary.parent / 'manifest.json'
        meta = read(manifest)
        assert meta['completed'] and meta['binary_sha256'] == sha(binary)
        paths.extend((binary, manifest))
        unchanged(meta['source_sha256'])
        paths += [Path(path) for path in meta['source_sha256']]
    for suite, tokens, fixtures in SUITES:
        paths += list(fixtures.values())
        assert not (B / f'{TAG}-{suite}-discovery.json').exists()
        assert not (B / f'{TAG}-{suite}-discovery-logs').exists()
    record = dict(completed=False, executed_suites=[], qualification=qualification, frozen_sha256={str(path): sha(path) for path in paths},
                  policy='Fixed independent B1 hidden SME dot4 with exact auxiliary packing and original head/B2/batch/static scheduling; advance only if geomean of five median decode ratios>1 and every median whole-request ratio>=.95.',
                  unique_main_and_worker_arrays=132, additional_packed_payload_bytes=880803840,
                  performance_claim_eligible=False, release_authorized=False)
    save(CONTROLLER, record)
    try:
        for suite, tokens, fixtures in SUITES:
            unchanged(record['frozen_sha256'])
            guarded(f'Streaming dot4 hidden exploratory three pairs {suite}', [ROOT / 'tools/benchmark_native_cpu.py',
                    '--binary', CANDIDATE, '--reference-binary', REFERENCE, '--weights', B / 'weights.bin',
                    '--checkpoint', CHECKPOINT, '--threads', 12, '--prefill-threads', 6, '--mode', 'discovery',
                    '--rounds', 3, '--warmups', 1, '--context-suite', suite, '--tokens', tokens,
                    '--output', B / f'{TAG}-{suite}-discovery.json'])
            record['executed_suites'].append(suite)
            save(CONTROLLER, record)
        unchanged(record['frozen_sha256'])
        # Leave controller immutable during/after analyzer binding.
        record['completed'] = True
        save(CONTROLLER, record)
    except BaseException as error:
        record['error'] = dict(type=type(error).__name__, message=str(error))
        save(CONTROLLER, record)
        raise
    guarded('Streaming dot4 hidden exploratory preregistered triage', [Path(__file__).resolve(), '--analyze'])


if __name__ == '__main__':
    if sys.argv[1:] == ['--analyze']:
        analyze()
    else:
        assert not sys.argv[1:]
        main()
