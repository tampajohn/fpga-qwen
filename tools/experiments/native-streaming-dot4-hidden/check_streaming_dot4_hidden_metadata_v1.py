#!/usr/bin/env python3
"""Root-run report-only ready metadata checks; never starts model or times inference."""
from pathlib import Path
import json, math
from check_streaming_dot4_hidden_qualification_v1 import B,TAG,sha,read
candidate=B/f'{TAG}-build/qwen_cpu'
manifest=candidate.parent/'manifest.json';m=read(manifest)
assert m['completed'] and m['binary_sha256']==sha(candidate)
initial=B/f'{TAG}-initial-validation.json';j=read(initial)
assert j['completed'] and j['passed'] and not j.get('error')
exact=B/f'{TAG}-initial36-exact.json';gate=read(exact)
assert gate['completed'] and gate['passed'] and gate['compared_arrays']==36
assert sha(exact)==j['exact']['sha256'] and gate['inputs'][str(candidate)]==sha(candidate)
output=B/f'{TAG}-packed-metadata.json';assert not output.exists()
paths=[Path(__file__).resolve(),B/'check_streaming_dot4_hidden_qualification_v1.py',candidate,manifest,initial,exact]
for source,digest in m['source_sha256'].items():assert sha(source)==digest;paths.append(Path(source))
rows=[]
for n in (85,452,1024,2048,3968):
 path=B/f'{TAG}-initial-{n}-candidate-logits/report.json';capture=read(path)
 assert sha(path)==gate['inputs'][str(path)]
 assert capture['completed'] and not capture.get('error') and not capture.get('cleanup_error')
 assert capture['inputs'][str(candidate)]==sha(candidate) and len(capture['prompt_ids'])==n
 ready=capture['startup'];assert ready['ready'] is True and ready['position']==0
 # Hardware-specific qualification: a correct fallback-only process does not qualify this SME candidate here.
 assert ready['streaming_hidden_enabled'] is True
 assert type(ready['streaming_hidden_cache_bytes']) is int and ready['streaming_hidden_cache_bytes']==880803840
 seconds=ready['streaming_hidden_startup_seconds']
 assert type(seconds) in (int,float) and math.isfinite(seconds) and seconds>0
 assert ready['decode_threads']==12 and ready['prefill_threads']==6 and ready['gpu'] is False and ready['pytorch'] is False
 rows.append(dict(context=n,report=str(path),streaming_hidden_enabled=True,packed_bytes=ready['streaming_hidden_cache_bytes'],reported_packing_seconds=seconds))
 paths.append(path)
result=dict(completed=True,passed=True,expected_packed_bytes=880803840,required_streaming_hidden_enabled=True,hardware_specific=True,captures=rows,
 inputs={str(path):sha(path)for path in paths},performance_claim=False,release_authorized=False,
 scope='Hardware-specific check requires SME eligibility true plus expected payload/positive finite packing time in all five fresh candidate processes. Ready eligibility is not proof every worker/range streamed. Not independent RSS/startup overhead/performance evidence.')
with output.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
print(output)
