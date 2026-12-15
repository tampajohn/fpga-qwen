#!/usr/bin/env python3
"""Root-only guarded worker partition captures; no performance measurement."""
from pathlib import Path
import json,subprocess,sys,math
from check_streaming_dot4_hidden_qualification_v1 import B,TAG,sha,read
from active8_baseline_bridge import bridge
ROOT=B.parents[1];binary=B/f'{TAG}-build/qwen_cpu'
reference=B/'kv-head-major-time32-tiny-logits/report.json'
output=B/f'{TAG}-worker-boundaries-exact-gate.json'
bridge_inputs,bridge_refs=bridge()
manifest=binary.parent/'manifest.json';m=read(manifest)
assert m['completed'] and m['binary_sha256']==sha(binary)
assert not output.exists()
workers=[1,2,6,12,64]
paths=[B/(f'{TAG}-tiny-logits' if t==12 else f'{TAG}-workers{t}-tiny-logits')for t in workers]
assert paths[3].is_dir(),'Run exact68 first; reuse existing12-worker tiny capture'
exact=B/f'{TAG}-exact-gate.json';gate=read(exact)
assert gate['completed'] and gate['passed'] and gate['compared_arrays']==56 and gate['inputs'][str(binary)]==sha(binary)
assert gate['inputs'][str(paths[3]/'report.json')]==sha(paths[3]/'report.json')
old=read(reference)
assert old['completed'] and not old.get('error') and not old.get('cleanup_error')
for run in old['runs']:
 for dump in run['logit_dumps']:
  assert bridge_refs['relative_exact'][str(Path(dump['path']).resolve())]==dump['sha256']==sha(dump['path'])
for t,p in zip(workers,paths):
 if t!=12:assert not p.exists(),p
comparator=B/'compare-streamingdot4-worker-boundaries-v1.py'
freeze_paths=[binary,manifest,reference,exact,paths[3]/'report.json',Path(__file__).resolve(),comparator]
freeze_paths.extend(ROOT/'tools'/n for n in ('capture_native_cpu_logits.py','native_cpu_chat.py','benchmark_guard.py','benchmark_native_phase0.py','experiment.py'))
freeze_paths.extend(ROOT/'build/native-phase0'/n for n in ('prompt-oracle.json','continuation-oracle.json'))
for p,digest in m['source_sha256'].items():assert sha(p)==digest;freeze_paths.append(Path(p))
frozen={str(p):sha(p)for p in freeze_paths};frozen.update(bridge_inputs)
def unchanged():assert all(sha(p)==digest for p,digest in frozen.items()),'Frozen sources changed'
def guarded(name,args):subprocess.run([sys.executable,str(ROOT/'tools/benchmark_guard.py'),'--name',name,'--',sys.executable,*map(str,args)],cwd=ROOT,check=True)
for t,p in zip(workers,paths):
 if t==12:continue
 unchanged()
 guarded(f'Streaming dot4 hidden worker partition {t}',[ROOT/'tools/capture_native_cpu_logits.py','--binary',binary,'--weights',B/'weights.bin','--prompt',ROOT/'build/native-phase0/prompt-oracle.json','--continuation',ROOT/'build/native-phase0/continuation-oracle.json','--tokens',4,'--threads',t,'--prefill-threads',6,'--directory',p])
 capture=read(p/'report.json');assert capture['completed']
 unchanged()
# Require this machine's streaming-eligible path for every process, including reused12-worker capture.
for t,p in zip(workers,paths):
 capture=read(p/'report.json');ready=capture['startup']
 assert capture['completed'] and not capture.get('error') and not capture.get('cleanup_error')
 assert capture['inputs'][str(binary)]==sha(binary)
 assert ready['ready'] is True and ready['streaming_hidden_enabled'] is True
 assert type(ready['streaming_hidden_cache_bytes']) is int and ready['streaming_hidden_cache_bytes']==880803840
 seconds=ready['streaming_hidden_startup_seconds']
 assert type(seconds) in (int,float) and math.isfinite(seconds) and seconds>0
 assert ready['decode_threads']==t and ready['prefill_threads']==6
guarded('Streaming dot4 hidden exact full vocabulary across worker partitions',[comparator,'--reference',*[reference]*5,'--candidate',*[p/'report.json'for p in paths],'--output',output])
r=read(output);assert r['completed'] and r['passed'] and r['compared_arrays']==40 and r['workers']==workers
unchanged()
print(output)
