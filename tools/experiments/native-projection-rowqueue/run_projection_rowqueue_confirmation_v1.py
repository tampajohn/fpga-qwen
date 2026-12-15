#!/usr/bin/env python3
"""Root-operated independent confirmation; child workloads individually guarded."""
from pathlib import Path
import hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'build/native-cpu';TAG='projection-rowqueue-v1'
OUT=B/f'{TAG}-confirmation-controller.json';REF=B/'build-20/qwen_cpu';CAND=B/f'{TAG}-build/qwen_cpu'
CHECKPOINT=Path('/Users/jadams/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca')
ANALYZER=B/'analyze_projection_rowqueue_confirmation_v1.py';DESIGN=B/'rowqueue_confirmation_design_v1.md';QUALIFIER=B/'check_projection_rowqueue_qualification_v1.py'
SUITES=[('standard',32,{'short':ROOT/'build/native-phase0/prompt-short.json','long':ROOT/'build/native-phase0/prompt-long.json'}),('extended',128,{f'context{n}':B/f'extended-tutorial-fixtures/context{n}.json' for n in (1024,2048,3968)})]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unchanged(rows):
 for path,digest in rows.items():assert sha(path)==digest,path
def save(p,j):
 t=p.with_suffix('.pending.json');t.write_text(json.dumps(j,indent=2,allow_nan=False)+'\n');t.replace(p)
def guarded(name,args):subprocess.run([sys.executable,str(ROOT/'tools/benchmark_guard.py'),'--name',name,'--',sys.executable,*map(str,args)],cwd=ROOT,check=True)
def prepare():
 sys.path.insert(0,str(ROOT/'tools'));from benchmark_native_phase0 import guard
 guard(ROOT/'build/benchmark-status')
 from check_projection_rowqueue_qualification_v1 import validate
 assert not OUT.exists();qpath=B/f'{TAG}-qualification.json';q=read(qpath);assert q==validate(full=True);assert q['completed']and q['passed']and q['full']
 decision_path=B/f'{TAG}-discovery-decision.json';d=read(decision_path);assert d['completed']and d['advancement_gate_passed'];unchanged(d['raw_report_sha256'])
 assert sha(B/f'{TAG}-discovery-controller.json')==d['controller_report_sha256']
 paths=[Path(__file__).resolve(),ANALYZER,DESIGN,QUALIFIER,qpath,decision_path,B/f'{TAG}-discovery-controller.json',B/f'{TAG}-source/design.md',B/f'{TAG}-source/experiment.json']
 paths += [Path(p)for p in d['raw_report_sha256']]
 for entry in q['reports'].values():assert sha(entry['path'])==entry['sha256'];paths.append(Path(entry['path']))
 paths += [ROOT/'tools'/n for n in ('benchmark_native_cpu.py','native_cpu_chat.py','benchmark_native_phase0.py','benchmark_matched.py','check_native_phase0_quality.py','conversation_eval.py','chat_protocol.py','benchmark_guard.py','experiment.py')]
 paths += [B/n for n in ('weights.bin','weights.bin.index','weights.bin.manifest.json')]
 paths += [CHECKPOINT/n for n in ('tokenizer.json','tokenizer_config.json','config.json','model.safetensors')]
 for binary in (REF,CAND):
  manifest=binary.parent/'manifest.json';m=read(manifest);assert m['completed']and m['binary_sha256']==sha(binary);unchanged(m['source_sha256']);paths += [binary,manifest,*map(Path,m['source_sha256'])]
 for suite,tokens,fixtures in SUITES:
  paths += list(fixtures.values());assert not (B/f'{TAG}-{suite}-confirmation.json').exists();assert not (B/f'{TAG}-{suite}-confirmation-logs').exists()
 assert not (B/f'{TAG}-confirmation-analysis.json').exists()
 save(OUT,dict(completed=False,executed_suites=[],qualification=q,frozen_sha256={str(p):sha(p)for p in paths},rounds_per_suite=20,bootstrap_seed=20261215,discovery_samples_combined=False,release_authorized=False))
def finalize():
 sys.path.insert(0,str(ROOT/'tools'));from benchmark_native_phase0 import guard
 guard(ROOT/'build/benchmark-status');j=read(OUT);assert j['executed_suites']==['standard','extended'];unchanged(j['frozen_sha256'])
 from check_projection_rowqueue_qualification_v1 import validate
 assert j['qualification']==validate(full=True);j['completed']=True;save(OUT,j)
def main():
 guarded('Prepare independent rowqueue confirmation',[Path(__file__).resolve(),'--prepare'])
 j=read(OUT)
 try:
  for suite,tokens,_ in SUITES:
   guarded(f'Rowqueue independent20paired {suite}',[ROOT/'tools/benchmark_native_cpu.py','--binary',CAND,'--reference-binary',REF,'--weights',B/'weights.bin','--checkpoint',CHECKPOINT,'--threads',12,'--prefill-threads',6,'--mode','confirmation','--rounds',20,'--warmups',1,'--context-suite',suite,'--tokens',tokens,'--output',B/f'{TAG}-{suite}-confirmation.json'])
   j['executed_suites'].append(suite);save(OUT,j)
  guarded('Bind completed rowqueue confirmation',[Path(__file__).resolve(),'--finalize'])
 except BaseException as error:
  j['error']=dict(type=type(error).__name__,message=str(error));save(OUT,j);raise
 guarded('Analyze independent rowqueue confirmation',[ANALYZER])
if __name__=='__main__':
 if sys.argv[1:]==['--prepare']:prepare()
 elif sys.argv[1:]==['--finalize']:finalize()
 else:assert not sys.argv[1:];main()
