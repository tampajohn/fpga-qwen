from pathlib import Path
import hashlib,json,re,subprocess
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'build/native-cpu'
OUT=B/'projection-dot8-hidden-v1-assembly-review.json'
assert not OUT.exists()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inspect(tag):
 binary=B/tag/'qwen_cpu';m=json.loads((binary.parent/'manifest.json').read_text());assert m['completed'] and m['binary_sha256']==sha(binary)
 dis=subprocess.check_output(['otool','-tvV',str(binary)],text=True);funcs={};name='';body=[]
 for line in dis.splitlines()+['END:']:
  if line.endswith(':'):
   if body and 'Pool3run' in name and 'verify' not in name:
    role='group3' if 'project_groupILm3' in name else 'group2' if 'project_groupILm2' in name else 'project' if '4Impl7project' in name else None
    if role:funcs[role]={'symbol':name,'body':body}
   name=line[:-1];body=[]
  elif re.match(r'[0-9a-f]{16}\s',line):body.append(line)
 for role,f in funcs.items():
  loops=[];indices={int(x.split()[0],16):i for i,x in enumerate(f['body'])}
  for i,line in enumerate(f['body']):
   parts=line.split()
   if parts[1]!='b.lo' or not parts[2].startswith('0x'):continue
   target=int(parts[2],16)
   if target not in indices or indices[target]>=i:continue
   block=f['body'][indices[target]:i+1];fma=[x for x in block if '\tfmla.4s\t' in x]
   if len(fma) not in (2,8,16):continue
   loops.append(dict(begin=hex(target),end=hex(int(parts[0],16)),instructions=block,fma_count=len(fma),fma_destinations=[x.split()[2].strip(',') for x in fma],widen_low_count=sum('\tfcvtl\t' in x for x in block),widen_high_count=sum('\tfcvtl2\t' in x for x in block),stack_accesses=[x for x in block if '[sp' in x or '[x29' in x],calls=[x for x in block if x.split()[1] in ('bl','blr')]))
  f['loops']=loops;f['stack_references']=[x for x in f['body'] if '[sp' in x or '[x29' in x]
 return dict(binary=str(binary),binary_sha256=sha(binary),manifest_sha256=sha(binary.parent/'manifest.json'),compiler=m['compiler'],command=m['command'],disassembly_sha256=hashlib.sha256(dis.encode()).hexdigest(),functions=funcs)
ref=inspect('build-20');cand=inspect('projection-dot8-hidden-v1-build');checks=[]
for role in ('project','group2','group3'):
 loops=[l for l in cand['functions'][role]['loops'] if l['fma_count']==16];assert len(loops)==1
 loop=loops[0];assert len(set(loop['fma_destinations']))==16 and loop['widen_low_count']==8 and loop['widen_high_count']==8 and not loop['stack_accesses'] and not loop['calls']
 assert any(l['fma_count']==8 for l in ref['functions'][role]['loops'])
 checks.append(dict(role=role,dot8_loop=loop['begin'],sixteen_independent_accumulators=True,low_high_half_widen_per_row=True,no_loop_stack_accesses=True,no_loop_calls=True))
report=dict(completed=True,source_review_passed=True,performance_claim=False,inspector_sha256=sha(__file__),reference=ref,candidate=cand,checks=checks,compiler_identity_matches=ref['compiler']==cand['compiler'],manual_review=['All three dot8 paths retain two FMLA.4s accumulator registers per output, ascending channel loop, low/high exact half widening and same FP32 operands.','Post-loop each row merges its two accumulators with FADD.4s, then FADDP.4s and FADDP.2s. Group callbacks branch to their reduction/store block; inspect full bodies, not only linear post-loop instructions.','Ordinary project checks batch==1 and nonempty wide-cache before dot8; head uses original dot4 path. Source loader invariant assigns wide cache only to hidden matrices.','Stack references in selected functions are integer-register prologue/epilogue saves, outside dot8 hot loops.'],limitations=['Syntactic checks and manual assembly/source review, not formal equivalence or complete address/control-flow proof.','Compiled helpers do not establish full-model correctness, absolute oracle accuracy or speed.','Compiler reuses vector registers after final FMA; register names differ from baseline and across independent rows.','Known baseline63/64 absolute failures are not repaired.'])
OUT.write_text(json.dumps(report,indent=2)+'\n');print(OUT)
