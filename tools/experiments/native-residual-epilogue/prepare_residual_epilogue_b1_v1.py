"""Source preparation only. No builds, inference or numerical calculations."""
from pathlib import Path
import difflib,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'build/native-cpu';TAG='residual-epilogue-b1-v1';SRC=B/(TAG+'-source');TEST=B/(TAG+'-tests')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
staging=json.loads((B/'build-20/staging.json').read_text());assert staging['completed']
for name in ('core.cpp','core.hpp','main.cpp'):assert sha(ROOT/'engine'/name)==staging['shared_source_after'][str(ROOT/'engine'/name)]
assert not SRC.exists() and not TEST.exists();SRC.mkdir();TEST.mkdir()
for name in ('core.cpp','core.hpp','main.cpp'):shutil.copyfile(ROOT/'engine'/name,SRC/name)
p=SRC/'core.cpp';original=p.read_text();text=original
start=original.index('void dot4(');end=original.index('// Two GQA queries',start);dot4=original[start:end]
helper=dot4.replace('void dot4(', 'void dot4_residual(')
for i in range(4):
 old=f'y[{i}]=vaddvq_f32(vaddq_f32(a{i},b{i}));'
 new=f'const float reduced{i}=vaddvq_f32(vaddq_f32(a{i},b{i}));y[{i}]=y[{i}]+reduced{i};'
 assert helper.count(old)==1;helper=helper.replace(old,new)
text=text[:end]+'// Original dot4 reductions followed by separate FP32 residual additions.\n// Output must not overlap input or weights; callers use x vs attended/gate.\n'+helper+text[end:]
needle='    // Independent projections sharing one input can share one worker launch.\n'
assert text.count(needle)==1
method='''    // Ordinary B1 O/down only. Original static row slices and four-row grouping.
    // Different rows update disjoint x elements; all updates precede the barrier.
    void project_residual(Tensor& w,const float* input,float* destination,Pool& pool) {
        pool.run(w.rows,[&](size_t begin,size_t end,int){
            size_t i=begin;
            for(;i+4<=end;i+=4)dot4_residual(input,w.half+i*w.cols,w.cols,destination+i);
            for(;i<end;++i)destination[i]=destination[i]+dot(input,w.half+i*w.cols,w.cols);
        });
    }
'''
text=text.replace(needle,method+needle)
for weight,activation in [('self_attn.o_proj.weight','attended'),('mlp.down_proj.weight','gate')]:
 old=f'            project(tensor(p+"{weight}"),{activation}.data(),residual.data(),batch,pool);\n            for(size_t j=0;j<x.size();++j)x[j]+=residual[j];'
 new=f'''            if(batch==1)project_residual(tensor(p+"{weight}"),{activation}.data(),x.data(),pool);
            else {{
                project(tensor(p+"{weight}"),{activation}.data(),residual.data(),batch,pool);
                for(size_t j=0;j<x.size();++j)x[j]+=residual[j];
            }}'''
 assert text.count(old)==1;text=text.replace(old,new)
p.write_text(text)
(SRC/'candidate.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='a/engine/core.cpp',tofile='b/engine/core.cpp')))
start=text.index('float dot(');end=text.index('// Two GQA queries',start)
(TEST/'kernels.inc').write_text(text[start:end])
meta=dict(prepared_only=True,executed=False,baseline='build-20',baseline_source_sha256=staging['shared_source_after'],source_sha256={str(SRC/n):sha(SRC/n)for n in ('core.cpp','core.hpp','main.cpp')},kernel_fixture_sha256=sha(TEST/'kernels.inc'),scope='Ordinary B1 O/down projection residual epilogues only; no composition',arithmetic='Original dot4/scalar per-output FMA/reduction followed by separate FP32 addition of existing x; no add into accumulators.',unchanged='Static Pool and barriers, row grouping, B>1 original project+residual pass, B2, vocabulary head, weight layout, storage, compiler flags.',limitations=['No performance estimate: component profiler did not isolate residual cost.','Removes temporary output traffic and coordinator passes, not projection weight bytes.','Known absolute63/64 oracle gaps persist; requires full relative qualification before timing.'])
(SRC/'experiment.json').write_text(json.dumps(meta,indent=2)+'\n')
print(SRC)
