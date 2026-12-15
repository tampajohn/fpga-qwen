"""Source preparation only. No build, model, test, or timing execution."""
from pathlib import Path
import difflib
ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'build/native-cpu';S=ROOT/'engine'
D=B/'streaming-dot4-hidden-v1-source';T=B/'streaming-dot4-hidden-v1-tests'
assert not (D/'core.cpp').exists()
original={n:(S/n).read_text() for n in ('core.cpp','core.hpp','main.cpp')}
immutable=B/'prefill-query-row-pair-source'
for n,text in original.items():
    assert text==(immutable/n).read_text(),f'Baseline differs: {n}'
core=original['core.cpp']
core=core.replace('#include <arm_neon.h>','#include <arm_neon.h>\n#include <arm_sme.h>\n#include <sys/sysctl.h>')
helpers=(T/'streaming_helpers.inc').read_text()
anchor='// Two GQA queries share K conversion;'
assert core.count(anchor)==1
core=core.replace(anchor,helpers+'\n'+anchor)
core=core.replace('std::vector<float> wide;};','std::vector<float> wide;std::vector<Half> packed_streaming;};')
anchor='    std::unique_ptr<Pool> decode_pool,prefill_pool;'
assert core.count(anchor)==1
core=core.replace(anchor,'    bool streaming_hidden_enabled=false;size_t streaming_hidden_bytes=0;double streaming_hidden_seconds=0;\n'+anchor)
anchor='        keys.resize(size_t(L)*opt.context*K*D);values.resize(keys.size());'
assert core.count(anchor)==1
packing='''        // Immutable auxiliary hidden pack after full index/range validation.
        // Feature check short-circuits before the first streaming instruction.
        streaming_hidden_enabled=streaming_hidden_supported() && streaming_hidden_has_16_lanes();
        const auto packing_started=std::chrono::steady_clock::now();
        if(streaming_hidden_enabled)for(auto& [name,w]:tensors)if(!w.wide.empty()) {
            w.packed_streaming=pack_streaming_hidden(w.half,w.rows,w.cols);
            const size_t bytes=w.packed_streaming.size()*sizeof(Half);
            require(bytes<=std::numeric_limits<size_t>::max()-streaming_hidden_bytes,"Streaming pack total overflow");
            streaming_hidden_bytes+=bytes;
        }
        streaming_hidden_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-packing_started).count();
'''
core=core.replace(anchor,packing+anchor)
anchor='''                size_t i=begin;
                if(batch==1)for(;i+4<=end;i+=4)dot4(x,w.half+i*w.cols,w.cols,y+i);'''
assert core.count(anchor)==1
core=core.replace(anchor,'''                if(batch==1 && !w.packed_streaming.empty()) {
                    project_streaming_hidden_range(x,w.half,w.packed_streaming.data(),w.cols,y,begin,end,streaming_hidden_enabled);
                    return;
                }
'''+anchor)
anchor='''                size_t i=first;
                for(;i+4<=last;i+=4) {'''
assert core.count(anchor)==1
core=core.replace(anchor,'''                if(!w.packed_streaming.empty()) {
                    if(first<last)project_streaming_hidden_range(input,w.half,w.packed_streaming.data(),w.cols,
                                                                 outputs[segment],first-offset,last-offset,streaming_hidden_enabled);
                    offset=limit;continue;
                }
'''+anchor)
anchor='std::size_t Model::lossless_bf16_cache_bytes()const{return 0;}'
assert core.count(anchor)==1
core=core.replace(anchor,anchor+'\nbool Model::streaming_hidden_enabled()const{return impl_->streaming_hidden_enabled;}\nstd::size_t Model::streaming_hidden_cache_bytes()const{return impl_->streaming_hidden_bytes;}\ndouble Model::streaming_hidden_startup_seconds()const{return impl_->streaming_hidden_seconds;}')
header=original['core.hpp'].replace('    std::size_t lossless_bf16_cache_bytes() const;','    std::size_t lossless_bf16_cache_bytes() const;\n    bool streaming_hidden_enabled() const;\n    std::size_t streaming_hidden_cache_bytes() const;\n    double streaming_hidden_startup_seconds() const;')
main=original['main.cpp']
anchor='        << ",\\\"lossless_bf16_decode_cache_bytes\\\":" << model.lossless_bf16_cache_bytes()'
assert main.count(anchor)==1
main=main.replace(anchor,anchor+'\n        << ",\\\"streaming_hidden_enabled\\\":" << (model.streaming_hidden_enabled()?"true":"false")\n        << ",\\\"streaming_hidden_cache_bytes\\\":" << model.streaming_hidden_cache_bytes()\n        << ",\\\"streaming_hidden_startup_seconds\\\":" << model.streaming_hidden_startup_seconds()')
for name,value in [('core.cpp',core),('core.hpp',header),('main.cpp',main)]:
    with (D/name).open('x') as f:f.write(value)
(D/'candidate.patch').write_text(''.join(''.join(difflib.unified_diff(original[n].splitlines(True),(D/n).read_text().splitlines(True),fromfile='a/engine/'+n,tofile='b/engine/'+n)) for n in original))
(T/'kernels.inc').write_text(core[core.index('float dot(const float*'):core.index('// Two GQA queries share K conversion;')])
(T/'pool.inc').write_text(core[core.index('class Pool {'):core.index('struct Mapping {')])
print('Prepared source only:',D)
