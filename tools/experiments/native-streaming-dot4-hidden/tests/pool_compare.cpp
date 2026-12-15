#include <arm_neon.h>
#include <arm_sme.h>
#include <sys/sysctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using Half=__fp16;
static void require(bool x,const std::string& why){if(!x)throw std::runtime_error(why);}
#include "pool.inc"
#include "kernels.inc"
static uint32_t bits(float x){return std::bit_cast<uint32_t>(x);}
static uint16_t bits(const Half& x){return std::bit_cast<uint16_t>(x);}
static uint64_t read_fpcr(){uint64_t value;__asm__ volatile("mrs %0, fpcr":"=r"(value));return value;}
static uint32_t rng=0x6931f02bu;
static uint32_t next(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static bool same(const std::vector<float>& a,const std::vector<float>& b){
    if(a.size()!=b.size())return false;
    for(size_t i=0;i<a.size();++i)if(bits(a[i])!=bits(b[i]))return false;
    return true;
}
struct Matrix {int rows;std::vector<Half> canonical,packed;std::vector<float> expected,output,after;};

// Payload ends exactly where an inaccessible page begins. The first page is
// also inaccessible; any unused leading accessible bytes are not an underread
// detector. This specifically exercises the end-of-buffer overread/write edge.
struct GuardedEnd {
    void* mapping=MAP_FAILED;size_t mapping_bytes=0;unsigned char* payload=nullptr;
    explicit GuardedEnd(size_t bytes){
        const long page_value=sysconf(_SC_PAGESIZE);require(page_value>0,"Cannot determine page size");
        const size_t page=size_t(page_value);
        require(bytes>0&&bytes<=std::numeric_limits<size_t>::max()-(page-1),"Invalid guarded allocation size");
        const size_t accessible=((bytes+page-1)/page)*page;
        require(accessible<=std::numeric_limits<size_t>::max()-2*page,"Guarded allocation overflow");
        mapping_bytes=accessible+2*page;
        mapping=mmap(nullptr,mapping_bytes,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0);
        require(mapping!=MAP_FAILED,"Guarded mmap failed");
        auto* body=static_cast<unsigned char*>(mapping)+page;
        if(mprotect(body,accessible,PROT_READ|PROT_WRITE)!=0){munmap(mapping,mapping_bytes);mapping=MAP_FAILED;throw std::runtime_error("Guarded mprotect failed");}
        payload=body+accessible-bytes;
    }
    ~GuardedEnd(){if(mapping!=MAP_FAILED)munmap(mapping,mapping_bytes);}
    GuardedEnd(const GuardedEnd&)=delete;GuardedEnd& operator=(const GuardedEnd&)=delete;
};

static size_t invalid_dimensions(){
    Half weight=Half(1);size_t rejected=0;
    struct Case {const Half* pointer;int rows,cols;};
    for(const Case c:{Case{nullptr,4,8},Case{&weight,0,8},Case{&weight,-4,8},
                     Case{&weight,4,0},Case{&weight,4,-8},Case{&weight,3,8},Case{&weight,4,7}}){
        bool caught=false;
        try{auto unused=pack_streaming_hidden(c.pointer,c.rows,c.cols);(void)unused;}
        catch(const std::runtime_error&){caught=true;}
        require(caught,"Invalid dimensions were not rejected before allocation/read");++rejected;
    }
    // Real dimensions are int. On this target, even the largest accepted
    // multiples cannot overflow size_t element/byte products. Do not attempt
    // that enormous allocation just to manufacture an overflow test.
    static_assert(sizeof(size_t)==8&&sizeof(int)==4&&sizeof(Half)==2);
    constexpr size_t max_rows=size_t(std::numeric_limits<int>::max()/4)*4;
    constexpr size_t max_cols=size_t(std::numeric_limits<int>::max()/8)*8;
    static_assert(max_rows<=std::numeric_limits<size_t>::max()/max_cols);
    static_assert(max_rows*max_cols<=std::numeric_limits<size_t>::max()/sizeof(Half));
    return rejected;
}

static size_t guarded_ranges(bool enabled,float sentinel){
    size_t cases=0;
    for(int cols:{8,1024,2048,3072})for(int rows:{4,8}){
        GuardedEnd input_storage(size_t(cols)*sizeof(float));
        GuardedEnd canonical_storage(size_t(rows)*cols*sizeof(Half));
        GuardedEnd packed_storage(size_t(rows)*cols*sizeof(Half));
        GuardedEnd output_storage(size_t(rows)*sizeof(float));
        auto* input=reinterpret_cast<float*>(input_storage.payload);
        auto* canonical=reinterpret_cast<Half*>(canonical_storage.payload);
        auto* packed=reinterpret_cast<Half*>(packed_storage.payload);
        auto* output=reinterpret_cast<float*>(output_storage.payload);
        for(int j=0;j<cols;++j)input[j]=float(j%17-8)/16.0f;
        for(size_t i=0;i<size_t(rows)*cols;++i)canonical[i]=Half(float(int(i%31)-15)/32.0f);
        const auto auxiliary=pack_streaming_hidden(canonical,rows,cols);
        std::memcpy(packed,auxiliary.data(),auxiliary.size()*sizeof(Half));
        const size_t begin=size_t(rows)-4,end=size_t(rows);
        std::vector<float> expected(rows,sentinel);
        dot4(input,canonical+begin*cols,cols,expected.data()+begin);
        for(int mode=0;mode<3;++mode){
            std::fill(output,output+rows,sentinel);
            const bool used=project_streaming_hidden_range(input,canonical,mode==2?nullptr:packed,
                cols,output,begin,end,enabled&&mode!=1);
            require(used==(enabled&&mode==0),"Guarded test did not take expected streaming/fallback path");
            for(int row=0;row<rows;++row)require(bits(output[row])==bits(expected[row]),"Guarded final-range output differs");
            ++cases;
        }
    }
    return cases;
}

int main(){try{
    const bool feature=streaming_hidden_supported();
    const bool enabled=feature&&streaming_hidden_has_16_lanes();
    const uint64_t original_fpcr=read_fpcr();
    size_t cases=0,jobs=0,streamed_ranges=0,fallback_ranges=0;
    const float sentinel=std::bit_cast<float>(0x4e123456u);
    const size_t invalid_shape_cases=invalid_dimensions();
    const size_t guard_page_cases=guarded_ranges(enabled,sentinel);
    const std::array<std::array<int,3>,4> layouts={{{4,4,4},{8,12,20},{28,36,44},{1024,1024,1024}}};
    for(int workers:{1,2,6,12,64}) {
        Pool pool(workers);
        for(int cols:{8,1024,2048,3072})for(const auto& shape:layouts)for(int pattern=0;pattern<3;++pattern){
            std::vector<float> input(cols+2,sentinel);
            for(int j=0;j<cols;++j){
                float value=float(int(next()%2049)-1024)/1024.0f;
                if(pattern==1)value=j%2?-0.0f:0.0f;
                if(pattern==2)value=std::bit_cast<float>(uint32_t((j%2?0x80000000u:0u)|(1u+next()%0x7fffffu)));
                input[1+j]=value;
            }
            const auto input_before=input;std::array<Matrix,3> matrices;size_t total=0;
            for(int s=0;s<3;++s){auto& m=matrices[s];m.rows=shape[s];total+=m.rows;
                m.canonical.resize(size_t(m.rows)*cols+2,Half(13));
                for(size_t i=1;i+1<m.canonical.size();++i){
                    m.canonical[i]=Half(float(int(next()%2049)-1024)/2048.0f);
                    if(pattern==2){const uint16_t raw=uint16_t((i%2?0x8000u:0u)|(1u+next()%0x3ffu));std::memcpy(&m.canonical[i],&raw,2);}
                }
                const auto packed=pack_streaming_hidden(m.canonical.data()+1,m.rows,cols);
                m.packed.resize(packed.size()+2,Half(13));
                std::memcpy(m.packed.data()+1,packed.data(),packed.size()*sizeof(Half));
                for(int row=0;row<m.rows;row+=4)for(int col=0;col<cols;col+=8)for(int r=0;r<4;++r)for(int k=0;k<4;++k){
                    const size_t p=1+size_t(row)*cols+size_t(col/8)*32+r*8+k*2;
                    require(bits(m.packed[p])==bits(m.canonical[1+size_t(row+r)*cols+col+k]),"Packed low roundtrip differs");
                    require(bits(m.packed[p+1])==bits(m.canonical[1+size_t(row+r)*cols+col+4+k]),"Packed high roundtrip differs");
                }
                m.expected.assign(m.rows+2,sentinel);m.output=m.expected;m.after=m.expected;
            }
            const auto before=matrices;
            auto neon_job=[&](bool after){
                pool.run(total,[&](size_t begin,size_t end,int){size_t offset=0;
                    for(auto& m:matrices){const size_t limit=offset+m.rows,first=std::max(begin,offset),last=std::min(end,limit);
                        float* output=(after?m.after:m.expected).data()+1;size_t i=first;
                        for(;i+4<=last;i+=4)dot4(input.data()+1,m.canonical.data()+1+(i-offset)*cols,cols,output+i-offset);
                        for(;i<last;++i)output[i-offset]=dot(input.data()+1,m.canonical.data()+1+(i-offset)*cols,cols);
                        offset=limit;
                    }
                    require(read_fpcr()==original_fpcr,"Worker FPCR differs after ordinary NEON");
                });++jobs;
            };
            neon_job(false);
            for(int mode=0;mode<3;++mode){
                // mode0 real supported path; mode1 explicit feature-disable;
                // mode2 absent auxiliary pack. No fake vector-length success.
                for(auto& m:matrices){std::fill(m.output.begin(),m.output.end(),sentinel);std::fill(m.after.begin(),m.after.end(),sentinel);}
                std::vector<size_t> streams(workers),fallbacks(workers);
                pool.run(total,[&](size_t begin,size_t end,int worker){size_t offset=0;
                    for(auto& m:matrices){const size_t limit=offset+m.rows,first=std::max(begin,offset),last=std::min(end,limit);
                        if(first<last){
                            const bool used=project_streaming_hidden_range(input.data()+1,m.canonical.data()+1,
                                mode==2?nullptr:m.packed.data()+1,cols,m.output.data()+1,first-offset,last-offset,enabled&&mode!=1);
                            if(used)++streams[worker];else ++fallbacks[worker];
                            require(!used||(mode==0&&enabled),"Fallback mode unexpectedly streamed");
                        }
                        offset=limit;
                    }
                    require(read_fpcr()==original_fpcr,"Worker FPCR differs after streaming range");
                });++jobs;
                for(size_t n:streams)streamed_ranges+=n;for(size_t n:fallbacks)fallback_ranges+=n;
                for(const auto& m:matrices)require(same(m.output,m.expected),"Pool streaming/fallback output differs");
                neon_job(true);
                for(const auto& m:matrices)require(same(m.after,m.expected),"Ordinary NEON after streaming differs");
            }
            require(same(input,input_before),"Input or sentinels changed");
            for(int s=0;s<3;++s){const auto& m=matrices[s];
                for(size_t i=0;i<m.canonical.size();++i)require(bits(m.canonical[i])==bits(before[s].canonical[i]),"Canonical weight/sentinel changed");
                for(size_t i=0;i<m.packed.size();++i)require(bits(m.packed[i])==bits(before[s].packed[i]),"Packed weight/sentinel changed");
            }
            ++cases;
        }
    }
    require(!enabled||streamed_ranges>0,"Supported test executed no streaming ranges");
    require(fallback_ranges>0,"No fallback exercised");
    require(read_fpcr()==original_fpcr,"Coordinator FPCR changed");
    std::printf("{\"passed\":true,\"streaming_enabled\":%s,\"cases\":%zu,\"pool_jobs\":%zu,\"streamed_ranges\":%zu,\"fallback_ranges\":%zu,\"guard_page_cases\":%zu,\"invalid_shape_cases\":%zu,\"size_t_overflow_unreachable_for_positive_int_dimensions\":true,\"forced_wrong_vl_tested\":false,\"fpcr\":%llu,\"scope\":\"actual Pool plus guarded-end range correctness; no model or performance evidence\"}\n",enabled?"true":"false",cases,jobs,streamed_ranges,fallback_ranges,guard_page_cases,invalid_shape_cases,(unsigned long long)original_fpcr);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"streaming Pool comparison failed: %s\n",e.what());return 1;}}
