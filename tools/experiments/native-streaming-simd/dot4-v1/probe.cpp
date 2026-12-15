#include <arm_neon.h>
#include <arm_sme.h>
#include <sys/sysctl.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using Half=__fp16;
#include "baseline_dot4.inc"

static uint32_t bits(float x){return std::bit_cast<uint32_t>(x);}
static void set_half_bits(Half& out,uint16_t x){std::memcpy(&out,&x,sizeof(x));}
static uint16_t bits(const Half& x){return std::bit_cast<uint16_t>(x);}
static uint64_t fpcr(){uint64_t x;__asm__ volatile("mrs %0, fpcr":"=r"(x));return x;}
static void require(bool x,const char* reason){if(!x)throw std::runtime_error(reason);}
static uint32_t rng=0x713ad62bu;
static uint32_t next(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}

// Pointer/scalar ABI only. No SVE values cross the streaming boundary.
__arm_locally_streaming __attribute__((noinline))
static unsigned streaming_lanes(uint64_t* control){
    uint64_t value;__asm__ volatile("mrs %0, fpcr":"=r"(value));*control=value;
    return svcntw();
}

// Convert one complete 32-halfword tile. Tests check the claimed even/odd
// mapping against independent NEON widening, including every half encoding.
__arm_locally_streaming __attribute__((noinline))
static bool convert_tile(const Half* packed,float* even,float* odd){
    if(svcntw()!=16)return false;
    const svfloat16_t w=svld1_f16(svptrue_b16(),packed);
    const svbool_t pg=svptrue_b32();
    svst1_f32(pg,even,svcvt_f32_f16_x(pg,w));
    svst1_f32(pg,odd,svcvtlt_f32_f16_x(pg,w));
    return true;
}

__arm_locally_streaming __attribute__((noinline))
static bool replication(const float* x,float* low,float* high){
    if(svcntw()!=16)return false;
    const svbool_t pg=svptrue_b32();
    svst1_f32(pg,low,svld1rq_f32(pg,x));
    svst1_f32(pg,high,svld1rq_f32(pg,x+4));
    return true;
}

__arm_locally_streaming __attribute__((noinline))
static bool reduction(const float* a,const float* b,float* out){
    if(svcntw()!=16)return false;
    const svbool_t pg=svptrue_b32();
    alignas(64) float s[16];
    svst1_f32(pg,s,svadd_f32_x(pg,svld1_f32(pg,a),svld1_f32(pg,b)));
    for(int r=0;r<4;++r)out[r]=(s[4*r]+s[4*r+1])+(s[4*r+2]+s[4*r+3]);
    return true;
}

// Exactly two 16-lane chains = original low/high four-lane chains for four rows.
// Optional captures expose final partial accumulators without changing them.
__arm_locally_streaming __attribute__((noinline))
static bool streaming_dot4(const float* x,const Half* packed,int n,float* y,
                           float* capture_a,float* capture_b){
    if(svcntw()!=16)return false;
    const svbool_t pg=svptrue_b32();
    svfloat32_t a=svdup_f32(0.0f),b=svdup_f32(0.0f);
    for(int j=0;j<n;j+=8){
        const svfloat16_t w=svld1_f16(svptrue_b16(),packed+size_t(j/8)*32);
        const svfloat32_t wl=svcvt_f32_f16_x(pg,w),wh=svcvtlt_f32_f16_x(pg,w);
        a=svmla_f32_m(pg,a,svld1rq_f32(pg,x+j),wl);
        b=svmla_f32_m(pg,b,svld1rq_f32(pg,x+j+4),wh);
    }
    svst1_f32(pg,capture_a,a);svst1_f32(pg,capture_b,b);
    alignas(64) float s[16];svst1_f32(pg,s,svadd_f32_x(pg,a,b));
    for(int r=0;r<4;++r)y[r]=(s[4*r]+s[4*r+1])+(s[4*r+2]+s[4*r+3]);
    return true;
}

static void reference_partials(const float* x,const Half* w,int n,float* a,float* b){
    for(int r=0;r<4;++r){
        float32x4_t lo=vdupq_n_f32(0.0f),hi=lo;
        for(int j=0;j<n;j+=8){
            const float16x8_t v=vld1q_f16(w+size_t(r)*n+j);
            lo=vfmaq_f32(lo,vld1q_f32(x+j),vcvt_f32_f16(vget_low_f16(v)));
            hi=vfmaq_f32(hi,vld1q_f32(x+j+4),vcvt_f32_f16(vget_high_f16(v)));
        }
        vst1q_f32(a+4*r,lo);vst1q_f32(b+4*r,hi);
    }
}

int main(){try{
    int supported=0;size_t length=sizeof(supported);
    if(sysctlbyname("hw.optional.arm.FEAT_SME",&supported,&length,nullptr,0)||!supported){
        std::puts("{\"passed\":false,\"unsupported\":\"SME unavailable\"}");return 2;
    }
    const uint64_t before=fpcr();uint64_t streaming_control=0;
    const unsigned lanes=streaming_lanes(&streaming_control);
    if(lanes!=16){std::printf("{\"passed\":false,\"unsupported_lanes\":%u}\n",lanes);return 2;}
    require(before==streaming_control&&fpcr()==before,"FPCR differs across streaming boundary");

    size_t finite=0,infinities=0,nans=0,nan_payload_differences=0;
    for(unsigned base=0;base<65536;base+=32){
        Half packed[32];float original[32],even[16],odd[16];
        for(unsigned i=0;i<32;++i)set_half_bits(packed[i],uint16_t(base+i));
        for(int i=0;i<32;i+=8){const float16x8_t h=vld1q_f16(packed+i);
            vst1q_f32(original+i,vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(original+i+4,vcvt_f32_f16(vget_high_f16(h)));}
        require(convert_tile(packed,even,odd),"Unexpected streaming vector length in conversion");
        for(unsigned i=0;i<32;++i){
            const unsigned raw=base+i;const float actual=i%2?odd[i/2]:even[i/2];
            if((raw&0x7c00u)!=0x7c00u){++finite;require(bits(actual)==bits(original[i]),"Finite FP16 conversion differs");}
            else if((raw&0x3ffu)==0){++infinities;require(bits(actual)==bits(original[i]),"Infinity conversion differs");}
            else {++nans;require(std::isnan(actual)&&std::isnan(original[i]),"NaN classification differs");
                if(bits(actual)!=bits(original[i]))++nan_payload_differences;}
        }
    }
    {float x[8]={1,2,4,8,-1,-2,-4,-8},a[16],b[16];
        require(replication(x,a,b),"Unexpected streaming vector length in replication");
        for(int i=0;i<16;++i){require(bits(a[i])==bits(x[i%4]),"Low replication mapping differs");
            require(bits(b[i])==bits(x[4+i%4]),"High replication mapping differs");}}

    size_t reduction_cases=0;
    const float special[]={0.0f,-0.0f,0x1p24f,-0x1p24f,1.0f,-1.0f,0x1p-149f,-0x1p-149f,0x1p-126f,-0x1p-126f,0.25f,-0.25f};
    for(int c=0;c<256;++c){float a[16],b[16],expected[4],actual[4];
        for(int i=0;i<16;++i){a[i]=special[c<12?unsigned((c+i)%12):next()%12];b[i]=special[c<12?unsigned((c*7+i*3)%12):next()%12];}
        for(int r=0;r<4;++r)expected[r]=vaddvq_f32(vaddq_f32(vld1q_f32(a+4*r),vld1q_f32(b+4*r)));
        require(reduction(a,b,actual),"Unexpected streaming vector length in reduction");
        for(int r=0;r<4;++r)require(bits(actual[r])==bits(expected[r]),"Pairwise reduction differs");
        ++reduction_cases;
    }

    size_t kernel_cases=0;
    for(int n:{8,1024,2048,3072})for(int pattern=0;pattern<6;++pattern)for(int rep=0;rep<8;++rep){
        const float sentinel=std::bit_cast<float>(0x4e123456u);
        std::vector<float> input(n+2,sentinel);
        std::vector<Half> weights(size_t(4)*n+2,Half(13)),packed(size_t(4)*n+2,Half(13));
        for(int j=0;j<n;++j){float x=float(int(next()%2049)-1024)/1024.0f;
            if(pattern==1)x=j%2?-0.0f:0.0f;
            if(pattern==2)x=std::bit_cast<float>(uint32_t((j%2?0x80000000u:0u)|(1u+next()%0x7fffffu)));
            if(pattern==3)x=j%2?-1.0f:1.0f;
            if(pattern==4)x=special[(j+rep)%12];
            if(pattern==5)x=float((j+rep)%17-8)/16.0f;
            input[1+j]=x;}
        for(int r=0;r<4;++r)for(int j=0;j<n;++j){Half w=Half(float(int(next()%2049)-1024)/2048.0f);
            if(pattern==2)set_half_bits(w,uint16_t((j%2?0x8000u:0u)|(1u+next()%0x3ffu)));
            if(pattern==3)w=Half((j+r)%2?-1.0f:1.0f);
            if(pattern==4){const uint16_t edge[]={0,0x8000,1,0x8001,0x3ff,0x83ff,0x400,0x8400,0x7bff,0xfbff,0x3c00,0xbc00};set_half_bits(w,edge[(j+r+rep)%12]);}
            if(pattern==5)w=Half(float((r*7+j+rep)%31-15)/32.0f);
            weights[1+size_t(r)*n+j]=w;}
        for(int j=0;j<n;j+=8)for(int r=0;r<4;++r)for(int k=0;k<4;++k){
            const size_t dest=1+size_t(j/8)*32+r*8+k*2;
            packed[dest]=weights[1+size_t(r)*n+j+k];packed[dest+1]=weights[1+size_t(r)*n+j+4+k];}
        for(int j=0;j<n;j+=8)for(int r=0;r<4;++r)for(int k=0;k<4;++k){
            const size_t dest=1+size_t(j/8)*32+r*8+k*2;
            require(bits(packed[dest])==bits(weights[1+size_t(r)*n+j+k]),"Packed low halfword differs");
            require(bits(packed[dest+1])==bits(weights[1+size_t(r)*n+j+4+k]),"Packed high halfword differs");}
        const auto original_input=input;const auto original_weights=weights;const auto original_packed=packed;
        float expected[4],actual[6]={sentinel,0,0,0,0,sentinel},a[16],b[16],refa[16],refb[16];
        dot4(input.data()+1,weights.data()+1,n,expected);
        reference_partials(input.data()+1,weights.data()+1,n,refa,refb);
        require(streaming_dot4(input.data()+1,packed.data()+1,n,actual+1,a,b),"Unexpected streaming vector length in dot4");
        for(int i=0;i<16;++i){require(bits(a[i])==bits(refa[i]),"Low accumulator differs");require(bits(b[i])==bits(refb[i]),"High accumulator differs");}
        for(int r=0;r<4;++r)require(bits(actual[r+1])==bits(expected[r]),"Final dot4 output differs");
        require(bits(actual[0])==bits(sentinel)&&bits(actual[5])==bits(sentinel),"Output sentinel changed");
        for(size_t i=0;i<input.size();++i)require(bits(input[i])==bits(original_input[i]),"Input changed");
        for(size_t i=0;i<weights.size();++i)require(bits(weights[i])==bits(original_weights[i]),"Canonical weights changed");
        for(size_t i=0;i<packed.size();++i)require(bits(packed[i])==bits(original_packed[i]),"Packed weights changed");
        ++kernel_cases;
    }
    require(fpcr()==before,"FPCR changed after tests");
    std::printf("{\"passed\":true,\"streaming_f32_lanes\":%u,\"fpcr\":%llu,\"finite_conversions\":%zu,\"infinity_conversions\":%zu,\"nan_classifications\":%zu,\"nan_payload_differences\":%zu,\"reduction_cases\":%zu,\"kernel_cases\":%zu,\"scope\":\"standalone single-thread semantics only; no Pool/model/performance evidence\"}\n",lanes,(unsigned long long)before,finite,infinities,nans,nan_payload_differences,reduction_cases,kernel_cases);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"streaming-dot4-v1 failed: %s\n",e.what());return 1;}}
