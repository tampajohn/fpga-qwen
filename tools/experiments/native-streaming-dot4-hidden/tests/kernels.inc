float dot(const float* x,const Half* w,int n) {
    float32x4_t a=vdupq_n_f32(0),b=a;
    for(int j=0;j<n;j+=8) {
        const float16x8_t wh=vld1q_f16(w+j);
        a=vfmaq_f32(a,vld1q_f32(x+j),vcvt_f32_f16(vget_low_f16(wh)));
        b=vfmaq_f32(b,vld1q_f32(x+j+4),vcvt_f32_f16(vget_high_f16(wh)));
    }
    return vaddvq_f32(vaddq_f32(a,b));
}
// Four independent rows share activation loads while retaining exactly the
// scalar-row kernel's two accumulators, increasing-j FMA order and reduction.
// Call only where four complete rows lie in the same matrix and worker slice.
void dot4(const float* x,const Half* w,int n,float* y) {
    float32x4_t a0=vdupq_n_f32(0),b0=a0,a1=a0,b1=a0,a2=a0,b2=a0,a3=a0,b3=a0;
    for(int j=0;j<n;j+=8) {
        const float32x4_t xl=vld1q_f32(x+j),xh=vld1q_f32(x+j+4);
        const float16x8_t w0=vld1q_f16(w+j),w1=vld1q_f16(w+n+j),w2=vld1q_f16(w+2*n+j),w3=vld1q_f16(w+3*n+j);
        a0=vfmaq_f32(a0,xl,vcvt_f32_f16(vget_low_f16(w0)));
        b0=vfmaq_f32(b0,xh,vcvt_f32_f16(vget_high_f16(w0)));
        a1=vfmaq_f32(a1,xl,vcvt_f32_f16(vget_low_f16(w1)));
        b1=vfmaq_f32(b1,xh,vcvt_f32_f16(vget_high_f16(w1)));
        a2=vfmaq_f32(a2,xl,vcvt_f32_f16(vget_low_f16(w2)));
        b2=vfmaq_f32(b2,xh,vcvt_f32_f16(vget_high_f16(w2)));
        a3=vfmaq_f32(a3,xl,vcvt_f32_f16(vget_low_f16(w3)));
        b3=vfmaq_f32(b3,xh,vcvt_f32_f16(vget_high_f16(w3)));
    }
    y[0]=vaddvq_f32(vaddq_f32(a0,b0));y[1]=vaddvq_f32(vaddq_f32(a1,b1));
    y[2]=vaddvq_f32(vaddq_f32(a2,b2));y[3]=vaddvq_f32(vaddq_f32(a3,b3));
}
// Fixed independent SME candidate. No ZA, approximate arithmetic, or composition.
bool streaming_hidden_supported() {
    int supported=0;size_t length=sizeof(supported);
    return sysctlbyname("hw.optional.arm.FEAT_SME",&supported,&length,nullptr,0)==0 && supported!=0;
}
__arm_locally_streaming __attribute__((noinline))
bool streaming_hidden_has_16_lanes() {return svcntw()==16;}

// Exact halfword bits: [rowblock4][columnblock8][row4][low/high interleave].
std::vector<Half> pack_streaming_hidden(const Half* canonical,int rows,int cols) {
    require(canonical!=nullptr && rows>0 && cols>0 && rows%4==0 && cols%8==0,"Invalid streaming pack dimensions");
    const size_t nr=static_cast<size_t>(rows),nc=static_cast<size_t>(cols);
    require(nr<=std::numeric_limits<size_t>::max()/nc,"Streaming pack element overflow");
    const size_t count=nr*nc;std::vector<Half> result;
    require(count<=std::numeric_limits<size_t>::max()/sizeof(Half) && count<=result.max_size(),"Streaming pack allocation overflow");
    result.resize(count);
    for(size_t row=0;row<nr;row+=4)for(size_t col=0;col<nc;col+=8)
        for(size_t r=0;r<4;++r)for(size_t k=0;k<4;++k) {
            const size_t destination=row*nc+(col/8)*32+r*8+k*2;
            std::memcpy(result.data()+destination,canonical+(row+r)*nc+col+k,sizeof(Half));
            std::memcpy(result.data()+destination+1,canonical+(row+r)*nc+col+4+k,sizeof(Half));
        }
    return result;
}

// One transition pair for the entire aligned MATRIX-LOCAL worker/matrix range.
// Returns false before any output write when this worker's streaming VL differs.
__arm_locally_streaming __attribute__((noinline))
bool project_streaming_aligned(const float* input,const Half* packed,int cols,
                               float* output,size_t begin,size_t end) {
    if(svcntw()!=16)return false;
    const svbool_t pg=svptrue_b32();
    alignas(64) float reduced[16];
    for(size_t row=begin;row<end;row+=4) {
        svfloat32_t a=svdup_f32(0.0f),b=svdup_f32(0.0f);
        const Half* weights=packed+row*cols;
        for(int j=0;j<cols;j+=8) {
            const svfloat16_t w=svld1_f16(svptrue_b16(),weights+size_t(j/8)*32);
            const svfloat32_t low=svcvt_f32_f16_x(pg,w),high=svcvtlt_f32_f16_x(pg,w);
            a=svmla_f32_m(pg,a,svld1rq_f32(pg,input+j),low);
            b=svmla_f32_m(pg,b,svld1rq_f32(pg,input+j+4),high);
        }
        svst1_f32(pg,reduced,svadd_f32_x(pg,a,b));
        for(int r=0;r<4;++r)
            output[row+r]=(reduced[4*r]+reduced[4*r+1])+(reduced[4*r+2]+reduced[4*r+3]);
    }
    return true;
}

// No output aliases input or weights. Disabled/unsupported execution retains
// the original slice grouping. On success only scalar seams follow the stream.
bool project_streaming_hidden_range(const float* input,const Half* canonical,const Half* packed,
                                    int cols,float* output,size_t begin,size_t end,bool enabled) {
    if(begin>=end)return false;
    const size_t aligned_begin=begin+(4-begin%4)%4,aligned_end=end-end%4;
    if(enabled && packed!=nullptr && aligned_begin<aligned_end &&
       project_streaming_aligned(input,packed,cols,output,aligned_begin,aligned_end)) {
        for(size_t row=begin;row<aligned_begin;++row)output[row]=dot(input,canonical+row*cols,cols);
        for(size_t row=aligned_end;row<end;++row)output[row]=dot(input,canonical+row*cols,cols);
        return true;
    }
    size_t row=begin;
    for(;row+4<=end;row+=4)dot4(input,canonical+row*cols,cols,output+row);
    for(;row<end;++row)output[row]=dot(input,canonical+row*cols,cols);
    return false;
}

