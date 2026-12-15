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
// Eight hidden-projection rows share activation loads, retaining each row's
// two accumulators, increasing-column FMA order and original reduction.
void dot8_hidden(const float* x,const Half* w,int n,float* y) {
    float32x4_t a0=vdupq_n_f32(0),b0=a0;
    float32x4_t a1=vdupq_n_f32(0),b1=a1;
    float32x4_t a2=vdupq_n_f32(0),b2=a2;
    float32x4_t a3=vdupq_n_f32(0),b3=a3;
    float32x4_t a4=vdupq_n_f32(0),b4=a4;
    float32x4_t a5=vdupq_n_f32(0),b5=a5;
    float32x4_t a6=vdupq_n_f32(0),b6=a6;
    float32x4_t a7=vdupq_n_f32(0),b7=a7;
    for(int j=0;j<n;j+=8) {
        const float32x4_t xl=vld1q_f32(x+j),xh=vld1q_f32(x+j+4);
        {
            const float16x8_t wh=vld1q_f16(w+0*n+j);
            a0=vfmaq_f32(a0,xl,vcvt_f32_f16(vget_low_f16(wh)));
            b0=vfmaq_f32(b0,xh,vcvt_f32_f16(vget_high_f16(wh)));
        }
        {
            const float16x8_t wh=vld1q_f16(w+1*n+j);
            a1=vfmaq_f32(a1,xl,vcvt_f32_f16(vget_low_f16(wh)));
            b1=vfmaq_f32(b1,xh,vcvt_f32_f16(vget_high_f16(wh)));
        }
        {
            const float16x8_t wh=vld1q_f16(w+2*n+j);
            a2=vfmaq_f32(a2,xl,vcvt_f32_f16(vget_low_f16(wh)));
            b2=vfmaq_f32(b2,xh,vcvt_f32_f16(vget_high_f16(wh)));
        }
        {
            const float16x8_t wh=vld1q_f16(w+3*n+j);
            a3=vfmaq_f32(a3,xl,vcvt_f32_f16(vget_low_f16(wh)));
            b3=vfmaq_f32(b3,xh,vcvt_f32_f16(vget_high_f16(wh)));
        }
        {
            const float16x8_t wh=vld1q_f16(w+4*n+j);
            a4=vfmaq_f32(a4,xl,vcvt_f32_f16(vget_low_f16(wh)));
            b4=vfmaq_f32(b4,xh,vcvt_f32_f16(vget_high_f16(wh)));
        }
        {
            const float16x8_t wh=vld1q_f16(w+5*n+j);
            a5=vfmaq_f32(a5,xl,vcvt_f32_f16(vget_low_f16(wh)));
            b5=vfmaq_f32(b5,xh,vcvt_f32_f16(vget_high_f16(wh)));
        }
        {
            const float16x8_t wh=vld1q_f16(w+6*n+j);
            a6=vfmaq_f32(a6,xl,vcvt_f32_f16(vget_low_f16(wh)));
            b6=vfmaq_f32(b6,xh,vcvt_f32_f16(vget_high_f16(wh)));
        }
        {
            const float16x8_t wh=vld1q_f16(w+7*n+j);
            a7=vfmaq_f32(a7,xl,vcvt_f32_f16(vget_low_f16(wh)));
            b7=vfmaq_f32(b7,xh,vcvt_f32_f16(vget_high_f16(wh)));
        }
    }
    y[0]=vaddvq_f32(vaddq_f32(a0,b0));
    y[1]=vaddvq_f32(vaddq_f32(a1,b1));
    y[2]=vaddvq_f32(vaddq_f32(a2,b2));
    y[3]=vaddvq_f32(vaddq_f32(a3,b3));
    y[4]=vaddvq_f32(vaddq_f32(a4,b4));
    y[5]=vaddvq_f32(vaddq_f32(a5,b5));
    y[6]=vaddvq_f32(vaddq_f32(a6,b6));
    y[7]=vaddvq_f32(vaddq_f32(a7,b7));
}

