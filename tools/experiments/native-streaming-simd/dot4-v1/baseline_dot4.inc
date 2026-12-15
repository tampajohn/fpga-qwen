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
