#include <arm_sme.h>
#include <sys/sysctl.h>
#include <cstdio>

__arm_locally_streaming __attribute__((noinline))
unsigned probe(const float* a, const float* b, float* out) {
    const unsigned lanes = svcntw();
    if (lanes > 64) return lanes;
    const svbool_t pg = svptrue_b32();
    const svfloat32_t value = svmla_f32_m(pg, svdup_f32(1.0f),
                                         svld1_f32(pg, a), svld1_f32(pg, b));
    svst1_f32(pg, out, value);
    return lanes;
}

int main() {
    int supported = 0;
    size_t length = sizeof(supported);
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &supported, &length, nullptr, 0)
            || !supported) return 2;
    float a[64], b[64], out[64]{};
    for (unsigned i = 0; i < 64; ++i) { a[i] = float(i + 1); b[i] = 0.5f; }
    const unsigned lanes = probe(a, b, out);
    bool passed = lanes > 0 && lanes <= 64;
    for (unsigned i = 0; passed && i < lanes; ++i)
        passed = out[i] == 1.0f + float(i + 1) * 0.5f;
    std::printf("{\"passed\":%s,\"streaming_f32_lanes\":%u,\"scope\":\"capability only; no model or performance evidence\"}\n",
                passed ? "true" : "false", lanes);
    return passed ? 0 : 1;
}
