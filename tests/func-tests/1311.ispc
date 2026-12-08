#include "test_static.isph"
// rule: skip on arch=xe64
// #1311: loads through a varying pointer under a mask in which lane 0 is off.
// The optimizer turns ptr + offsets[i] into a gather with base 0 and the
// whole addresses as offsets. A lane that is off must not load the base, which
// is the null pointer here.

struct Vec3f {
    float x;
    float y;
    float z;
};

#define N 256

// The number of iterations of each lane: lane 0 does none, so it is off in the
// whole loop.
static inline int iterations() { return min((int)programIndex, 15) * 16; }

noinline float run(uniform int64 ptrs[], uniform int offsets[]) {
    uniform int8 *varying ptr = (uniform int8 * varying) ptrs[programIndex];
    int n = iterations();
    float sum = 0;
    for (int i1 = 0; i1 < n; ++i1) {
        // Lane 0 is off: its i0 would be -1.
        int i0 = (i1 == 0) ? n - 1 : i1 - 1;
        #pragma ignore warning(perf)
        Vec3f v0 = *((uniform Vec3f * varying)(ptr + offsets[i0]));
        #pragma ignore warning(perf)
        Vec3f v1 = *((uniform Vec3f * varying)(ptr + offsets[i1]));
        sum += v0.x + v1.x;
    }
    return sum;
}

task void f_f(uniform float RET[], uniform float aFOO[]) {
    uniform Vec3f data[N];
    uniform int offsets[N];
    for (uniform int i = 0; i < N; ++i) {
        data[i].x = data[i].y = data[i].z = i;
        offsets[i] = i * sizeof(uniform Vec3f);
    }
    uniform int64 ptrs[programCount];
    for (uniform int i = 0; i < programCount; ++i)
        ptrs[i] = (uniform int64)(&data[0]);
    RET[programIndex] = run(ptrs, offsets);
}

// The sum over i1 < n of i1 and of i0 is n * (n - 1).
task void result(uniform float RET[]) {
    int n = iterations();
    RET[programIndex] = n * (n - 1);
}
