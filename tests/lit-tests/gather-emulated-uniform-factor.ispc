// An emulated gather with pointer-width offsets takes the element size into a
// uniform factor of the index, so that p[src[k] * b] multiplies b by 4 once
// instead of each lane by 4. A plain index keeps the scale, which the address
// of each lane takes for free (3985-2.ispc).

// RUN: %{ispc} %s --arch=aarch64 --target=neon-i32x8 --addressing=64 -O2 --nowrap --woff --dump-memory-plans --emit-llvm-text -o - 2>&1 | FileCheck %s
// RUN: %{ispc} %s --arch=aarch64 --target=neon-i32x8 --addressing=64 -O2 --nowrap --woff --dump-memory-plans -o /dev/null 2>&1 | FileCheck %s --check-prefix=PLAN

// REQUIRES: ARM_ENABLED

// CHECK: memory-plan: {{.*}} __pseudo_gather_i32 -> gs-to-based: based __pseudo_gather_factored_base_offsets64_i32 scale=1 offsets=i64
// CHECK-LABEL: define {{.*}}@product___
// CHECK: shl <8 x i64> %b_load_broadcast, <i64 2,
// CHECK: mul <8 x i64> %{{.*}}, %factor
// CHECK-NOT: splat (i64 2)
// CHECK: ret void
export void product(uniform int p[], uniform int out[], uniform int64 b, uniform int64 src[]) {
    foreach (k = 0 ... 1024) {
        out[k] = p[src[k] * b];
    }
}

// Two gathers through the same product both take the element size into its
// uniform factor: the product isn't needed then.
// PLAN: gather-emulated-uniform-factor.ispc:[[#@LINE+5]]:18 {{.*}} __pseudo_gather_i32 -> gs-to-based: based __pseudo_gather_factored_base_offsets64_i32 scale=1 offsets=i64
// PLAN: gather-emulated-uniform-factor.ispc:[[#@LINE+4]]:25 {{.*}} __pseudo_gather_i32 -> gs-to-based: based __pseudo_gather_factored_base_offsets64_i32 scale=1 offsets=i64
export void shared(uniform int p[], uniform int q[], uniform int out[], uniform int64 b, uniform int64 src[]) {
    foreach (k = 0 ... 1024) {
        int64 i = src[k] * b;
        out[k] = p[i] + q[i];
    }
}

// A product that is also used otherwise stays, and the gather keeps the scale.
// PLAN: gather-emulated-uniform-factor.ispc:[[#@LINE+4]]:18 {{.*}} __pseudo_gather_i32 -> gs-to-based: based __pseudo_gather_factored_base_offsets64_i32 scale=4 offsets=i64
export void other_use(uniform int p[], uniform int out[], uniform int64 b, uniform int64 src[]) {
    foreach (k = 0 ... 1024) {
        int64 i = src[k] * b;
        out[k] = p[i] + (int)i;
    }
}
