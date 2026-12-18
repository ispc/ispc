// A direct pseudo gather may take a scale that is known only at run time.
// The lanes of programIndex scaled by it aren't the same, so the gather
// stays; offsets that are the same in every lane are the same scaled by any
// value, and the gather is a broadcast. The factored forms keep their
// offsets: a constant moved out of them goes into the delta multiplied by the
// scale.

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s --check-prefixes=CHECK,FACTORED
// RUN: %{ispc} %s --target=avx2-i32x8 --addressing=64 --nowrap -O2 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s --check-prefixes=CHECK,FACTORED
// RUN: %{ispc} %s --target=sse4-i32x4 --arch=x86 --nowrap -O2 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s --check-prefixes=CHECK,FACTORED
// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O0 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s --check-prefix=FACTORED

// REQUIRES: X86_ENABLED && !MACOS_HOST

// CHECK-NOT: {{ }}lanes{{.*}} __pseudo_gather_base_offsets32_i32 -> gs-to-load-store
// CHECK: {{ }}lanes@{{[0-9]+}}:{{.*}} __pseudo_gather_base_offsets32_i32 -> keep
// CHECK-NOT: {{ }}lanes{{.*}} __pseudo_gather_base_offsets32_i32 -> gs-to-load-store
export void lanes(uniform int8 p[], uniform int scale, uniform int out[]) {
    out[programIndex] = __pseudo_gather_base_offsets32_i32(p, scale, programIndex, (uniform uint32)-1);
}

// CHECK: {{ }}same@{{[0-9]+}}:{{.*}} __pseudo_gather_base_offsets32_i32 -> gs-to-load-store: broadcast
export void same(uniform int8 p[], uniform int scale, uniform int k, uniform int out[]) {
    out[programIndex] = __pseudo_gather_base_offsets32_i32(p, scale, k, (uniform uint32)-1);
}

// FACTORED: {{ }}factored64@{{[0-9]+}}:{{.*}} __pseudo_gather_factored_base_offsets64_i32 -> keep
export void factored64(uniform int8 p[], uniform int scale, uniform int out[]) {
    out[programIndex] =
        __pseudo_gather_factored_base_offsets64_i32(p, (int64)programIndex, scale, 0ll, (uniform uint32)-1);
}

// FACTORED: {{ }}factored32@{{[0-9]+}}:{{.*}} __pseudo_gather_factored_base_offsets32_i32 -> keep
export void factored32(uniform int8 p[], uniform int scale, uniform int out[]) {
    out[programIndex] = __pseudo_gather_factored_base_offsets32_i32(p, programIndex + 3, scale, 0, (uniform uint32)-1);
}

// FACTORED: {{ }}scatter64@{{[0-9]+}}:{{.*}} __pseudo_scatter_factored_base_offsets64_i32 -> keep
export void scatter64(uniform int8 p[], uniform int scale) {
    __pseudo_scatter_factored_base_offsets64_i32(p, (int64)programIndex, scale, 0ll, programIndex, (uniform uint32)-1);
}
