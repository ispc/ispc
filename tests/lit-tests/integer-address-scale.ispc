// Varying pointers made from integers: the based form takes a scale and 32-bit
// offsets only where they are exact. A product of a narrow index is not split
// across its sign extension unless it can't wrap, a 64-bit multiplier is not
// truncated to its low bits, a sum of two 32-bit values is not taken as a
// 32-bit value, no scale is taken through another cast, a constant is not
// split off across a sign extension of a sum that may wrap, of a product of
// sums or of a sum that regrouping makes wrap, and a constant part that
// doesn't fit in 32 bits is not truncated.

// RUN: %{ispc} %s --target=avx2-i32x8 --addressing=32 --nowrap -O2 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s

// REQUIRES: X86_ENABLED

// The int8 product x * 6 wraps at 8 bits: no scale is taken out of it.
// CHECK: integer-address-scale.ispc:[[#@LINE+3]]:{{.*}} -> gs-to-based: based __pseudo_gather_base_offsets{{32|64}}_i8 scale=1
unmasked int8 narrow_product(uniform uintptr_t b[], int x) {
    uniform int8 *varying p = (uniform int8 *varying)(b[0] + (int64)(int8)(x * 6));
    return *p;
}

// CHECK: integer-address-scale.ispc:[[#@LINE+3]]:{{.*}} -> gs-to-based: based __pseudo_gather_base_offsets64_i32 scale=1 offsets=i64
unmasked int wide_sum(uniform uintptr_t b[], int x, int y) {
    uniform int *varying p = (uniform int *varying)(b[0] + (int64)x + (int64)y);
    return *p;
}

// CHECK: integer-address-scale.ispc:[[#@LINE+3]]:{{.*}} -> gs-to-based: based __pseudo_gather_base_offsets64_i32 scale=1 offsets=i64
unmasked int wide_multiplier(uniform uintptr_t b[], int x) {
    uniform int *varying p = (uniform int *varying)(b[0] + 0x100000004ll * (int64)x);
    return *p;
}

// CHECK: integer-address-scale.ispc:[[#@LINE+3]]:{{.*}} -> gs-to-based: based __pseudo_gather_base_offsets64_i8 scale=1 offsets=i64
// The float bits aren't 6 times anything.
unmasked int8 float_bits(uniform uintptr_t b[], int x) {
    return *((uniform int8 *varying)(b[0] + (int64)floatbits(x * 6)));
}

// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=32 --nowrap -O2 --dump-memory-plans -o %t-sse4.o 2>&1 | FileCheck %s --check-prefix=FACT
// The int8 sum x + 1 wraps: its constant stays inside the sign extension.
// FACT: integer-address-scale.ispc:[[#@LINE+2]]:{{.*}}#0 __pseudo_gather_i8 -> gs-to-based: based __pseudo_gather_factored_base_offsets64_i8 scale=1 offsets=i64 delta=const
unmasked int8 narrow_sum(uniform uintptr_t b[], int x) {
    return *((uniform int8 *varying)(b[0] + (int64)(int8)(x + 1)));
}

// Lane 1's constant part is 2^32: the offsets stay 64-bit.
// FACT: integer-address-scale.ispc:[[#@LINE+2]]:{{.*}}#0 __pseudo_gather_i8 -> gs-to-based: based __pseudo_gather_factored_base_offsets64_i8
unmasked int8 high_constant(uniform uintptr_t b[], int x) {
    return *((uniform int8 *varying)(b[0] + (int64)(int)(x + 1u) + ((int64)(programIndex & 1) << 32)));
}

// The int8 product (x + 1) * (y + 1) doesn't wrap where its distributed parts
// may: its constant stays inside the sign extension.
// FACT: integer-address-scale.ispc:[[#@LINE+3]]:{{.*}}#0 __pseudo_gather_i8 -> gs-to-based: based __pseudo_gather_factored_base_offsets64_i8 scale=1 offsets=i64 delta=const
unmasked int8 narrow_product_of_sums(uniform uintptr_t b[], int8 x, int8 y) {
    int8 i = (x + (int8)1) * (y + (int8)1);
    return *((uniform int8 *varying)(b[0] + (int64)i));
}

// (x + 50) + y doesn't wrap where x + y may: no constant is split off.
// FACT: integer-address-scale.ispc:[[#@LINE+2]]:{{.*}}#0 __pseudo_gather_i8 -> gs-to-based: based __pseudo_gather_factored_base_offsets64_i8 scale=1 offsets=i64 delta=const
unmasked int8 regrouped_sum(uniform uintptr_t b[], int8 x, int8 y) {
    return *((uniform int8 *varying)(b[0] + (int64)((x + (int8)50) + y)));
}
