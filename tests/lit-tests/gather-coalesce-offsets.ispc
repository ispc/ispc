// The coalescer replaces gathers by loads of whole elements from their common
// base, and assembles their results 4 lanes at a time. A gather whose constant
// offsets aren't whole elements (p + 3 + 8 * programIndex as an int pointer)
// is kept, and on 32-wide targets the second of two coalesced gathers takes
// its own 8 chunks of 4 lanes. Negative 32-bit constant offsets are signed:
// p[-2 * programIndex] reads 8 bytes before p in lane 1, not 2^32 - 8 after.

// RUN: %{ispc} --pic --target=sse4-i32x4 -O2 --woff -h %t-sse4.h %s -o %t-sse4.o
// RUN: %{cc} -O2 -x c -c %s -o %t-sse4.c.o --include %t-sse4.h -DCHECK_BETWEEN
// RUN: %{cc} %t-sse4.o %t-sse4.c.o -o %t-sse4.bin
// RUN: %t-sse4.bin
// RUN: %{ispc} --pic --target=avx2-i8x32 --opt=disable-gathers -O2 --woff -h %t-i8x32.h %s -o %t-i8x32.o
// RUN: %{cc} -O2 -x c -c %s -o %t-i8x32.c.o --include %t-i8x32.h -DCHECK_PAIRS
// RUN: %{cc} %t-i8x32.o %t-i8x32.c.o -o %t-i8x32.bin
// RUN: %t-i8x32.bin
// RUN: %{ispc} --pic --target=sse4-i32x4 -O2 --woff -h %t-rev.h %s -o %t-rev.o
// RUN: %{cc} -O2 -x c -c %s -o %t-rev.c.o --include %t-rev.h -DCHECK_REVERSE
// RUN: %{cc} %t-rev.o %t-rev.c.o -o %t-rev.bin
// RUN: %t-rev.bin
// RUN: %{ispc} --pic --target=sse4-i32x4 --addressing=64 -O2 --woff -h %t-rev64.h %s -o %t-rev64.o
// RUN: %{cc} -O2 -x c -c %s -o %t-rev64.c.o --include %t-rev64.h -DCHECK_REVERSE
// RUN: %{cc} %t-rev64.o %t-rev64.c.o -o %t-rev64.bin
// RUN: %t-rev64.bin

// Like 3985-1.ispc, this assumes that x86-64 hosts support AVX2.
// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST

#ifdef ISPC
export void between(uniform uintptr_t addr, uniform int out[]) {
    uniform int8 *uniform p = (uniform int8 *uniform)addr;
    uniform int *varying q = (uniform int *varying)(p + (3 + 8 * programIndex));
    out[programIndex] = *q;
}

export void pairs(uniform uintptr_t addr, uniform int out[]) {
    uniform int *uniform p = (uniform int *uniform)addr;
    out[programIndex] = p[2 * programIndex] + p[2 * programIndex + 1];
}

export void reverse(uniform uintptr_t addr, uniform int out[]) {
    uniform int *uniform p = (uniform int *uniform)addr;
    out[programIndex] = p[-2 * programIndex];
}
#else
#include <stdint.h>
#include <stdio.h>
int main(void) {
    int a[128], out[64];
    for (int i = 0; i < 128; ++i)
        a[i] = i;
#ifdef CHECK_BETWEEN
    // a + 1 byte + 3 bytes is a[1]; every 8 bytes is the next odd element.
    between((uintptr_t)a + 1, out);
    for (int i = 0; i < 4; ++i)
        if (out[i] != 2 * i + 1) {
            printf("between: lane %d is %d\n", i, out[i]);
            return 1;
        }
#endif
#ifdef CHECK_PAIRS
    pairs((uintptr_t)a, out);
    for (int i = 0; i < 32; ++i)
        if (out[i] != 4 * i + 1) {
            printf("pairs: lane %d is %d\n", i, out[i]);
            return 1;
        }
#endif
#ifdef CHECK_REVERSE
    reverse((uintptr_t)(a + 64), out);
    for (int i = 0; i < 4; ++i)
        if (out[i] != 64 - 2 * i) {
            printf("reverse: lane %d is %d\n", i, out[i]);
            return 1;
        }
#endif
    return 0;
}
#endif
