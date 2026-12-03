// Functions that return or take a varying pointer, called from a kernel in
// the same file, compile to a device binary.

// RUN: %{ispc} %s --target=xehpg-x16 --device=acm-g11 -O2 --woff --emit-zebin -o %t.bin
// RUN: %{ispc} %s --target=xehpg-x16 --device=acm-g11 -O0 --woff --emit-zebin -o %t.bin

// REQUIRES: XE_ENABLED
// REQUIRES: LINUX_HOST
// REQUIRES: OCLOC_INSTALLED

extern "C" __regcall noinline void *varying lanes(uniform int *uniform input) { return input + programIndex; }
noinline uniform int *varying ilanes(uniform int *uniform input) { return input + programIndex; }
noinline int value(uniform int *varying p) { return *p; }

task void k(uniform int *uniform input, uniform int64 *uniform out) {
    out[programIndex] = (int64)lanes(input) + (int64)ilanes(input) + value(input + programIndex);
}
