// Copyright (c) 2026, Intel Corporation
// SPDX-License-Identifier: BSD-3-Clause

// Integer clamp should lower to packed min/max at both AVX2 vector widths.
// RUN: %{ispc} %s --target=avx2-i32x8 --arch=x86-64 --target-os=linux -O2 --nowrap --emit-asm -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x16 --arch=x86-64 --target-os=linux -O2 --nowrap --emit-asm -o - | FileCheck %s
// REQUIRES: X86_ENABLED && LINUX_ENABLED

// CHECK-LABEL: clamp_signed:
// CHECK-DAG: vpminsd
// CHECK-DAG: vpmaxsd
export void clamp_signed(uniform int dst[], uniform const int src[], uniform int n, uniform int hi) {
    foreach (i = 0 ... n)
        dst[i] = clamp(src[i], 0, hi);
}

// CHECK-LABEL: clamp_unsigned:
// CHECK-DAG: vpminud
// CHECK-DAG: vpmaxud
export void clamp_unsigned(uniform uint dst[], uniform const uint src[], uniform int n,
                           uniform uint lo, uniform uint hi) {
    foreach (i = 0 ... n)
        dst[i] = clamp(src[i], lo, hi);
}
