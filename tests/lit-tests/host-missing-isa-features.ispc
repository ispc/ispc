// When the target is detected from the host and the host lacks a feature that
// the detected ISA needs, the target is the ISA that it extends. SDE reports
// the CPUID of Skylake Server without F16C (leaf 1, ECX bit 29), which LLVM
// needs for AVX-512, so the target is AVX2; of Ice Lake Server without
// AVX512VBMI (leaf 7, ECX bit 1), which the Ice Lake builtins use, so the
// target is Skylake Server; and of Haswell without BMI2 (leaf 7, EBX bit 8),
// which the AVX2 builtins use, so the target is AVX. Explicit intrinsics are
// checked against the features of --cpu that the host has.

// RUN: sed -e 's/00100800 7ffaf3ff/00100800 5ffaf3ff/' %{sde_dir}/misc/cpuid/skx/cpuid.def > %t.skx
// RUN: sde -cpuid_in %t.skx -- %{ispc} %s --target=host --print-target --nowrap -o /dev/null | FileCheck %s -check-prefix=SKX
// RUN: sde -cpuid_in %t.skx -- %{ispc} %s --target=host --nowrap -o /dev/null

// RUN: sed -e 's/f3bfbfbf 00405f5e/f3bfbfbf 00405f5c/' %{sde_dir}/misc/cpuid/icl-server/cpuid.def > %t.icx
// RUN: sde -cpuid_in %t.icx -- %{ispc} %s --target=host --print-target --nowrap -o /dev/null | FileCheck %s -check-prefix=ICX
// RUN: not sde -cpuid_in %t.icx -- %{ispc} %s -DVBMI --target=host --cpu=icelake-server --enable-llvm-intrinsics \
// RUN:   --nowrap -o /dev/null 2>&1 | FileCheck %s --check-prefix=VBMI

// RUN: sed -e 's/00000000 00002fbb 00000000/00000000 00002ebb 00000000/' %{sde_dir}/misc/cpuid/hsw/cpuid.def > %t.hsw
// RUN: sde -cpuid_in %t.hsw -- %{ispc} %s --target=host --print-target --nowrap -o /dev/null | FileCheck %s -check-prefix=HSW

// RUN: not sde -adl -- %{ispc} %s -DVNNI --target=host --cpu=diamondrapids --enable-llvm-intrinsics --nowrap -o /dev/null 2>&1 | FileCheck %s --check-prefix=VNNI

// REQUIRES: X86_ENABLED && X86_64_HOST && LINUX_HOST && SDE_INSTALLED

// SKX: Target CPU: core-avx2
// SKX-NEXT: Target Feature String: {{.*}}-f16c

// ICX: Target CPU: skx

// VBMI: Error: Target specific LLVM intrinsic "llvm.x86.avx512.pmultishift.qb.512" requires feature "avx512_vbmi"

// HSW: Target CPU: corei7-avx

// VNNI: Error: Target specific LLVM intrinsic "llvm.x86.avx512.vpdpbusd.512" requires 512-bit AVX-512 support not available on "diamondrapids" CPU

export uniform double inv(uniform double x) { return rcp_fast(x); }

#ifdef VBMI
export void shift(uniform int8 a[], uniform int8 b[]) {
    *((uniform int8<64> * uniform)a) =
        @llvm.x86.avx512.pmultishift.qb.512(*((uniform int8<64> * uniform)a), *((uniform int8<64> * uniform)b));
}
#endif

#ifdef VNNI
export void dot(uniform int a[], uniform int8 b[], uniform int8 c[]) {
    a[programIndex] = @llvm.x86.avx512.vpdpbusd.512(a[programIndex], *((uniform int8<64> * uniform)b),
                                                   *((uniform int8<64> * uniform)c));
}
#endif
