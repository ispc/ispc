// When the target is detected from the host and the host lacks RDRAND, the
// rdrnd feature is disabled and rdrand() takes its fallback and returns false,
// instead of failing instruction selection. SDE reports the CPUID of Alder Lake
// with RDRAND (leaf 1, ECX bit 30) cleared, so the host ISA is AVX2-VNNI.

// RUN: sed -e 's/^\(00000001 [*]* => [0-9a-f]* [0-9a-f]* \)7/\13/' %{sde_dir}/misc/cpuid/adl/cpuid.def > %t.def
// RUN: grep -q '^00000001 [*]* => [0-9a-f]* [0-9a-f]* 3' %t.def
// RUN: sde -cpuid_in %t.def -- %{ispc} %s --target=host --print-target --nowrap -o /dev/null | FileCheck %s --check-prefix=TARGET
// RUN: sde -cpuid_in %t.def -- %{ispc} %s --target=host --nowrap --emit-asm -o - | FileCheck %s --check-prefix=ASM

// REQUIRES: X86_ENABLED && X86_64_HOST && LINUX_HOST && SDE_INSTALLED

// TARGET: Target CPU: alderlake
// TARGET-NEXT: Target Feature String: {{.*}}-rdrnd

// ASM-LABEL: get_rand:
// ASM-NOT: rdrand
// ASM: xorl %eax, %eax
// ASM-NEXT: retq

export uniform bool get_rand(uniform int32 *uniform r) { return rdrand(r); }
