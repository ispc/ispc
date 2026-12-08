// RISC-V V has indexed loads: a gather that the target defines no builtin
// for becomes llvm.masked.gather (vluxei) when LLVM can lower it, and is
// emulated otherwise: i32 lanes that may be misaligned, or
// --opt=disable-gathers. As the builtins of builtins/generic.ispc, the
// addresses are integer sums and the loads assume byte alignment. Through
// LLVM 21 the alignment is a separate operand of llvm.masked.gather.

// RUN: %{ispc} --target=rvv-x4 --arch=riscv64 --target-os=linux --nowrap --woff -O2 --emit-llvm-text %s -o - | FileCheck %s
// RUN: %{ispc} --target=rvv-x4 --arch=riscv64 --target-os=linux --nowrap --woff -O2 --emit-llvm-text --addressing=64 %s -o - | FileCheck %s
// RUN: %{ispc} --target=rvv-x4 --arch=riscv64 --target-os=linux --nowrap --woff -O2 --emit-asm %s -o - | FileCheck %s --check-prefix=ASM
// RUN: %{ispc} --target=rvv-x4 --arch=riscv64 --target-os=linux --nowrap --woff -O2 --emit-llvm-text --opt=disable-gathers %s -o - | FileCheck %s --check-prefix=DISABLED

// REQUIRES: RISCV_ENABLED && LINUX_ENABLED

// CHECK-LABEL: define void @gather_i8(
// CHECK: [[P:%.*]] = inttoptr <4 x i64> %{{[0-9]+}} to <4 x ptr>
// CHECK: call <4 x i8> @llvm.masked.gather.v4i8.v4p0(<4 x ptr> {{(align 1 )?}}[[P]], {{(i32 1, )?}}<4 x i1>
// CHECK-LABEL: define void @gather_i32(
// CHECK-NOT: @llvm.masked.gather
// CHECK: load i32, ptr %{{[0-9]+}}, align 1
// CHECK: ret void
// ASM-LABEL: gather_i8:
// ASM: vluxei
// DISABLED-NOT: @llvm.masked.gather
export void gather_i8(uniform int8 dst[], uniform int8 src[], uniform int idx[], uniform int n) {
    foreach (i = 0 ... n) {
        dst[i] = src[idx[i]];
    }
}

export void gather_i32(uniform int dst[], uniform int src[], uniform int idx[], uniform int n) {
    foreach (i = 0 ... n) {
        dst[i] = src[idx[i]];
    }
}
