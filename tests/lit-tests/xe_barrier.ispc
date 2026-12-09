// This test checks correct LLVM IR generation when memory_barrier is used on Xe target.
// The declaration of llvm.genx.barrier keeps its convergent attribute when it
// is copied from the target bitcode.

// RUN: %{ispc} %s --target=xehpg-x16 --arch=xe64 --emit-llvm-text --nowrap -o - | FileCheck %s
// RUN: %{ispc} %s --target=xehpg-x16 --arch=xe64 -O0 --emit-llvm-text --nowrap -o - | FileCheck %s
// REQUIRES: XE_ENABLED

task void barrier() {
// CHECK: call void @llvm.genx.barrier()
// CHECK: declare void @llvm.genx.barrier() [[ATTR:#[0-9]+]]
// CHECK: attributes [[ATTR]] = { convergent
  memory_barrier();
}
