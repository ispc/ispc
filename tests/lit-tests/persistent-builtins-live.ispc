// After linking, llvm.compiler.used keeps only the persistent groups that the
// code reaches: a masked store keeps the SCATTER_I32 group, and the builtins of
// the other groups, which only call each other, are removed. A store in a
// template instantiation (linkonce_odr) that only dead code calls keeps none.

// RUN: %{ispc} --target=avx512skx-x16 -O2 -DSTORE --debug-phase=10:10 %s -o %t.o 2>&1 | FileCheck %s --check-prefix=STORE
// RUN: %{ispc} --target=avx512skx-x16 -O2 --debug-phase=10:10 %s -o %t.o 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: %{ispc} --target=sse4.2-i32x4 --nostdlib -O2 --debug-phase=10:10 %s -o %t.o 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: %{ispc} --target=avx2-i32x8 --nostdlib -O2 -DTEMPLATE --debug-phase=10:10 %s -o %t.o 2>&1 | FileCheck %s --check-prefix=EMPTY

// REQUIRES: X86_ENABLED

// STORE: @llvm.compiler.used = appending global [24 x ptr] [
// STORE-SAME: ptr @__pseudo_masked_store_i32
// STORE-SAME: ptr @__masked_store_i32
// STORE-NOT: @__masked_store_i8
// STORE: define void @store(

// EMPTY: @llvm.compiler.used = appending global [8 x ptr] [ptr @__avg_
// EMPTY: define void @f(
// EMPTY-NOT: define internal {{.*}}@__masked_
// EMPTY-NOT: define internal {{.*}}@__gather
// EMPTY-NOT: define internal {{.*}}@__scatter

#if defined(STORE)
export void store(uniform int p[]) { p[programIndex] = programIndex; }
#elif defined(TEMPLATE)
template <typename T> noinline void put(uniform T p[]) { p[programIndex] = 1; }
static void dead(uniform int p[]) { put(p); }
export void f() {}
#else
export void f() {}
#endif
