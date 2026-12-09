// A user function keeps its external definition when the bitcode of the
// standard library, of the target or of a parent target declares a function of
// the same name (the math builtins declare cosf, the standard library declares
// ISPCSync) or defines one (convertmask_i1_i8_16 is a helper of the
// avx512skx-x16 bitcode, which avx512icl-x16 links as its parent). A static
// user function with the name of a standard library function doesn't make the
// definition of the standard library external.

// RUN: %{ispc} --target=sse4.2-i32x4 -O2 %s --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} --target=avx2-i32x8 -O2 %s --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} --target=avx2-i32x8 --nostdlib -O2 %s --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} --target=avx512icl-x16 -O2 -DHELPER %s --emit-llvm-text -o - | FileCheck %s --check-prefix=HELPER
// RUN: %{ispc} --target=avx512icl-x16 --nostdlib -O2 -DHELPER %s --emit-llvm-text -o - | FileCheck %s --check-prefix=HELPER
// RUN: %{ispc} --target=avx2-i32x8 -O2 -DSYNC %s --emit-llvm-text -o - | FileCheck %s --check-prefix=SYNC
// RUN: %{ispc} --target=avx2-i32x8 -O2 -DSTATIC %s --emit-llvm-text -o - | FileCheck %s --check-prefix=STATIC

// REQUIRES: X86_ENABLED

// CHECK-DAG: define float @cosf___unf(
// CHECK-DAG: define float @cosf(

// HELPER-DAG: define {{.*}}i32 @convertmask_i1_i8_16___uni(
// HELPER-DAG: define {{.*}}i32 @convertmask_i1_i8_16(

// SYNC: define void @ISPCSync(

// STATIC-NOT: define float @abs___unf(

#if defined(SYNC)
unmasked void ISPCSync(uniform int8 *uniform p) { *p = 1; }
#elif defined(STATIC)
static uniform float abs(uniform float x) { return 42; }
#elif defined(HELPER)
export uniform int convertmask_i1_i8_16(uniform int x) { return x + 7; }
#else
export uniform float cosf(uniform float x) { return x; }
#endif
