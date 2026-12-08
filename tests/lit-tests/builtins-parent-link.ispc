// The builtins that a target takes from its parents are linked when the module
// only declares them: without the standard library nothing calls them at link
// time, and the passes create the calls later (ReplacePseudoMemoryOps turns
// __pseudo_masked_store_i32 into __masked_store_i32, ImproveMemoryOps turns a
// gather into a masked load). avx512icl-x16 takes them from avx512skx-x16,
// and the gathers too, which the most generic target doesn't define: a gather
// without a builtin would be loaded lane by lane.

// RUN: %{ispc} --target=avx512icl-x16 --nostdlib -O2 -DSTORE %s --emit-llvm-text -o - | FileCheck %s --check-prefix=STORE --implicit-check-not=@__masked
// RUN: %{ispc} --target=avx512icl-x16 --nostdlib -O0 -DSTORE %s --emit-llvm-text -o - | FileCheck %s --check-prefix=STORE-O0
// RUN: %{ispc} --target=avx2vnni-i32x8 --nostdlib -O2 -DSTORE %s --emit-llvm-text -o - | FileCheck %s --check-prefix=STORE --implicit-check-not=@__masked
// RUN: %{ispc} --target=avx512icl-x16 --nostdlib -O2 -DFOREACH %s --emit-llvm-text -o - | FileCheck %s --check-prefix=FOREACH --implicit-check-not=@__masked
// RUN: %{ispc} --target=avx512icl-x16 --nostdlib -O2 -DGATHER %s --emit-llvm-text -o - | FileCheck %s --check-prefix=GATHER --implicit-check-not=@__masked --implicit-check-not=@__gather

// REQUIRES: X86_ENABLED

// STORE: define void @store(
// STORE-O0-NOT: declare {{.*}}@__masked_store_i32(
// FOREACH: define void @scale(
// GATHER: define void @gather(
// GATHER: call <16 x float> @llvm.x86.avx512.mask.gather.dps.512(

#ifdef STORE
export void store(uniform int p[]) { p[programIndex] = programIndex; }
#endif

#ifdef FOREACH
export void scale(uniform float a[], uniform int n) {
    foreach (i = 0 ... n) {
        a[i] *= 2;
    }
}
#endif

#ifdef GATHER
export void gather(uniform float dst[], uniform float src[], uniform int ix[]) {
    dst[programIndex] = src[ix[programIndex]];
}
#endif
