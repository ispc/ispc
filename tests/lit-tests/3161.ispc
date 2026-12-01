// Check that the 8-wide AVX-512 targets keep 8-wide vectors of 64-bit values in zmm registers with
// --opt=enable-zmm, while 32-bit values stay in ymm registers, and that they use only ymm registers by
// default and with --opt=disable-zmm.
// The 64-bit builtins of the zmm variant must use single 512-bit intrinsics, not two 256-bit halves
// (checked in the IR); generic operations are checked in the assembly.

// RUN: %{ispc} %s --target=avx512skx-x8 --opt=enable-zmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_512
// RUN: %{ispc} %s --target=avx512icl-x8 --opt=enable-zmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_512
// RUN: %{ispc} %s --target=avx512skx-x8 --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_256
// RUN: %{ispc} %s --target=avx512icl-x8 --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_256
// RUN: %{ispc} %s --target=avx512skx-x8 --opt=disable-zmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_256
// RUN: %{ispc} %s --target=avx512skx-x8-nozmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_256
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --opt=enable-zmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK_IR,CHECK_IR_DPQ
// RUN: %{ispc} %s -O2 --target=avx512icl-x8 --opt=enable-zmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK_IR,CHECK_IR_DPQ
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --opt=enable-zmm --addressing=64 --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK_IR,CHECK_IR_QPQ
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --opt=enable-zmm --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_ZMM
// RUN: %{ispc} %s -O2 --target=avx512icl-x8 --opt=enable-zmm --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_ZMM
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_YMM --implicit-check-not "zmm"
// RUN: %{ispc} %s -O2 --target=avx512icl-x8 --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_YMM --implicit-check-not "zmm"
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --opt=disable-zmm --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_YMM --implicit-check-not "zmm"
// RUN: %{ispc} %s -O2 --target=avx512skx-x8-nozmm --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_YMM --implicit-check-not "zmm"
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --opt=enable-zmm --addressing=64 --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_ZMM
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --addressing=64 --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_YMM --implicit-check-not "zmm"

// REQUIRES: X86_ENABLED

// CHECK_ATTR_512: attributes #{{[0-9]+}} = {{.*}}"min-legal-vector-width"="512"{{.*}}"prefer-vector-width"="512"
// CHECK_ATTR_512-NOT: "prefer-vector-width"="256"
// CHECK_ATTR_256: attributes #{{[0-9]+}} = {{.*}}"min-legal-vector-width"="256"{{.*}}"prefer-vector-width"="256"
// CHECK_ATTR_256-NOT: "prefer-vector-width"="512"

// Generic operations on 64-bit types use zmm registers, and on 32-bit types ymm registers.
// Symbols have a leading underscore on macOS.
// CHECK_ZMM-LABEL: {{^_?}}scale_double___{{.*}}:
// CHECK_ZMM: vmulpd {{.*}}%zmm
// CHECK_ZMM-LABEL: {{^_?}}scale_float___{{.*}}:
// CHECK_ZMM-NOT: zmm
// CHECK_ZMM: vmulps {{.*}}%ymm
// CHECK_ZMM-NOT: zmm
void scale_double(uniform double a[], uniform double s, uniform int n) {
    foreach (i = 0 ... n) {
        a[i] = a[i] * s;
    }
}

void scale_float(uniform float a[], uniform float s, uniform int n) {
    foreach (i = 0 ... n) {
        a[i] = a[i] * s;
    }
}

// sqrt and int64 min/max use generic LLVM intrinsics, which are the same in the IR with and without
// --opt=enable-zmm, so check the instructions.
// CHECK_ZMM-LABEL: {{^_?}}sqrt_double___{{.*}}:
// CHECK_ZMM: vsqrtpd {{.*}}%zmm
// CHECK_ZMM-NOT: {{vinsert[fi]64x4|vextract[fi]64x4}}
void sqrt_double(uniform double a[], uniform double r[]) { r[programIndex] = sqrt(a[programIndex]); }

// CHECK_ZMM-LABEL: {{^_?}}minmax_int64___{{.*}}:
// CHECK_ZMM-DAG: vpminsq {{.*}}%zmm
// CHECK_ZMM-DAG: vpmaxuq {{.*}}%zmm
// CHECK_ZMM-NOT: {{vinsert[fi]64x4|vextract[fi]64x4}}
void minmax_int64(uniform int64 a[], uniform int64 b[], uniform uint64 c[], uniform uint64 d[], uniform int64 r[],
                  uniform uint64 s[]) {
    r[programIndex] = min(a[programIndex], b[programIndex]);
    s[programIndex] = max(c[programIndex], d[programIndex]);
}

// The ABI of non-exported functions: a varying double is passed in one zmm register with
// --opt=enable-zmm and in two ymm registers without it. On Windows, vector arguments are passed by
// reference instead, and the memory operand form is checked.
// CHECK_ZMM-LABEL: {{^_?}}abi_add___{{.*}}:
// CHECK_ZMM-NOT: ymm
// CHECK_ZMM: vaddpd {{%zmm1|\(%rdx\)}}, %zmm0, %zmm0
// CHECK_ZMM-NEXT: retq
// CHECK_YMM-LABEL: {{^_?}}abi_add___{{.*}}:
// CHECK_YMM: vaddpd {{%ymm2|\(%r8\)}}, %ymm0, %ymm0
// CHECK_YMM-NEXT: vaddpd {{%ymm3|\(%r9\)}}, %ymm1, %ymm1
// CHECK_YMM-NEXT: retq
noinline double abi_add(double x, double y) { return x + y; }

// The ABI also changes for uniform short vectors wider than 256 bits, whatever their element type: a
// uniform float<16> is passed and returned in one zmm register with --opt=enable-zmm and in two ymm
// registers without it, under the same symbol name. On Windows, the argument is loaded from memory first.
// CHECK_ZMM-LABEL: {{^_?}}twice___unf_3C_16_3E_:
// CHECK_ZMM-NOT: ymm
// CHECK_ZMM: vaddps %zmm0, %zmm0, %zmm0
// CHECK_ZMM-NEXT: retq
// CHECK_YMM-LABEL: {{^_?}}twice___unf_3C_16_3E_:
// CHECK_YMM: vaddps %ymm0, %ymm0, %ymm0
// CHECK_YMM-NEXT: vaddps %ymm1, %ymm1, %ymm1
// CHECK_YMM-NEXT: retq
noinline uniform float<16> twice(uniform float<16> x) { return x + x; }

// Varying pointers are 64 bits wide per lane on 64-bit targets, also with the default --addressing=32, so
// their ABI changes the same way. On Windows, the argument is passed by reference.
// CHECK_ZMM-LABEL: {{^_?}}advance___vy_3C_unf_3E_:
// CHECK_ZMM-NOT: ymm
// CHECK_ZMM: vpaddq {{.*}}%zmm0, %zmm0
// CHECK_ZMM-NEXT: retq
// CHECK_YMM-LABEL: {{^_?}}advance___vy_3C_unf_3E_:
// CHECK_YMM-DAG: vpaddq {{.*}}%ymm0{{$}}
// CHECK_YMM-DAG: vpaddq {{.*}}%ymm1{{$}}
// CHECK_YMM: retq
noinline uniform float *varying advance(uniform float *varying p) { return p + 1; }

// The 64-bit builtins use single 512-bit intrinsics.
// CHECK_IR-LABEL: define {{.*}}@shuffle_double___
// CHECK_IR: call <8 x double> @llvm.x86.avx512.permvar.df.512(
void shuffle_double(uniform double a[], uniform int perm[], uniform double r[]) {
    r[programIndex] = shuffle(a[programIndex], perm[programIndex]);
}

// CHECK_IR-LABEL: define {{.*}}@shuffle2_int64___
// CHECK_IR: call <8 x i64> @llvm.x86.avx512.vpermi2var.q.512(
void shuffle2_int64(uniform int64 a[], uniform int64 b[], uniform int perm[], uniform int64 r[]) {
    r[programIndex] = shuffle(a[programIndex], b[programIndex], perm[programIndex]);
}

// CHECK_IR-LABEL: define {{.*}}@masked_load_store_double___
// CHECK_IR-NOT: @llvm.masked.{{load|store}}.v4f64
// CHECK_IR: call <8 x double> @llvm.masked.load.v8f64.p0(
// CHECK_IR-NOT: @llvm.masked.{{load|store}}.v4f64
// CHECK_IR: call void @llvm.masked.store.v8f64.p0(
// CHECK_IR-NOT: @llvm.masked.{{load|store}}.v4f64
void masked_load_store_double(uniform double a[], uniform double r[], uniform int n) {
    foreach (i = 0 ... n) {
        r[i] = a[i] + 1.0d;
    }
}

// CHECK_IR-LABEL: define {{.*}}@gather_scatter_int64___
// CHECK_IR_DPQ: call <8 x i64> @llvm.x86.avx512.mask.gather.dpq.512(
// CHECK_IR_DPQ: call void @llvm.x86.avx512.mask.scatter.dpq.512(
// CHECK_IR_QPQ: call <8 x i64> @llvm.x86.avx512.mask.gather.qpq.512(
// CHECK_IR_QPQ: call void @llvm.x86.avx512.mask.scatter.qpq.512(
void gather_scatter_int64(uniform int64 a[], uniform int idx[], uniform int64 r[]) {
    #pragma ignore warning(perf)
    r[idx[programIndex]] = a[idx[programIndex]];
}

// CHECK_IR-LABEL: define {{.*}}@math_double___
// CHECK_IR-DAG: call <8 x double> @llvm.x86.avx512.min.pd.512(
// CHECK_IR-DAG: call <8 x double> @llvm.x86.avx512.rcp14.pd.512(
// CHECK_IR-DAG: call <8 x double> @llvm.x86.avx512.rsqrt14.pd.512(
void math_double(uniform double a[], uniform double b[], uniform double r[]) {
    double x = a[programIndex], y = b[programIndex];
    r[programIndex] = min(x, y) + rcp_fast(y) + rsqrt_fast(x);
}

// CHECK_IR-LABEL: define {{.*}}@math_double_full___
// CHECK_IR-DAG: call <8 x double> @llvm.x86.avx512.rcp14.pd.512(
// CHECK_IR-DAG: call <8 x double> @llvm.x86.avx512.rsqrt14.pd.512(
// CHECK_IR-DAG: call <8 x i1> @llvm.x86.avx512.fpclass.pd.512(
void math_double_full(uniform double a[], uniform double b[], uniform double r[]) {
    r[programIndex] = rcp(a[programIndex]) + rsqrt(b[programIndex]);
}
