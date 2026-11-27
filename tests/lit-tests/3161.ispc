// Check that the 8-wide AVX-512 targets keep 8-wide vectors of 64-bit values in zmm registers with
// --opt=enable-zmm, while 32-bit values stay in ymm registers, and that they use only ymm registers by
// default and with --opt=disable-zmm.

// RUN: %{ispc} %s --target=avx512skx-x8 --opt=enable-zmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_512
// RUN: %{ispc} %s --target=avx512icl-x8 --opt=enable-zmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_512
// RUN: %{ispc} %s --target=avx512skx-x8 --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_256
// RUN: %{ispc} %s --target=avx512icl-x8 --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_256
// RUN: %{ispc} %s --target=avx512skx-x8 --opt=disable-zmm --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=CHECK_ATTR_256
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --opt=enable-zmm --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_ZMM
// RUN: %{ispc} %s -O2 --target=avx512icl-x8 --opt=enable-zmm --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_ZMM
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_YMM --implicit-check-not "zmm"
// RUN: %{ispc} %s -O2 --target=avx512icl-x8 --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_YMM --implicit-check-not "zmm"
// RUN: %{ispc} %s -O2 --target=avx512skx-x8 --opt=disable-zmm --nowrap --emit-asm -o - | FileCheck %s --check-prefix=CHECK_YMM --implicit-check-not "zmm"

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
