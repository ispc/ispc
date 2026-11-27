// Check the diagnostics of --opt=enable-zmm and --opt=disable-zmm: they can't be used together, either of
// them is accepted without a warning on the targets that support both ymm-only and zmm code generation, also
// when it selects the default of the target, and it causes a warning on other targets.

// RUN: not %{ispc} %s --target=avx512skx-x8 --opt=enable-zmm --opt=disable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_BOTH
// RUN: not %{ispc} %s --target=avx512skx-x16 --opt=disable-zmm --opt=enable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_BOTH
// RUN: %{ispc} %s --target=avx512skx-x8 --opt=enable-zmm --opt=enable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_NOWARN --allow-empty
// RUN: %{ispc} %s --target=avx512skx-x8,avx512icl-x16 --opt=enable-zmm --nowrap -o %t.o -h %t.h 2>&1 | FileCheck %s --check-prefix=CHECK_NOWARN --allow-empty
// RUN: %{ispc} %s --target=avx512icl-x8,avx512skx-x16 --opt=enable-zmm --nowrap -o %t.o -h %t.h 2>&1 | FileCheck %s --check-prefix=CHECK_NOWARN --allow-empty
// RUN: %{ispc} %s --target=avx512skx-x8,avx512icl-x16 --opt=disable-zmm --nowrap -o %t.o -h %t.h 2>&1 | FileCheck %s --check-prefix=CHECK_NOWARN --allow-empty
// RUN: %{ispc} %s --target=avx512icl-x8,avx512skx-x16 --opt=disable-zmm --nowrap -o %t.o -h %t.h 2>&1 | FileCheck %s --check-prefix=CHECK_NOWARN --allow-empty
// RUN: %{ispc} %s --target=generic-i1x16 --cpu=skx --opt=enable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_NOWARN --allow-empty
// RUN: %{ispc} %s --target=avx2-i32x8 --opt=enable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_WARN_ENABLE
// RUN: %{ispc} %s --target=avx512skx-x4 --opt=disable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_WARN_DISABLE

// REQUIRES: X86_ENABLED

// CHECK_BOTH: Error: --opt=enable-zmm and --opt=disable-zmm can't be used together.
// CHECK_NOWARN-NOT: Warning
// CHECK_WARN_ENABLE: Warning: --opt=enable-zmm can only be used with avx512skx-x16, avx512icl-x16, avx512skx-x8,
// CHECK_WARN_DISABLE: Warning: --opt=disable-zmm can only be used with avx512skx-x16, avx512icl-x16, avx512skx-x8,

float add(float a, float b) { return a + b; }
