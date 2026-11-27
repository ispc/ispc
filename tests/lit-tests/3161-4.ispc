// Check that --opt=enable-zmm and --opt=disable-zmm are validated against the resolved target when it is
// detected from the host (--target=host or no --target) or derived from --cpu, as with an explicit --target.
// --mock-host-target supplies the host ISA.

// RUN: %{ispc} %s --target=host --mock-host-target=avx512skx-x8 --opt=enable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_NOWARN --allow-empty
// RUN: %{ispc} %s --target=host --mock-host-target=avx512icl-x16 --opt=disable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_NOWARN --allow-empty
// RUN: %{ispc} %s --mock-host-target=avx512skx-x8 --opt=enable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_NOZMMWARN
// RUN: %{ispc} %s --cpu=skx --opt=disable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_NOZMMWARN
// RUN: %{ispc} %s --target=host --mock-host-target=avx2-i32x8 --opt=enable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_WARN_ENABLE
// RUN: %{ispc} %s --cpu=haswell --opt=disable-zmm --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK_WARN_DISABLE

// REQUIRES: X86_ENABLED && X86_64_HOST

// CHECK_NOWARN-NOT: Warning
// CHECK_NOZMMWARN-NOT: can only be used with
// CHECK_WARN_ENABLE: Warning: --opt=enable-zmm can only be used with avx512skx-x16, avx512icl-x16, avx512skx-x8,
// CHECK_WARN_DISABLE: Warning: --opt=disable-zmm can only be used with avx512skx-x16, avx512icl-x16, avx512skx-x8,

float add(float a, float b) { return a + b; }
