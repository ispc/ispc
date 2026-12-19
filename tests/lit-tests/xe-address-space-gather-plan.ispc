// On Xe the pointers of a gather through a global or generic pointer reach
// ImproveMemoryOps as the integers of a vector GEP. The planner reads the GEP
// under them, so p[programIndex] is planned from its uniform base, as through
// a pointer of the default space. The base keeps its integer: a cast of a
// generic pointer to the private space would say that it points to private
// memory. At -O0 the integers of the replaced gather are left with nothing
// using them, and no vector of pointers may be left of them for SPIR-V.

// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --woff --dump-memory-plans --emit-llvm-text -o /dev/null 2>&1 | FileCheck %s --check-prefix=PLAN
// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --woff --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --woff --emit-spirv -o %t.spv
// RUN: %{ispc} %s --target=xehpg-x16 -O0 --nowrap --woff --emit-llvm-text -o - | FileCheck %s --check-prefix=O0
// RUN: %{ispc} %s --target=xehpg-x16 -O0 --nowrap --woff --emit-spirv -o %t-O0.spv

// REQUIRES: XE_ENABLED

#define AS1 __attribute__((address_space(1)))
#define AS4 __attribute__((address_space(4)))

// PLAN: memory-plan: {{.*}} read_global{{.*}} __pseudo_gather_i32 -> gs-to-based
// PLAN: memory-plan: {{.*}} read_generic{{.*}} __pseudo_gather_i32 -> gs-to-based
// PLAN: memory-plan: {{.*}} write_global{{.*}} __pseudo_scatter_i32 -> gs-to-based

// O0-NOT: x ptr>

// CHECK-LABEL: define {{.*}}@read_global___
// CHECK-NOT: addrspacecast
// CHECK: ret <16 x i32>
int read_global(AS1 uniform int *uniform p) { return p[programIndex]; }

// CHECK-LABEL: define {{.*}}@read_generic___
// CHECK-NOT: addrspacecast
// CHECK: ret <16 x i32>
int read_generic(AS4 uniform int *uniform p) { return p[programIndex]; }

// CHECK-LABEL: define {{.*}}@write_global___
// CHECK-NOT: addrspacecast
// CHECK: ret void
void write_global(AS1 uniform int *uniform p, int v) { p[programIndex] = v; }
