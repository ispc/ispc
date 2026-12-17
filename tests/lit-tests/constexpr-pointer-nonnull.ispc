// RUN: %{ispc} %s --target=host --nostdlib --nowrap --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=host --nostdlib --nowrap -O0 --emit-llvm-text -o - | FileCheck %s

uniform int g0 = 1;

typedef __attribute__((address_space(1))) uniform int *uniform AS1IntPtr;
typedef __attribute__((address_space(1))) uniform int *varying AS1VaryingIntPtr;

constexpr uniform int *uniform getp() { return &g0; }

constexpr uniform int *uniform PG = getp();
constexpr uniform int *uniform PG2 = PG + 2;
constexpr uniform int *varying VPG = getp();
constexpr uniform int *varying VNULL = NULL;
constexpr AS1IntPtr ASPG = (AS1IntPtr)PG;
constexpr AS1VaryingIntPtr ASVPG = (AS1VaryingIntPtr)VPG;

constexpr uniform int is_nonnull(uniform int *uniform p) {
    if (p) {
        return 1;
    }
    return 0;
}

constexpr uniform int PFlag = is_nonnull(PG);

uniform int use() { return PFlag; }
varying int use_varying() { return *VPG; }

// CHECK-DAG: @PG = {{.*}} ptr @g0
// CHECK-DAG: @PG2 = {{.*}} getelementptr {{.*}} @g0
// CHECK-DAG: @VPG = {{.*}} <{{[0-9]+}} x i{{32|64}}> {{.*}}ptrtoint (ptr @g0 to i{{32|64}})
// CHECK-DAG: @VNULL = {{.*}} <{{[0-9]+}} x i{{32|64}}> zeroinitializer
// CHECK-DAG: @ASPG = {{.*}} ptr addrspace(1) addrspacecast (ptr @g0 to ptr addrspace(1))
// CHECK-DAG: @ASVPG = {{.*}} <{{[0-9]+}} x i{{32|64}}> {{.*}}ptrtoint (ptr addrspace(1) addrspacecast (ptr @g0 to ptr addrspace(1)) to i{{32|64}})
// CHECK-DAG: @PFlag = {{.*}} i32 1
