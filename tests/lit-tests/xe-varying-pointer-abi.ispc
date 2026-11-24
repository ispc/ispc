// Functions on Xe take and return varying pointers as vectors of integers,
// also the pointers of a varying slice pointer, and a pointer converted
// between address spaces that SPIR-V can't convert keeps its integer.

// RUN: %{ispc} %s --target=xehpg-x16 -O0 --nowrap --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=xehpg-x16 -O0 --nowrap --emit-spirv --woff -o %t.spv
// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --emit-spirv --woff -o %t.spv
// RUN: %{ispc} link %t.spv --emit-llvm -o %t.bc
// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --emit-llvm-text --woff -o - | FileCheck %s --check-prefix=O2

// REQUIRES: XE_ENABLED

#define AS1 __attribute__((address_space(1)))
struct S {
    int x;
};

// A constant converted between two spaces other than the generic one keeps
// its integer too.
// CHECK: @fp1 = global <16 x i64> <i64 ptrtoint (ptr @h___ to i64),
typedef void (*F)();
typedef AS1 F F1;
void h() {}
varying F1 fp1 = (varying F1)&h;

// CHECK-LABEL: define {{.*}}@"call_slice___
// CHECK: call x86_regcallcc i32 @__regcall3__external({ <16 x i64>, <16 x i32> } %
extern "C" __regcall uniform int external(soa<16> S *varying a);
uniform int call_slice(soa<16> S *varying a) { return external(a); }

// CHECK-LABEL: define x86_regcallcc i32 @__regcall3__defined_slice({ <16 x i64>, <16 x i32> } %a)
extern "C" __regcall uniform int defined_slice(soa<16> S *varying a) { return extract(a->x, 0); }

// CHECK-LABEL: define {{.*}}@sink_global___
// CHECK-NOT: addrspacecast
// CHECK: call x86_regcallcc void @__regcall3__sink(<16 x i64> %
extern "C" __regcall void sink(void *varying p);
void sink_global(AS1 uniform int *varying p) { sink(p); }

// CHECK-LABEL: define {{.*}}@pass_global___
// CHECK-NOT: addrspacecast
// CHECK: call spir_func void @take_void___vy_3C_unv_3E_(<16 x i64> %
void take_void(void *varying p);
void pass_global(AS1 uniform int *varying p) { take_void(p); }

// Functions return varying pointers as vectors of integers, which the
// device compiler takes, also the pointers of a varying slice pointer.
// CHECK-LABEL: define {{.*}}@use_returned___
// CHECK: call x86_regcallcc <16 x i64> @__regcall3__get_ptrs()
extern "C" __regcall void *varying get_ptrs();
void *varying use_returned() { return get_ptrs(); }

// CHECK-LABEL: define x86_regcallcc <16 x i64> @__regcall3__def_ptrs(<16 x i64> %p)
// CHECK: ret <16 x i64>
extern "C" __regcall void *varying def_ptrs(void *varying p) { return p; }

// CHECK-LABEL: define {{.*}}@use_slice___
// CHECK: call x86_regcallcc { <16 x i64>, <16 x i32> } @__regcall3__get_slice()
extern "SYCL" __regcall soa<16> S *varying get_slice();
soa<16> S *varying use_slice() { return invoke_sycl(get_slice); }

// NULL compared with a varying pointer of another space, and a uniform
// pointer of another space made varying, keep their integers.
// CHECK-LABEL: define {{.*}}@null_cmp___
// CHECK-NOT: addrspacecast
// CHECK: ret
bool null_cmp(AS1 uniform int *varying p) { return p == NULL; }

// CHECK-LABEL: define {{.*}}@pass_uniform___
// CHECK-NOT: addrspacecast
// CHECK: call spir_func void @take_void___vy_3C_unv_3E_(
void pass_uniform(AS1 uniform int *uniform p) { take_void(p); }

// SPIR-V compares integers, so varying pointers are compared by their
// addresses, also after optimization, which folds the casts of the
// comparison back to the pointers.
// CHECK-LABEL: define {{.*}}@ptr_eq___
// O2-LABEL: define {{.*}}@ptr_eq___
// O2: icmp eq <16 x i64>
bool ptr_eq(uniform int *varying p, uniform int *varying q) { return p == q; }

// Overloads that differ only in the address space get different names, so
// the definition doesn't take the signature of the other declaration.
// CHECK: define {{.*}}@space_ovl___vy_3C_AS1uni_3E_(<16 x i64> %p
uniform int space_ovl(uniform int *varying p);
uniform int space_ovl(AS1 uniform int *varying p) { return 2; }
uniform int space_ovl_caller(AS1 uniform int *varying p) { return space_ovl(p); }


// CHECK-LABEL: define {{.*}}<16 x i32> @value___vy_3C_uni_3E_(<16 x i64> %p
noinline int value(uniform int *varying p) { return *p; }

// CHECK-LABEL: define {{.*}}<16 x i64> @ilanes___
// CHECK: ret <16 x i64>
noinline uniform int *varying ilanes(uniform int *uniform input) { return input + programIndex; }

// SPIR-V converts only between the generic space and the private, global or
// local one: between generic and constant the address keeps its integer.
#define AS2 __attribute__((address_space(2)))
#define AS4 __attribute__((address_space(4)))
template <typename To, typename From> To requalify(To example, From p) { return (To)p; }
// CHECK-LABEL: define {{.*}}@to_generic___
// CHECK-NOT: addrspacecast
// CHECK: ret
int64 to_generic(AS2 const uniform int *uniform c, AS4 const uniform int *uniform g) {
    return (int64)requalify(g + programIndex, c + programIndex);
}
// CHECK-LABEL: define {{.*}}@to_constant___
// CHECK-NOT: addrspacecast
// CHECK: ret
uniform int64 to_constant(AS2 const uniform int *uniform c, AS4 const uniform int *uniform g) {
    return (uniform int64)requalify(c, g);
}

// The pseudo gathers and scatters take vectors of pointers also on Xe: they
// are replaced before code generation, and only functions keep the integers.
// The gather and scatter through the pointer that the function takes as
// integers become the Xe gather and scatter of the pointer integers.
// O2-LABEL: define {{.*}}@add_through___
// O2-SAME: <16 x i64> %p
// O2-NOT: __pseudo_
// O2: @llvm.genx.svm.gather.v16i32.v16i1.v16i64(<16 x i1> %__mask, i32 0, <16 x i64> %p,
// O2-NOT: __pseudo_
// O2: @llvm.genx.svm.scatter.v16i1.v16i64.v16i32(<16 x i1> %__mask, i32 0, <16 x i64> %p,
// O2: {{^}}}
noinline void add_through(uniform int *varying p, int v) { *p += v; }

// A gather through pointers of the global or the local space takes their
// integers: SPIR-V casts these spaces only to the generic one, not to the
// private one of the pseudo gathers.
// CHECK-LABEL: @read_global___
// CHECK-NOT: addrspacecast
// CHECK: @llvm.genx.svm.gather
// CHECK-LABEL: @read_local___
// CHECK-NOT: addrspacecast
// CHECK: @llvm.genx.svm.gather
#define AS3 __attribute__((address_space(3)))
int read_global(AS1 uniform int *varying p) { return *p; }
int read_local(AS3 uniform int *uniform p, int i) { return p[i]; }

// A gather or scatter through generic pointers takes their integers too: a
// cast to the private space of the pseudo gathers would say that they point
// to private memory, while they may point to global memory.
// CHECK-LABEL: @read_generic___
// CHECK-NOT: addrspacecast
// CHECK: @llvm.genx.svm.gather
// CHECK-LABEL: @write_generic___
// CHECK-NOT: addrspacecast
// CHECK: @llvm.genx.svm.scatter
int read_generic(AS4 uniform int *varying p) { return *p; }
void write_generic(AS4 uniform int *varying p, int v) { *p = v; }

// Direct calls of the pseudo gathers and scatters take the integers of their
// addresses too, also of generic pointers made of global ones: the casts of a
// global pointer to the generic space and then to the private one would fold
// to a cast from global to private, which SPIR-V doesn't have. No cast to the
// private space is left, of a vector or, once Xe scalarizes it or a uniform
// address is loaded once, of a scalar.
// CHECK-LABEL: @direct_gather___
// CHECK-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// CHECK: @llvm.genx.svm.gather
// CHECK-LABEL: @direct_scatter___
// CHECK-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// CHECK: @llvm.genx.svm.scatter
// O2-LABEL: @direct_gather___
// O2-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// O2: @llvm.genx.svm.gather
// O2-LABEL: @direct_scatter___
// O2-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// O2: @llvm.genx.svm.scatter
typedef AS4 uniform int *varying GenPtr;
int direct_gather(AS1 uniform int *varying p, bool m) { return __pseudo_gather_i32((GenPtr)p, m); }
void direct_scatter(AS1 uniform int *varying p, int v, bool m) { __pseudo_scatter_i32((GenPtr)p, v, m); }

// Also through a reference, and for a prefetch.
// CHECK-LABEL: @direct_ref___
// CHECK-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// CHECK: @llvm.genx.svm.gather
// CHECK-LABEL: @direct_prefetch___
// CHECK-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// CHECK: ret void
int direct_ref(GenPtr &p, bool m) { return __pseudo_gather_i32(p, m); }
void direct_prefetch(AS1 uniform int *varying p, bool m) { __pseudo_prefetch_read_varying_1((GenPtr)p, m); }

// An array argument decays in its own address space, also through a
// reference, here to the global array that a parameter points to.
// CHECK-LABEL: @direct_array___
// CHECK-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// CHECK: @llvm.genx.svm.gather
// CHECK-LABEL: @direct_array_ref___
// CHECK-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// CHECK: ret
// O2-LABEL: @direct_array___
// O2-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// O2: @llvm.genx.svm.gather
// O2-LABEL: @direct_array_ref___
// O2-NOT: addrspacecast {{.*}} to {{(<16 x )?}}ptr{{(>|,|$)}}
// O2: ret
typedef AS4 uniform int (*varying GenRow)[4];
int direct_array(AS1 uniform int (*varying p)[4], bool m) { return __pseudo_gather_i32(*(GenRow)p, m); }
typedef AS4 uniform int (*uniform GenRowPtr)[4];
int direct_array_ref(AS1 uniform int (*uniform p)[4], bool m) {
    AS4 uniform int(&row)[4] = *(GenRowPtr)p;
    return __pseudo_gather_i32(row, m);
}
