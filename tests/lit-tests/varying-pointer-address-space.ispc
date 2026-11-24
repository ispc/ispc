// Varying pointers of another address space keep it through comparisons with
// NULL, foreach_unique over them, slice casts and calls through them: the
// vectors of pointers are cast between address spaces with addrspacecast.

// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib -O0 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

#define AS1 __attribute__((address_space(1)))

// The global null_void below.
// CHECK: @null_void = {{.*}}ptr addrspace(1) null
// The global fp1 below, a constant varying function pointer of another space.
// CHECK: @fp1 = global <8 x i64> <i64 ptrtoint (ptr addrspace(1) addrspacecast (ptr @h___ to ptr addrspace(1)) to i64)
// The global global_select at the end, the array member of a global selected
// by a constant ?:.
// CHECK: @global_select = global ptr @global_arrays

// CHECK-LABEL: @null_cmp___
// CHECK: addrspacecast ptr null to ptr addrspace(1)
// CHECK: icmp {{.*}}<8 x {{ptr addrspace\(1\)|i64}}>
bool null_cmp(AS1 uniform int *varying p) { return p == NULL; }

// NULL converts to a void pointer of any space, also a const one; the
// global null_void is checked at the top.
// CHECK-LABEL: @null_cmp_void___
// CHECK: addrspacecast ptr null to ptr addrspace(1)
// CHECK: icmp eq <8 x {{ptr addrspace\(1\)|i64}}>
AS1 const void *uniform null_void = NULL;
bool null_cmp_void(AS1 const void *varying p) { return p == NULL; }

// CHECK-LABEL: @unique___
// CHECK: icmp eq <8 x {{ptr addrspace\(1\)|i64}}>
void unique(AS1 uniform int *uniform p) {
    foreach_unique (q in &p[programIndex]) {
    }
}

struct S {
    int x;
};
void g(soa<8> S *varying q);
// CHECK-LABEL: @"slice_cast___
// CHECK: addrspacecast <8 x ptr addrspace(1)> %{{[^ ]+}} to <8 x ptr>
void slice_cast(AS1 soa<8> S *varying p) { g((soa<8> S *varying)p); }

typedef void (*F)();
// CHECK-LABEL: @call___
// CHECK: addrspacecast ptr addrspace(1) %{{[^ ]+}} to ptr
void call(AS1 F p) { p(); }

// The address of a member or an element keeps the space of the pointer or
// reference it is taken through.
// CHECK-LABEL: @member_null___
// CHECK: icmp {{.*}}<8 x {{ptr addrspace\(1\)|i64}}>
bool member_null(AS1 uniform S *varying p) { return &p->x == NULL; }

// CHECK-LABEL: @vector_member_null___
// CHECK: icmp {{.*}}<8 x {{ptr addrspace\(1\)|i64}}>
bool vector_member_null(AS1 uniform int<4> *varying p) { return &p->x == NULL; }

// CHECK-LABEL: @reference_null___
// CHECK: icmp {{.*}}<8 x {{ptr addrspace\(1\)|i64}}>
bool reference_null(AS1 uniform int (&a)[8]) { return &a[programIndex] == NULL; }

// A uniform slice pointer smeared to a varying one of the default space.
// CHECK-LABEL: @"uniform_slice_cast___
// CHECK: addrspacecast ptr addrspace(1) %{{[^ ]+}} to ptr
void uniform_slice_cast(AS1 soa<8> S *uniform p) { g((soa<8> S *varying)p); }

// A constant varying function pointer of another space.
typedef AS1 F F1;
void h() {}
varying F1 fp1 = (varying F1)&h;

// The address of a reference is in the space of the reference.
// CHECK-LABEL: @reference_address___
// CHECK: icmp {{.*}}<8 x {{ptr addrspace\(1\)|i64}}>
bool reference_address(AS1 uniform int &a) { return &(&a)[(varying int)0] == NULL; }

// An array of another space decays to a pointer of its space; an explicit
// cast may change the space.
// CHECK-LABEL: @decay_cast___
// CHECK: addrspacecast ptr addrspace(1) %{{[^ ]+}} to ptr
bool decay_cast(AS1 uniform int (*uniform p)[8]) { return ((uniform int *varying)*p) == NULL; }

// The same with a uniform pointer as the destination of the cast.
// CHECK-LABEL: @decay_cast_uniform___
// CHECK: addrspacecast ptr addrspace(4) %{{[^ ]+}} to ptr
int decay_cast_uniform(__attribute__((address_space(4))) uniform int (*uniform p)[8]) {
    return ((uniform int *uniform)*p)[programIndex];
}

// A reference bound to an lvalue refers to the lvalue's space: *p, a member
// and an element of another space bind to references of that space, also to
// const ones.
void take(AS1 const uniform int &v);
void take_float(AS1 uniform float &v);
struct RefS { int a; float b[4]; };
// CHECK-LABEL: @bind_reference___
// CHECK: call void @take___REFAS1Cuni(ptr addrspace(1) %p
// CHECK: call void @take___REFAS1Cuni(ptr addrspace(1) %s
// CHECK: call void @take_float___REFAS1unf(ptr addrspace(1) %
// CHECK: call void @take___REFAS1Cuni(ptr addrspace(1) %
void bind_reference(AS1 uniform int *uniform p, AS1 uniform RefS *uniform s, uniform int i) {
    take(*p);
    take(s->a);
    take_float(s->b[i]);
    AS1 uniform int &r = p[i];
    take(r);
}

// The same through a function pointer: the argument, not only its type, is
// converted to the parameter.
typedef void (*TakeFn)(AS1 const uniform int &v, AS1 const void *uniform n);
// CHECK-LABEL: @bind_reference_indirect___
// CHECK: %[[P:.*]] = load ptr addrspace(1), ptr
// CHECK: %[[N:.*]] = addrspacecast ptr null to ptr addrspace(1)
// CHECK: call void %fn_load(ptr addrspace(1) %[[P]], ptr addrspace(1) %[[N]],
void bind_reference_indirect(uniform TakeFn fn, AS1 uniform int *uniform p) { fn(*p, NULL); }

// A uniform slice pointer cast to another space changes the space of its
// pointer and keeps its offset.
struct SliceS { int x; };
void take_slice(soa<8> SliceS *uniform q);
// CHECK-LABEL: @"uniform_slice_cast___
// CHECK: %[[PTR:.*]] = addrspacecast ptr addrspace(1) %{{.*}} to ptr
// CHECK: insertvalue { ptr, i32 } poison, ptr %[[PTR]], 0
void uniform_slice_cast(AS1 soa<8> SliceS *uniform p) { take_slice((soa<8> SliceS *uniform)p); }

// An array of another space decays implicitly to a pointer of its space.
void take_element(AS1 uniform int *uniform q);
// CHECK-LABEL: @array_decay___
// CHECK-NOT: addrspacecast
// CHECK: call void @take_element___{{.*}}(ptr addrspace(1)
void array_decay(AS1 uniform int (*uniform p)[8]) { take_element(*p); }

// The elements of slice pointers of another space are compared in that space.
// CHECK-LABEL: @"slice_member_cmp___
// CHECK: icmp eq ptr addrspace(1)
uniform bool slice_member_cmp(AS1 soa<8> SliceS *uniform a, AS1 soa<8> SliceS *uniform b) { return &a->x == &b->x; }

// Overloads see a local array in the default space and an array of another
// space in its space.
uniform int choose(uniform int *uniform p) { return 1; }
uniform int choose(AS1 const uniform int *uniform p) { return 2; }
// The calls are inlined: the stores of 1 and 2 tell which one was chosen.
// CHECK-LABEL: @choose_local___
// CHECK: store i32 1, ptr %return_value_memory.i
uniform int choose_local() {
    uniform int a[4];
    return choose(a);
}
// CHECK-LABEL: @choose_space___
// CHECK: store i32 2, ptr %return_value_memory.i
uniform int choose_space(AS1 uniform int (*uniform p)[4]) { return choose(*p); }

// An array of another space still binds to a reference to it before it
// decays to a pointer.
void pick(AS1 uniform int (&a)[4]);
void pick(AS1 const uniform int *uniform a);
// CHECK-LABEL: @pick_reference___
// CHECK: call void @pick___REFAS1uni_5B_4_5D_(
void pick_reference(AS1 uniform int (*uniform p)[4]) { pick(*p); }

// Overloads that differ only in the address space of a pointer get different
// names, and each call goes to its own: the calls are inlined, and the stores
// of 1 and 2 tell which one was called.
uniform int space_ovl(uniform int *varying p) { return 1; }
uniform int space_ovl(AS1 uniform int *varying p) { return 2; }
uniform int space_ovl_u(uniform int *uniform p) { return 1; }
uniform int space_ovl_u(AS1 uniform int *uniform p) { return 2; }
// CHECK-LABEL: @call_space_ovl___
// CHECK: store i32 1, ptr %return_value_memory.i,
// CHECK: store i32 2, ptr %return_value_memory.i{{[0-9]+}},
// CHECK: store i32 1, ptr %return_value_memory.i{{[0-9]+}},
// CHECK: store i32 2, ptr %return_value_memory.i{{[0-9]+}},
uniform int call_space_ovl(uniform int *varying p0, AS1 uniform int *varying p1, uniform int *uniform u0,
                           AS1 uniform int *uniform u1) {
    return space_ovl(p0) + space_ovl(p1) + space_ovl_u(u0) + space_ovl_u(u1);
}

// An array argument of another space decays to a pointer of its space also
// for a call through a function pointer.
typedef void (*TakeAS1)(AS1 uniform int *uniform);
// CHECK-LABEL: @call_decay___
// CHECK: call void %take_load(ptr addrspace(1)
void call_decay(uniform TakeAS1 take, AS1 uniform int (*uniform p)[4]) { take(*p); }

// A reference in another space than the array's isn't viable, so the pointer
// of the array's space is chosen; the call is inlined, and the store of 2
// tells it.
uniform int pick_space(uniform int (&a)[4]) { return 1; }
uniform int pick_space(AS1 uniform int *uniform a) { return 2; }
// CHECK-LABEL: @pick_space_caller___
// CHECK: store i32 2, ptr %return_value_memory.i
uniform int pick_space_caller(AS1 uniform int (*uniform p)[4]) { return pick_space(*p); }

// Any array converts to a void pointer.
void take_any(void *varying p);
// CHECK-LABEL: @array_to_void___
// CHECK: call void @take_any___vy_3C_unv_3E_(
void array_to_void(AS1 uniform int (*uniform p)[4]) { take_any(*p); }

// An array behind a varying pointer decays to a varying pointer: the uniform
// pointer overload isn't viable, so the void pointer one is chosen; the call
// is inlined, and the store of 1 tells it.
uniform int pick_var(void *varying a) { return 1; }
uniform int pick_var(AS1 varying int *uniform a) { return 2; }
// CHECK-LABEL: @pick_var_caller___
// CHECK: store i32 1, ptr %return_value_memory.i
uniform int pick_var_caller(AS1 varying int (*varying p)[4]) { return pick_var(*p); }
void take_var(AS1 varying int *uniform q);
void take_var(AS1 varying int *varying q);
// CHECK-LABEL: @take_var_caller___
// CHECK: call void @take_var___vy_3C_AS1vyi_3E_(
void take_var_caller(AS1 varying int (*varying p)[4]) { take_var(*p); }

// A reference to an array of another space decays to a pointer of its space.
void take_ref(AS1 uniform int *uniform a);
// CHECK-LABEL: @forward_ref___
// CHECK: call void @take_ref___un_3C_AS1uni_3E_(ptr addrspace(1)
void forward_ref(AS1 uniform int (&r)[4]) { take_ref(r); }

// An array behind a varying pointer decays to the pointer to its first
// element with the element type in storage, uniform here: the overload for
// pointers to varying elements isn't viable. The store of 1 tells the choice.
uniform int pick_elt(void *varying p, uniform int64 n) { return 1; }
uniform int pick_elt(AS1 varying int *varying p, uniform int32 n) { return 2; }
// CHECK-LABEL: @pick_elt_caller___
// CHECK: store i32 1, ptr %return_value_memory.i
uniform int pick_elt_caller(AS1 uniform int (*varying p)[4], uniform int32 n) { return pick_elt(*p, n); }

// A ?: of arrays of another space selects the pointers to their first
// elements in that space, also for members through a reference.
// CHECK-LABEL: @select_arrays___
// CHECK: select i1 %{{.*}}, ptr addrspace(1) %{{.*}}, ptr addrspace(1) %{{.*}}
uniform int select_arrays(uniform bool c, AS1 uniform int (*uniform p)[4], AS1 uniform int (*uniform q)[4]) {
    return (c ? *p : *q)[0];
}
struct Arrays {
    uniform int a[4];
    uniform int b[4];
};
// CHECK-LABEL: @select_members___
// CHECK: select i1 %{{.*}}, ptr addrspace(1) %{{.*}}, ptr addrspace(1) %{{.*}}
uniform int select_members(uniform bool c, AS1 uniform Arrays &s) { return (c ? s.a : s.b)[1]; }

// An array behind a varying pointer and a uniform pointer of its space select
// a varying pointer of that space.
// CHECK-LABEL: define <8 x ptr addrspace(1)> @select_varying___
// CHECK: phi <8 x ptr addrspace(1)> [ %p_load{{.*}}, %select_true ], [ %q_load{{.*}}, %select_false ]
AS1 uniform int *varying select_varying(uniform bool c, AS1 uniform int (*varying p)[4], AS1 uniform int *uniform q) {
    return c ? *p : q;
}

// An array that isn't an lvalue and the array member of a global in a
// constant ?: convert as on main.
struct Temp {
    int a[2];
};
uniform Temp make_temp();
// CHECK-LABEL: @select_temp___
// CHECK: store i32 8, ptr %return_value_memory
uniform int select_temp(uniform bool c, uniform int *uniform p) { return sizeof(c ? make_temp().a : p); }
struct Global {
    int a[4];
};
uniform Global global_arrays;
// The global global_select is checked at the top.
uniform int *uniform global_select = true ? global_arrays.a : NULL;
