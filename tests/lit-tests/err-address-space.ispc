// RUN: not %{ispc} --target=host --nowrap --nostdlib  %s -o t.o 2>&1 | FileCheck %s
// The arguments of calls through function pointers and the overloads of
// calls are checked earlier, while parsing, so their errors come first.
// RUN: not %{ispc} --target=host --nowrap --nostdlib  %s -o t.o 2>&1 | FileCheck %s --check-prefix=INDIRECT

#define ATTR __attribute__((address_space(1)))
#define ATTRN(N) __attribute__((address_space(N)))

// CHECK: Warning: "address_space" attribute is only allowed for pointer or reference types, "func_2".
ATTR void func_2();

// It is not yet supported to have __attribute__ in struct declaration.
// CHECK: Error: syntax error, unexpected '__attribute__'
struct S {
  ATTR void *ptr_str;
};

// CHECK: Warning: "address_space" attribute is only allowed for pointer or reference types, "x".
ATTRN(1) uniform int x;

// CHECK: Error: "address_space" attribute 20 is out of scope of supported [0, 4], "ptr_2".
ATTRN(20) uniform int * uniform ptr_2;

void func() {
    // CHECK: Warning: "address_space" attribute is only allowed for pointer or reference types, "l1".
    ATTRN(1) uniform int l1;

    // CHECK: Error: "address_space" attribute 20 is out of scope of supported [0, 4], "lptr".
    ATTRN(20) uniform int * uniform lptr;
}

// CHECK: Warning: "address_space" attribute is only allowed for pointer or reference types, "p1".
// CHECK: Error: "address_space" attribute 20 is out of scope of supported [0, 4], "pptr1".
void decl1(ATTRN(1) uniform int p1, ATTRN(20) uniform int * uniform pptr1);

// CHECK: Warning: "address_space" attribute is only allowed for pointer or reference types, "p2".
// CHECK: Error: "address_space" attribute 20 is out of scope of supported [0, 4], "pptr2".
void def1(ATTRN(1) uniform int p2, ATTRN(20) uniform int * uniform pptr2) { }

// CHECK: Error: Can't convert between pointer types with different address spaces "uniform int16 * uniform" and "uniform int16 addrspace(2) * uniform" for return statement.
ATTRN(2) uniform int16 *uniform func_3(uniform int16 *uniform x) { return x; }

// CHECK: Error: Can't convert from pointer type "uniform int16 addrspace(3) * uniform" to incompatible pointer type "uniform int8 * uniform" for return statement.
uniform int8 *uniform func_4(ATTRN(3) uniform int16 *uniform x) { return x; }

// CHECK: Error: Can't convert from reference type "uniform int8 addrspace(3) &" to incompatible reference type "uniform int8 &" for return statement.
uniform int8 &func_5(ATTRN(3) uniform int8 &x) { return x; }

// Adding const to the pointee doesn't make a conversion between address
// spaces valid, also for varying pointers.
// CHECK: Error: Can't convert between pointer types with different address spaces "uniform int32 addrspace(1) * varying" and "const uniform int32 * varying" for initializer.
void func_6(ATTR uniform int *uniform p) { const uniform int *varying q = &p[programIndex]; }

// A reference to memory of another space doesn't bind to a reference of the
// default space, also a const one.
void take_7(const uniform int &v);
// CHECK: Error: Can't convert from reference type "uniform int32 addrspace(1) &" to incompatible reference type "const uniform int32 &" for function call argument.
void func_7(ATTR uniform int *uniform p) { take_7(*p); }

// The same through a function pointer.
typedef void (*Take8)(const uniform int &v);
// INDIRECT: Error: Can't convert argument of type "uniform int32" to type "const uniform int32 &" for function call argument.
void func_8(uniform Take8 fn, ATTR uniform int *uniform p) { fn(*p); }

// An array of another space doesn't decay implicitly to a pointer of the
// default space.
void take_9(uniform int *uniform q);
// INDIRECT: Error: Unable to find any matching overload for call to function "take_9".
void func_9(ATTR uniform int (*uniform p)[8]) { take_9(*p); }

// An array behind a varying pointer has a first element in each program
// instance, which a uniform pointer can't hold.
void take_10(ATTR varying int *uniform q);
// INDIRECT: Error: Unable to find any matching overload for call to function "take_10".
void func_10(ATTR varying int (*varying p)[4]) { take_10(*p); }

// The same through a function pointer and in an initializer.
typedef void (*Take11)(ATTR varying int *uniform a);
// INDIRECT: Error: Can't convert argument of type "varying int32[4]" to type "varying int32 addrspace(1) * uniform" for function call argument.
void func_11(uniform Take11 fn, ATTR varying int (*varying p)[4]) { fn(*p); }
// INDIRECT: Error: Can't convert from type "varying int32 addrspace(1) * varying" to type "varying int32 addrspace(1) * uniform" for initializer.
void func_12(ATTR varying int (*varying p)[4]) { ATTR varying int *uniform q = *p; }
