// Overload resolution doesn't warn about a const-discarding conversion to a
// candidate that isn't called; the conversion of an argument for the selected
// function still warns. A const array converts to any void pointer, as
// memcpy() takes it, and not to a pointer to its elements without const.

// RUN: %{ispc} %s --target=host --nowrap --nostdlib -O2 --werror --wno-perf -o %t.o
// RUN: %{ispc} %s --target=host --nowrap --nostdlib -O2 -DDISCARD -o %t.o 2>&1 | FileCheck %s
// RUN: not %{ispc} %s --target=host --nowrap --nostdlib -O2 -DCONST_ARRAY -o %t.o 2>&1 | FileCheck %s --check-prefix=CONST

uniform int pick(const uniform int *uniform p, uniform int32 n) { return 1; }
uniform int pick(uniform int *uniform p, uniform int64 n) { return 2; }
uniform int from_array(uniform int32 n) {
    const uniform int a[2] = {1, 2};
    return pick(a, n);
}

uniform int pick_v(const uniform int *uniform p, uniform int32 n) { return 1; }
uniform int pick_v(uniform int *varying p, uniform int64 n) { return 2; }
uniform int from_pointer(const uniform int *uniform q, uniform int32 n) { return pick_v(q, n); }

#ifdef DISCARD
uniform int take(uniform int *uniform p) { return 3; }
// CHECK: Warning: Converting from const pointer type "const uniform int32 * uniform" to pointer type "uniform int32 * uniform" for function call argument discards const qualifier.
uniform int discard(const uniform int *uniform q) { return take(q); }
#endif

// A const array converts to a void pointer in a call, also of an overloaded
// function, and in an initializer, also an soa<> array.
void copy(void *uniform dst, void *uniform src, uniform int32 n);
uniform int which(void *uniform p) { return 1; }
uniform int which(uniform float *uniform p) { return 2; }
struct SoaS {
    int x;
};
const soa<8> SoaS soa_table[8];
void *uniform soa_void = soa_table;
uniform int to_void(uniform int out[]) {
    static const uniform int table[2] = {1, 2};
    copy(out, table, 2);
    void *uniform v = table;
    const void *varying cv = table;
    return which(table);
}

// An array of pointers to const elements doesn't convert to a pointer to
// pointers to mutable elements, so the void pointer overload is chosen,
// without a warning.
uniform int nested(uniform int *uniform *uniform p, uniform int32 n) { return 1; }
uniform int nested(void *uniform p, uniform int64 n) { return 2; }
uniform int nested_caller(uniform int32 n) {
    const uniform int *uniform a[2];
    return nested(a, n);
}

#ifdef CONST_ARRAY
// A call through a function pointer checks its arguments while parsing, so
// its error comes first.
typedef void (*Write)(uniform int *uniform);
// CONST: Error: Can't convert argument of type "const uniform int32[2]" to type "uniform int32 * uniform" for function call argument.
void write_indirect(uniform Write w) {
    const uniform int a[2] = {1, 2};
    w(a);
}
void write(uniform int *uniform p);
// CONST: Error: Can't convert from incompatible array type "const uniform int32[2]" to pointer type "uniform int32 * uniform" for function call argument.
void write_const() {
    const uniform int a[2] = {1, 2};
    write(a);
}
// CONST: Error: Can't convert from incompatible array type "const uniform int32[2]" to pointer type "uniform int32 * uniform" for initializer.
void init_const() {
    const uniform int a[2] = {1, 2};
    uniform int *uniform p = a;
}
// CONST: Error: Can't convert from incompatible array type "const uniform int32 * uniform[2]" to pointer type "uniform int32 * uniform * uniform" for initializer.
void init_nested() {
    const uniform int *uniform a[2];
    uniform int *uniform *uniform p = a;
}
#endif
