// A single value in braces initializes a scalar, an enum or a pointer as the
// value alone does: a varying value for a uniform variable is diagnosed once,
// also when it is a cast of a constant sizeof, an integer doesn't convert to
// an enum, an array decays to the address of its first element, also for a
// row or a member, and an overloaded function is resolved by the type of the
// pointer, also in nested braces in a list. The elements of a list for SOA
// data initialize its lanes.

// RUN: %{ispc} %s --target=avx2-i32x8 -O0 --nowrap --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=OPT
// RUN: not %{ispc} %s --target=avx2-i32x8 -O0 --nowrap -DERRORS --emit-llvm-text -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

// REQUIRES: X86_ENABLED

#ifdef ERRORS
// The errors in globals come first, then those in functions.
// ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Can't convert from type "varying int32" to type "uniform int32" for initializer.
static uniform int varyingSize = {(varying int)sizeof(uniform int)};
// ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Can't convert from type "varying int32" to type "uniform int32" for initializer.
static uniform int varyingConst = {(varying int)4};
enum E { A, B };
// ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Type conversion from "const uniform int32" to "uniform enum E" for initializer is not possible
static uniform E enumFromInt = {1};
uniform int g;
// ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Can't convert from pointer type "uniform int32 * uniform" to incompatible pointer type "varying int32 * uniform" for initializer.
static varying int *uniform varyingPtr = {&g};
// An element through a pointer isn't at a constant address.
uniform int ga[4];
static uniform int *uniform gq = ga;
// ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "elemOfPtr" must be a constant.
static uniform int *uniform elemOfPtr = &gq[1];
// The index of SOA data isn't a position in memory.
struct SoaP {
    int a[3];
};
static soa<8> SoaP soaArr[8];
// ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "soaDecay" must be a constant.
static void *uniform soaDecay = {soaArr[1].a};
// A value in nested braces converts as the value does.
struct Ref {
    varying int *uniform p;
};
// ERR: [[@LINE+2]]:{{[0-9]+}}: Error: Can't convert from pointer type "uniform int32 * uniform" to incompatible pointer type "varying int32 * uniform" for initializer list.
// ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "nestedRef" must be a constant.
static uniform Ref nestedRef = {{&ga[1]}};

uniform int localVaryingSize() {
    // ERR: [[@LINE+2]]:{{[0-9]+}}: Error: Can't convert from type "varying int32" to type "uniform int32" for initializer.
    // ERR-NOT: Error
    uniform int n = {(varying int)sizeof(uniform int)};
    return n;
}
void staticFromInt() {
    // ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Type conversion from "const uniform int32" to "uniform int32 * uniform" for initializer is not possible
    static uniform int *uniform p = {14};
}
bool nestedLocal() {
    // ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Can't convert from pointer type "uniform int32 * uniform" to incompatible pointer type "varying int32 * uniform" for initializer list.
    varying int *uniform a[1] = {{&ga[1]}};
    return a[0] != NULL;
}
#else
uniform int arr[4];
static uniform int rows[2][2] = {{1, 2}, {3, 4}};
uniform int h() { return 1; }

// The globals come first in the output.
// CHECK: @decayed = internal global ptr @arr
static uniform int *uniform decayed = {arr};
// CHECK: @row = internal global ptr getelementptr ([2 x [2 x i32]], ptr @rows, i64 0, i64 1, i32 0)
static uniform int *uniform row = {rows[1]};
// CHECK: @unbracedRow = internal global ptr getelementptr ([2 x [2 x i32]], ptr @rows, i64 0, i64 1, i32 0)
static uniform int *uniform unbracedRow = rows[1];
struct S {
    uniform int tag;
    uniform int a[2];
};
static uniform S gs = {1, {2, 3}};
// CHECK: @member = internal global ptr getelementptr (%v8_uniform_S, ptr @gs, i64 0, i32 1, i32 0)
static uniform int *uniform member = {gs.a};
// CHECK: @memberElement = internal global ptr getelementptr (%v8_uniform_S, ptr @gs, i64 0, i32 1, i64 1)
static uniform int *uniform memberElement = &gs.a[1];
struct URef {
    uniform int *uniform p;
};
// CHECK: @nestedDecay = internal global %v8_uniform_URef { ptr getelementptr (%v8_uniform_S, ptr @gs, i64 0, i32 1, i32 0) }
static uniform URef nestedDecay = {{gs.a}};
// CHECK: @nestedArray = internal global [2 x ptr] [ptr getelementptr (%v8_uniform_S, ptr @gs, i64 0, i32 1, i32 0), ptr getelementptr (%v8_uniform_S, ptr @gs, i64 0, i32 1, i64 1)]
static uniform int *uniform nestedArray[2] = {{gs.a}, {&gs.a[1]}};
// An unsized array and a struct of an array of structs, at any depth.
static uniform int *uniform nestedUnsized[] = {{gs.a}, {&gs.a[1]}};
struct Outer {
    uniform URef r[2];
    uniform int k;
};
static uniform Outer nestedDeep = {{{{gs.a}}, {&gs.a[1]}}, {{4}}};
// CHECK: @funcPtr = internal global ptr @h___
static uniform int (*uniform funcPtr)() = {h};
// CHECK: @boolSize = internal global i8 -1
static uniform bool boolSize = {(uniform bool)4};
// CHECK: @varyingFromInt = internal global <8 x i32> splat (i32 3)
static varying int varyingFromInt = {3};

uniform int *uniform useDecayed() { return decayed; }
// OPT-LABEL: @useNested___
// OPT: ret i32 21
uniform int useNested() {
    return *nestedDecay.p + *nestedArray[0] + *nestedArray[1] + *nestedUnsized[0] + *nestedUnsized[1] +
           *nestedDeep.r[0].p + *nestedDeep.r[1].p + nestedDeep.k;
}
// OPT-LABEL: @useRow___
// OPT: ret i32 6
uniform int useRow() { return row[0] + unbracedRow[0]; }
// OPT-LABEL: @useMember___
// OPT: ret i32 5
uniform int useMember() { return member[0] + *memberElement; }
uniform int useFuncPtr() { return funcPtr(); }
uniform bool useBoolSize() { return boolSize; }
int useVaryingFromInt() { return varyingFromInt; }

// A row of a local initializer is the row, not the start of the array.
// OPT-LABEL: @localRow___
// OPT: ret i32 3
uniform int localRow() {
    uniform int *uniform p = {rows[1]};
    return p[0];
}

uniform int f(uniform int x) { return x + 1; }
uniform int f(uniform float x) { return 42; }
// OPT-LABEL: @overloaded___
// OPT: ret i32 8
uniform int overloaded() {
    uniform int (*uniform p)(uniform int) = {f};
    return p(7);
}

// The overload is resolved also for a constant member of a struct.
struct FnS {
    uniform int k;
    uniform int (*uniform p)(uniform int);
};
// OPT-LABEL: @overloadedMember___
// OPT: ret i32 8
uniform int overloadedMember() {
    uniform FnS s = {1, {f}};
    return s.p(7);
}

// A varying address is a constant per lane, smeared only from a uniform one.
static void *varying varyingSum = {arr + programIndex};
static void *varying varyingAddr = {&arr[programIndex]};
// OPT-LABEL: @varyingStatic___
// OPT: ret <8 x i32> <i32 0, i32 2, i32 4, i32 6, i32 8, i32 10, i32 12, i32 14>
int varyingStatic() {
    return ((uniform int *varying)varyingSum - arr) + ((uniform int *varying)varyingAddr - arr);
}

// OPT-LABEL: @varyingPtr___
// OPT: ret <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
int varyingPtr() {
    void *varying p = {arr + programIndex};
    return (uniform int *varying)p - arr;
}

struct P {
    int x;
};
// The list {a} gives lane 0 of s[0].x and zeros the others.
// OPT-LABEL: @soaLanes___
// OPT: ret i32 %a
uniform int soaLanes(uniform int a) {
    soa<8> P s[4] = {{{a}}};
    return s[0].x + s[1].x;
}
#endif
