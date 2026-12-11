// A declaration with a body whose declarator is not a function reports an
// error instead of crashing the compiler.

// RUN: not %{ispc} %s --target=host --nowrap -o /dev/null 2>&1 | FileCheck %s --implicit-check-not="Assertion failed"
// RUN: not %{ispc} %s --target=host --nowrap -o /dev/null -DUNION 2>&1 | FileCheck %s --check-prefix=CHECK-UNION --implicit-check-not="Assertion failed"
// RUN: not %{ispc} %s --target=host --nowrap -o /dev/null -DBLAH 2>&1 | FileCheck %s --check-prefix=CHECK-BLAH --implicit-check-not="Assertion failed"

#if defined(UNION)
// 'union' is lexed as an identifier, so it is the declarator here.
// CHECK-UNION: Warning: No type specified in declaration. Assuming int32.
// CHECK-UNION: Error: Declaration with a body is not a function.
typedef union { float f; int i; } U;
#elif defined(BLAH)
// CHECK-BLAH: Warning: No type specified in declaration. Assuming int32.
// CHECK-BLAH: Error: Declaration with a body is not a function.
typedef blah { float f; } U;
#else
// CHECK: 4075.ispc:[[@LINE+1]]:5: Error: Declaration with a body is not a function.
int x { }
// CHECK: 4075.ispc:[[@LINE+1]]:5: Error: Declaration with a body is not a function.
int *p { }
// CHECK: 4075.ispc:[[@LINE+1]]:5: Error: Declaration with a body is not a function.
int arr[4] { }
#endif
