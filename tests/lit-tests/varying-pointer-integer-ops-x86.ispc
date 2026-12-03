// Through a 32-bit pointer, a 64-bit integer keeps only its low 32 bits: the
// casts of varying pointers truncate and extend as those of uniform ones.

// RUN: %{ispc} %s --target=sse4-i32x4 --arch=x86 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s

// macOS doesn't support 32-bit x86.
// REQUIRES: X86_ENABLED && !MACOS_HOST

// CHECK-LABEL: @through_pointer___
// CHECK: and <4 x i64> %x, splat (i64 4294967295)
unmasked uint64 through_pointer(uint64 x) { return (uint64)((uniform int *varying)x); }
