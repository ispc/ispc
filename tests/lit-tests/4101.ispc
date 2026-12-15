// Regression test for https://github.com/ispc/ispc/issues/4101
// An unsigned index i + programIndex may wrap from 2^32 - 1 to 0 between
// lanes, and with --wrap-signed-int a signed one from INT32_MAX to INT32_MIN.
// The lanes of such indices aren't linear, and the gather stays. With
// --no-wrap-signed-int the byte offset of a signed index doesn't overflow, and
// with the default 32-bit addressing the 32-bit byte offset of an unsigned
// index doesn't wrap (docs/ispc.rst): for elements of 2 bytes or more the
// index is then below 2^31, and the access of an int is a vector load. For
// int8 elements the index may still wrap. A signed index that comes from a
// conversion, of an int64 or of an unsigned int, may wrap in every
// configuration: only its own arithmetic doesn't. A foreach index starts each
// full iteration at a multiple of the gang size, so its lanes don't wrap
// between each other even with --wrap-signed-int.

// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --woff --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,ULOAD,SLOAD
// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --woff --addressing=64 --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,UGATHER,SLOAD
// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --woff --wrap-signed-int --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,UGATHER,SGATHER
// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --woff --addressing=64 --wrap-signed-int --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,UGATHER,SGATHER

// REQUIRES: X86_ENABLED

// UGATHER-LABEL: define void @direct(
// UGATHER-NOT: load <8 x i32>
// UGATHER: @llvm.x86.avx2.gather
// UGATHER: ret void
// ULOAD-LABEL: define void @direct(
// ULOAD-NOT: @llvm.x86.avx2.gather
// ULOAD: load <8 x i32>
// ULOAD: ret void
export void direct(uniform int p[], uniform unsigned int i, uniform int out[]) {
    unsigned int j = i + (unsigned int)programIndex;
    out[programIndex] = p[j];
}

// UGATHER-LABEL: define void @selected(
// UGATHER-NOT: load <8 x i32>
// UGATHER: @llvm.x86.avx2.gather
// UGATHER: ret void
// ULOAD-LABEL: define void @selected(
// ULOAD-NOT: @llvm.x86.avx2.gather
// ULOAD: load <8 x i32>
// ULOAD: ret void
export void selected(uniform int p[], uniform int q[], uniform bool b, uniform unsigned int i, uniform int out[]) {
    unsigned int j = i + (unsigned int)programIndex;
    uniform int *varying base = b ? &p[j] : &q[j];
    out[programIndex] = *base;
}

// CHECK-LABEL: define void @selected_i8(
// CHECK-NOT: load <8 x i8>
// CHECK: load i8
// CHECK-NOT: load <8 x i8>
// CHECK: ret void
export void selected_i8(uniform int8 p[], uniform int8 q[], uniform bool b, uniform unsigned int i, uniform int out[]) {
    unsigned int j = i + (unsigned int)programIndex;
    uniform int8 *varying base = b ? &p[j] : &q[j];
    out[programIndex] = *base;
}

// SGATHER-LABEL: define void @selected_signed(
// SGATHER-NOT: load <8 x i32>
// SGATHER: @llvm.x86.avx2.gather
// SGATHER: ret void
// SLOAD-LABEL: define void @selected_signed(
// SLOAD-NOT: @llvm.x86.avx2.gather
// SLOAD: load <8 x i32>
// SLOAD: ret void
export void selected_signed(uniform int p[], uniform int q[], uniform bool b, uniform int i, uniform int out[]) {
    int j = i + programIndex;
    uniform int *varying base = b ? &p[j] : &q[j];
    out[programIndex] = *base;
}

// CHECK-LABEL: define void @narrowed(
// CHECK-NOT: load <8 x i32>
// CHECK: @llvm.x86.avx2.gather
// CHECK: ret void
export void narrowed(uniform int p[], uniform int64 i, uniform int out[]) {
    int j = (int)(i + programIndex);
    out[programIndex] = p[j];
}

// CHECK-LABEL: define void @from_unsigned(
// CHECK-NOT: load <8 x i32>
// CHECK: @llvm.x86.avx2.gather
// CHECK: ret void
export void from_unsigned(uniform int p[], uniform unsigned int u, uniform int out[]) {
    int j = (int)(u + (unsigned int)programIndex);
    out[programIndex] = p[j];
}

// CHECK-LABEL: define void @foreach_copy(
// CHECK-NOT: @llvm.x86.avx2.gather
// CHECK: ret void
export void foreach_copy(uniform int p[], uniform int n, uniform int q[]) {
    foreach (i = 0 ... n)
        q[i] = p[i];
}
