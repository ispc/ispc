// Copyright (c) 2026, Intel Corporation
// SPDX-License-Identifier: BSD-3-Clause

// Xe lowers LLVM saturation for scalars and packed SSE lane shapes.
// RUN: %{ispc} %s --target=xehpg-x8 --arch=xe64 --device=acm-g10 --nostdlib --nowrap -O0 --emit-llvm-text -o - | FileCheck %s --implicit-check-not='{{call .*@llvm\.[su](add|sub)\.sat}}'
// RUN: %{ispc} %s --target=xehpg-x8 --arch=xe64 --device=acm-g10 --nostdlib --nowrap -O2 --emit-llvm-text -o - | FileCheck %s --implicit-check-not='{{call .*@llvm\.[su](add|sub)\.sat}}'
// RUN: %{ispc} %s --target=xehpg-x8 --arch=xe64 --device=acm-g10 --nostdlib --nowrap -O2 --off-phase=pre:last --emit-llvm-text -o - | FileCheck %s --implicit-check-not='{{call .*@llvm\.[su](add|sub)\.sat}}'
// REQUIRES: XE_ENABLED

// CHECK-LABEL: spir_kernel void @scalar(
// CHECK: [[INVERTED:%[a-zA-Z0-9_.]+]] = xor i32 {{.*}}, -1
// CHECK: [[SUM:%[a-zA-Z0-9_.]+]] = call i32 @llvm.genx.uuadd.sat.i32{{(\.i32)?}}(i32 [[INVERTED]], i32
// CHECK: xor i32 [[SUM]], -1
task void scalar(uniform uint32 out[], uniform uint32 a[], uniform uint32 b[]) {
    out[0] = @llvm.ispc.usub.sat(a[0], b[0]);
}

// CHECK-LABEL: spir_kernel void @packed_bytes(
// CHECK: [[INVERTED:%[a-zA-Z0-9_.]+]] = xor <16 x i8>
// CHECK: [[SUM:%[a-zA-Z0-9_.]+]] = call <16 x i8> @llvm.genx.uuadd.sat.v16i8{{(\.v16i8)?}}(<16 x i8> [[INVERTED]], <16 x i8>
// CHECK: xor <16 x i8> [[SUM]],
task void packed_bytes(uniform uint8<16> out[], uniform uint8<16> a[], uniform uint8<16> b[]) {
    out[0] = @llvm.ispc.usub.sat(a[0], b[0]);
}

// CHECK-LABEL: spir_kernel void @packed_words(
// CHECK: [[INVERTED:%[a-zA-Z0-9_.]+]] = xor <8 x i16>
// CHECK: [[SUM:%[a-zA-Z0-9_.]+]] = call <8 x i16> @llvm.genx.uuadd.sat.v8i16{{(\.v8i16)?}}(<8 x i16> [[INVERTED]], <8 x i16>
// CHECK: xor <8 x i16> [[SUM]],
// CHECK: call <8 x i16> @llvm.genx.uuadd.sat.v8i16
task void packed_words(uniform uint16<8> out[], uniform uint16<8> a[], uniform uint16<8> b[]) {
    out[0] = @llvm.ispc.usub.sat(a[0], b[0]);
    out[1] = @llvm.ispc.uadd.sat(a[0], b[0]);
}

// CHECK-LABEL: spir_kernel void @signed_bytes(
// CHECK-COUNT-3: call <16 x i8> @llvm.genx.ssadd.sat.v16i8
// CHECK: icmp eq <16 x i8>
// CHECK: icmp slt <16 x i8>
// CHECK: zext <16 x i1>
// CHECK: add <16 x i8>
task void signed_bytes(uniform int8<16> out[], uniform int8<16> a[], uniform int8<16> b[]) {
    out[0] = @llvm.ispc.sadd.sat(a[0], b[0]);
    out[1] = @llvm.ispc.ssub.sat(a[0], b[0]);
}
