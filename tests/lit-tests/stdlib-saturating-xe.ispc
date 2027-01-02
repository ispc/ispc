// Copyright (c) 2026, Intel Corporation
// SPDX-License-Identifier: BSD-3-Clause

// Saturation folds in the frontend and uses the Xe builtins for runtime operands.
// RUN: %{ispc} %s --target=xehpg-x8 --arch=xe64 --device=acm-g10 --nowrap --emit-llvm-text -o - | FileCheck %s --implicit-check-not='{{@llvm\.[su](add|sub)\.sat}}'
// REQUIRES: XE_ENABLED

static_assert(saturating_add((uniform int8)126, (uniform int8)2) == INT8_MAX);
static_assert(saturating_add((uniform uint16)65534, (uniform uint16)2) == UINT16_MAX);
static_assert(saturating_sub((uniform int32)INT32_MIN, (uniform int32)1) == INT32_MIN);

// CHECK-LABEL: spir_kernel void @saturate(
// CHECK-DAG: call <8 x i8> @llvm.genx.ssadd.sat.v8i8
// CHECK-DAG: call <8 x i16> @llvm.genx.uuadd.sat.v8i16
// CHECK-DAG: call <8 x i32> @llvm.genx.ssadd.sat.v8i32
task void saturate(uniform int8 s8[], uniform uint16 u16[], uniform int32 s32[]) {
    s8[programIndex] = saturating_add(s8[programIndex], s8[programIndex + programCount]);
    u16[programIndex] = saturating_add(u16[programIndex], u16[programIndex + programCount]);
    s32[programIndex] = saturating_sub(s32[programIndex], s32[programIndex + programCount]);
}
