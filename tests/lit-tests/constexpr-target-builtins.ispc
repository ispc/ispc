// Copyright (c) 2026, Intel Corporation
// SPDX-License-Identifier: BSD-3-Clause

// RUN: %{ispc} %s --target=host --nowrap --emit-llvm-text -o - | FileCheck %s
// RUN: not %{ispc} %s --target=host --nostdlib --nowrap -DUSER_DECLARATION --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not %{ispc} %s --target=host --nowrap -DUSER_OVERLOAD --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not %{ispc} %s --target=host --nowrap -DUSER_DEFINITION --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=BUILTIN-DEF
// RUN: not %{ispc} %s --target=host --nowrap -DUSER_DEFINITION -DFOLD_FIRST --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=BUILTIN-DEF
// RUN: not %{ispc} %s --target=host --nowrap -DUSER_ALIAS --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=BUILTIN-DEF
// RUN: not %{ispc} %s --target=host --nowrap -DUSER_TEMPLATE --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=BUILTIN-DEF
// RUN: %{ispc} %s --target=host --nostdlib --nowrap -DUSER_DEFINITION --emit-llvm-text -o - | FileCheck %s --check-prefix=NO-STDLIB
// RUN: %{ispc} %s --target=host --nostdlib --nowrap -DUSER_TEMPLATE --emit-llvm-text -o - | FileCheck %s --check-prefix=NO-STDLIB
// RUN: %{ispc} %s --target=host --nostdlib --nowrap -DEXPLICIT_STDLIB -I "%S/../../stdlib/include" --emit-llvm-text -o - | FileCheck %s
// RUN: not %{ispc} %s --target=host --nostdlib --nowrap -DEXPLICIT_STDLIB -DUSER_DEFINITION -I "%S/../../stdlib/include" --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=BUILTIN-DEF

#define BUILTIN_ABI __attribute__((unmangled)) __attribute__((cdecl)) unmasked

#ifdef EXPLICIT_STDLIB
#include "stdlib.isph"
#endif

#if defined(USER_DECLARATION)
// A user declaration with the exact same name and signature has no builtin semantics.
BUILTIN_ABI uniform int32 __min_uniform_int32(uniform int32, uniform int32);
static_assert(__min_uniform_int32(10, 20) == 10);
#elif defined(USER_OVERLOAD)
// A user overload does not inherit the builtin overload's semantics.
uniform int64 __min_uniform_int32(uniform int64, uniform int64);
static_assert(__min_uniform_int32(10ll, 20ll) == 10ll);
// REJECT: Error: static_assert condition must be a compile-time constant.
#elif defined(USER_DEFINITION)
// Reject source definitions even if a call has already folded through the builtin declaration.
#ifdef FOLD_FIRST
static_assert(__min_uniform_int32(10, 20) == 10);
#endif
BUILTIN_ABI uniform int32 __min_uniform_int32(uniform int32 x, uniform int32 y) { return y; }

// With --nostdlib the name is available for ordinary definitions.
uniform int32 call_user_definition() { return __min_uniform_int32(10, 20); }
// NO-STDLIB-LABEL: @call_user_definition___
// NO-STDLIB: ret i32 20
#elif defined(USER_ALIAS)
// An unsigned overload has the same LLVM identity as the signed builtin.
BUILTIN_ABI uniform uint32 __min_uniform_int32(uniform uint32 x, uniform uint32 y) { return y; }
#elif defined(USER_TEMPLATE)
// An unmangled template instantiation would reuse the builtin's LLVM function.
template <typename T> BUILTIN_ABI uniform T __min_uniform_int32(uniform T x, uniform T y) { return y; }
uniform int32 call_user_definition() { return __min_uniform_int32<int32>(10, 20); }
#else

static_assert(min(-1, 10) == -1);
static_assert(max(0xffffffffu, 10u) == 0xffffffffu);
static_assert(saturating_sub((uniform uint8)1, (uniform uint8)2) == 0);
static_assert(intbits(floatbits(0x80000000u)) == 0x80000000u);

constexpr varying int8 sum = saturating_add((varying int8)(programIndex == 0 ? 126 : 10), (varying int8)2);

// CHECK-LABEL: @folded_sum___
// CHECK: ret <{{[0-9]+}} x i8> <i8 127, i8 12,
varying int8 folded_sum() { return sum; }

#endif

// BUILTIN-DEF: Error: Cannot define compiler builtin "__min_uniform_int32".
