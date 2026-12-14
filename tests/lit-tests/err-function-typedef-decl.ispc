// Copyright 2026, Intel Corporation
// SPDX-License-Identifier: BSD-3-Clause

// Declaring a function through a function typedef must report an error, not crash.
// RUN: not %{ispc} %s --target=host --nostdlib --nowrap --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=PLAIN --implicit-check-not="FATAL ERROR" --implicit-check-not="Assertion failed"
// RUN: not %{ispc} %s -DUNSIGNED --target=host --nostdlib --nowrap --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=UNSIGNED --implicit-check-not="FATAL ERROR" --implicit-check-not="Assertion failed"
// RUN: not %{ispc} %s -DDEFINE --target=host --nostdlib --nowrap --emit-llvm-text -o %t.ll 2>&1 | FileCheck %s --check-prefix=DEFINE --implicit-check-not="Error:" --implicit-check-not="Assertion failed"

typedef void G(int);

// PLAIN: Error: Declaring function "y" with a typedef'd function type is not supported.
// UNSIGNED: Error: "unsigned" qualifier is illegal with
// UNSIGNED: Error: Declaring function "y" with a typedef'd function type is not supported.
#if defined(UNSIGNED)
unsigned G y;
#elif defined(DEFINE)
// A body after a typedef'd function type does not define the function, even
// when a declaration with parameters came first.
void y(int a);
// DEFINE: err-function-typedef-decl.ispc:[[@LINE+1]]:3: Error: Declaring function "y" with a typedef'd function type is not supported.
G y { }
#else
G y;
#endif
