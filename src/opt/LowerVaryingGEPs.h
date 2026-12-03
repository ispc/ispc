/*
  Copyright (c) 2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

/** @file LowerVaryingGEPs.h
    @brief Lowers the varying pointer operations of fresh frontend IR to
    integer operations.

    The frontend computes a varying pointer, a vector of pointers, with one
    byte GEP per indexing step: gep i8, base, offsets, where base is a scalar
    pointer or a vector of pointers and offsets is the byte offset of each
    lane at the pointer width. This pass rewrites each of them to
    inttoptr(splat(ptrtoint base) + offsets), and the loads, stores, selects,
    phis and comparisons of vectors of pointers to the same operations on
    integers, which is the IR that the optimizer expects for now. It is exact
    only on fresh frontend IR, so it runs right after IR generation, also when
    the stdlib bitcode is built.
*/

#pragma once

#include "ISPCPass.h"

namespace ispc {

/** Lowers the varying pointer operations in M; returns true if it changed
    anything. */
bool LowerVaryingGEPs(llvm::Module &M);

class LowerVaryingGEPsPass : public llvm::PassInfoMixin<LowerVaryingGEPsPass> {
  public:
    explicit LowerVaryingGEPsPass() {}

    static llvm::StringRef getPassName() { return "Lower varying GEPs"; }
    llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
};

} // namespace ispc
