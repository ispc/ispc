/*
  Copyright (c) 2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

/** @file LowerPointerVectors.h
    @brief Lowers the operations on vectors of pointers to the same operations
    on pointer-sized integers.

    SPIR-V has no vectors of pointers, so on Xe the varying pointers that are
    left once optimization is done become integers, the form that main
    emits: a GEP becomes the integer of its base plus its byte offsets, as
    the GEP computes them, and the loads, stores, selects, phis, comparisons,
    inserts, extracts and shuffles of vectors of pointers the same
    operations on integers. Function signatures already take varying
    pointers as integers on Xe.
*/

#pragma once

#include "ISPCPass.h"

namespace ispc {

struct LowerPointerVectorsPass : public llvm::PassInfoMixin<LowerPointerVectorsPass> {
    static llvm::StringRef getPassName() { return "Lower pointer vectors"; }
    llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
};

} // namespace ispc
