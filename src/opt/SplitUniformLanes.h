/*
  Copyright (c) 2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

/** @file SplitUniformLanes.h
    @brief Splits the index of a varying GEP into its uniform part and the
    constants of the lanes, where the flags of the index arithmetic make the
    split exact.

    The frontend indexes with the extension of a narrow value, like
    sext(mul nsw (add nsw splat(i), <0, 1, 2, 3>), 3) for a[i + lane] of a
    12-byte element. LLVM soon distributes the multiply and drops the flags,
    and then the uniform part can't be split off exactly any more. This pass
    runs before that and emits gep T, (gep T, p, u), <c0, c1, ...>, which
    LLVM keeps: u is the uniform part at the index width, a scalar, and the
    lanes are constants. The split is exact in every lane whose index
    arithmetic keeps its flags; a lane that breaks one is poison in the
    original GEP.
*/

#pragma once

#include "ISPCPass.h"

namespace ispc {

struct SplitUniformLanesPass : public llvm::PassInfoMixin<SplitUniformLanesPass> {
    static llvm::StringRef getPassName() { return "Split uniform lanes"; }
    llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
};

} // namespace ispc
