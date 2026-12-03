/*
  Copyright (c) 2022-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#pragma once

#include "ISPCPass.h"

#ifdef ISPC_XE_ENABLED

namespace ispc {

/** This pass checks IR for Xe target and fix arguments for Xe intrinsics if needed.
    In case if unsupported statement is found, it reports error and stops compilation.
    Currently it performs 2 checks and 1 fix:
    1. double type support by target
    2. prefetch support by target and fixing prefetch args
    3. comparisons of vectors of pointers become comparisons of their addresses
 */

struct CheckIRForXeTarget : public llvm::PassInfoMixin<CheckIRForXeTarget> {

    llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);

  private:
    bool checkAndFixIRForXe(llvm::BasicBlock &BB);
};

} // namespace ispc

#endif
