/*
  Copyright (c) 2022-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#pragma once

#include "ISPCPass.h"

#ifdef ISPC_XE_ENABLED

namespace ispc {
/** This pass replaces LLVM intrinsics unsupported on Xe
 */

struct ReplaceLLVMIntrinsics
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
    : public llvm::RequiredPassInfoMixin<ReplaceLLVMIntrinsics> {
#else
    : public llvm::PassInfoMixin<ReplaceLLVMIntrinsics> {
#endif

    static bool isRequired() { return true; }
    llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);

  private:
    bool replaceUnspportedIntrinsics(llvm::BasicBlock &BB);
};

} // namespace ispc

#endif
