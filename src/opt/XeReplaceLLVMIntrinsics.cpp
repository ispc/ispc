/*
  Copyright (c) 2022-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "XeReplaceLLVMIntrinsics.h"

#ifdef ISPC_XE_ENABLED

#include <llvm/IR/IRBuilder.h>

namespace ispc {

static llvm::Value *lLowerSaturatingArithmetic(llvm::CallInst &call) {
    const auto operation = call.getIntrinsicID();
    switch (operation) {
    case llvm::Intrinsic::sadd_sat:
    case llvm::Intrinsic::ssub_sat:
    case llvm::Intrinsic::uadd_sat:
    case llvm::Intrinsic::usub_sat:
        break;
    default:
        return nullptr;
    }

    llvm::IRBuilder<> builder(&call);
    llvm::Type *type = call.getType();
    llvm::Value *lhs = call.getArgOperand(0);
    llvm::Value *rhs = call.getArgOperand(1);
    const bool isSigned = operation == llvm::Intrinsic::sadd_sat || operation == llvm::Intrinsic::ssub_sat;
    const auto genxAdd = isSigned ? llvm::GenXIntrinsic::genx_ssadd_sat : llvm::GenXIntrinsic::genx_uuadd_sat;
    llvm::Function *saturatingAdd =
        llvm::GenXIntrinsic::getGenXDeclaration(call.getModule(), genxAdd, {type, lhs->getType()});
    FixFunctionAttribute(*saturatingAdd, llvm::Attribute::ReadNone, llvm::MemoryEffects::none());

    if (operation == llvm::Intrinsic::sadd_sat || operation == llvm::Intrinsic::uadd_sat) {
        return builder.CreateCall(saturatingAdd, {lhs, rhs});
    }
    if (operation == llvm::Intrinsic::usub_sat) {
        // Complementing around saturating addition avoids the Xe compare/select miscompile.
        llvm::Value *sum = builder.CreateCall(saturatingAdd, {builder.CreateNot(lhs), rhs});
        return builder.CreateNot(sum);
    }

    llvm::Value *negatedRhs =
        builder.CreateCall(saturatingAdd, {builder.CreateNot(rhs), llvm::ConstantInt::get(type, 1)});
    llvm::Value *sum = builder.CreateCall(saturatingAdd, {lhs, negatedRhs});
    // Saturating negation maps MIN to MAX. The sum is one short for a negative lhs.
    llvm::Constant *minimum = llvm::ConstantInt::get(type, llvm::APInt::getSignedMinValue(type->getScalarSizeInBits()));
    llvm::Value *rhsIsMin = builder.CreateICmpEQ(rhs, minimum);
    llvm::Value *lhsIsNegative = builder.CreateICmpSLT(lhs, llvm::Constant::getNullValue(type));
    llvm::Value *correction = builder.CreateZExt(builder.CreateAnd(rhsIsMin, lhsIsNegative), type);
    return builder.CreateAdd(sum, correction);
}

bool ReplaceLLVMIntrinsics::replaceUnspportedIntrinsics(llvm::BasicBlock &bb) {
    DEBUG_START_BB("LLVM intrinsics replacement");
    std::vector<llvm::AllocaInst *> Allocas;

    llvm::Module *M = bb.getModule();
    bool modifiedAny = false;

restart:
    for (llvm::BasicBlock::iterator I = bb.begin(), E = --bb.end(); I != E; ++I) {
        llvm::Instruction *inst = &*I;
        if (llvm::CallInst *ci = llvm::dyn_cast<llvm::CallInst>(inst)) {
            llvm::Function *func = ci->getCalledFunction();
            if (func == nullptr || !func->isIntrinsic())
                continue;

            if (llvm::Value *result = lLowerSaturatingArithmetic(*ci)) {
                ci->replaceAllUsesWith(result);
                ci->eraseFromParent();
                modifiedAny = true;
                goto restart;
            } else if (func->getName() == "llvm.trap") {
                llvm::Type *argTypes[] = {LLVMTypes::Int1VectorType, LLVMTypes::Int16VectorType};
                // Description of parameters for genx_raw_send_noresult can be found in target-genx.ll
                auto Fn =
                    llvm::GenXIntrinsic::getGenXDeclaration(M, llvm::GenXIntrinsic::genx_raw_send_noresult, argTypes);
                llvm::SmallVector<llvm::Value *, 8> Args;
                Args.push_back(llvm::ConstantInt::get(LLVMTypes::Int32Type, 0));
                Args.push_back(llvm::ConstantVector::getSplat(
                    llvm::ElementCount::get(static_cast<unsigned int>(g->target->getNativeVectorWidth()), false),
                    llvm::ConstantInt::getTrue(*g->ctx)));

                Args.push_back(llvm::ConstantInt::get(LLVMTypes::Int32Type, 39));
                Args.push_back(llvm::ConstantInt::get(LLVMTypes::Int32Type, 33554448));
                llvm::Value *zeroMask = llvm::ConstantVector::getSplat(
                    llvm::ElementCount::get(static_cast<unsigned int>(g->target->getNativeVectorWidth()), false),
                    llvm::Constant::getNullValue(llvm::Type::getInt16Ty(*g->ctx)));
                Args.push_back(zeroMask);

                llvm::Instruction *newInst = llvm::CallInst::Create(Fn, Args, ci->getName());
                if (newInst != nullptr) {
                    llvm::ReplaceInstWithInst(ci, newInst);
                    modifiedAny = true;
                    goto restart;
                }
            } else if (func->getName() == "llvm.experimental.noalias.scope.decl") {
                // These intrinsics are not supported by backend so remove them.
                ci->eraseFromParent();
                modifiedAny = true;
                goto restart;
            } else if (func->getName().contains("llvm.abs")) {
                // Replace llvm.asb with llvm.genx.aba.alternative
                Assert(ci->getOperand(0));
                llvm::Type *argType = ci->getOperand(0)->getType();

                llvm::Type *Tys[2];
                Tys[0] = func->getReturnType(); // return type
                Tys[1] = argType;               // value type

                llvm::GenXIntrinsic::ID xeAbsID =
                    argType->isIntOrIntVectorTy() ? llvm::GenXIntrinsic::genx_absi : llvm::GenXIntrinsic::genx_absf;
                auto Fn = llvm::GenXIntrinsic::getGenXDeclaration(M, xeAbsID, Tys);
                Assert(Fn);
                llvm::Instruction *newInst = llvm::CallInst::Create(Fn, ci->getOperand(0), "");
                if (newInst != nullptr) {
                    LLVMCopyMetadata(newInst, ci);
                    llvm::ReplaceInstWithInst(ci, newInst);
                    modifiedAny = true;
                    goto restart;
                }
            }
        }
        // SPIR-V translator v15.0 doesn't support LLVM freeze instruction.
        // https://github.com/KhronosGroup/SPIRV-LLVM-Translator/issues/1140
        // Since it's used for optimization only, it's safe to just remove it.
        else if (llvm::FreezeInst *freeze = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
            llvm::Value *val = freeze->getOperand(0);
            freeze->replaceAllUsesWith(val);
            freeze->eraseFromParent();
            modifiedAny = true;
            goto restart;
        }
    }
    DEBUG_END_BB("LLVM intrinsics replacement");
    return modifiedAny;
}

llvm::PreservedAnalyses ReplaceLLVMIntrinsics::run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM) {
    llvm::TimeTraceScope FuncScope("ReplaceLLVMIntrinsics::run", F.getName());
    bool modifiedAny = false;
    for (llvm::BasicBlock &BB : F) {
        modifiedAny |= replaceUnspportedIntrinsics(BB);
    }
    if (!modifiedAny) {
        // No changes, all analyses are preserved.
        return llvm::PreservedAnalyses::all();
    }

    llvm::PreservedAnalyses PA;
    PA.preserveSet<llvm::CFGAnalyses>();
    return PA;
}

} // namespace ispc

#endif
