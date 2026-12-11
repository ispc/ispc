/*
  Copyright (c) 2022-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "InstructionSimplify.h"
#include "builtins-decl.h"

#include <llvm/ADT/MapVector.h>
#include <llvm/Analysis/VectorUtils.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/Operator.h>

namespace ispc {

static llvm::Value *lSimplifyBoolVec(llvm::Value *value) {
    llvm::TruncInst *trunc = llvm::dyn_cast<llvm::TruncInst>(value);
    if (trunc != nullptr) {
        // Convert trunc({sext,zext}(i1 vector)) -> (i1 vector)
        llvm::SExtInst *sext = llvm::dyn_cast<llvm::SExtInst>(value);
        if (sext && sext->getOperand(0)->getType() == LLVMTypes::Int1VectorType) {
            return sext->getOperand(0);
        }

        llvm::ZExtInst *zext = llvm::dyn_cast<llvm::ZExtInst>(value);
        if (zext && zext->getOperand(0)->getType() == LLVMTypes::Int1VectorType) {
            return zext->getOperand(0);
        }
    }
    /*
      // This optimization has discernable benefit on the perf
      // suite on latest LLVM versions.
      // On 3.4+ (maybe even older), it can result in illegal
      // operations, so it's being disabled.
    llvm::ICmpInst *icmp = llvm::dyn_cast<llvm::ICmpInst>(value);
    if (icmp != nullptr) {
        // icmp(ne, {sext,zext}(foo), zeroinitializer) -> foo
        if (icmp->getSignedPredicate() == llvm::CmpInst::ICMP_NE) {
            llvm::Value *op1 = icmp->getOperand(1);
            if (llvm::isa<llvm::ConstantAggregateZero>(op1)) {
                llvm::Value *op0 = icmp->getOperand(0);
                llvm::SExtInst *sext = llvm::dyn_cast<llvm::SExtInst>(op0);
                if (sext)
                    return sext->getOperand(0);
                llvm::ZExtInst *zext = llvm::dyn_cast<llvm::ZExtInst>(op0);
                if (zext)
                    return zext->getOperand(0);
            }
        }

    }
    */
    return nullptr;
}

static bool lSimplifySelect(llvm::SelectInst *selectInst, llvm::BasicBlock::iterator iter) {
    if (selectInst->getType()->isVectorTy() == false) {
        return false;
    }
    Assert(selectInst->getOperand(1) != nullptr);
    Assert(selectInst->getOperand(2) != nullptr);
    llvm::Value *factor = selectInst->getOperand(0);

    // Simplify all-on or all-off mask values
    MaskStatus maskStatus = GetMaskStatusFromValue(factor);
    llvm::Value *value = nullptr;
    if (maskStatus == MaskStatus::all_on) {
        // Mask all on -> replace with the first select value
        value = selectInst->getOperand(1);
    } else if (maskStatus == MaskStatus::all_off) {
        // Mask all off -> replace with the second select value
        value = selectInst->getOperand(2);
    }
    if (value != nullptr) {
        ReplaceInstWithValueWrapper(iter, value);
        return true;
    }

    // Sometimes earlier LLVM optimization passes generate unnecessarily
    // complex expressions for the selection vector, which in turn confuses
    // the code generators and leads to sub-optimal code (particularly for
    // 8 and 16-bit masks).  We'll try to simplify them out here so that
    // the code generator patterns match..
    if ((factor = lSimplifyBoolVec(factor)) != nullptr) {
        llvm::Instruction *newSelect = llvm::SelectInst::Create(factor, selectInst->getOperand(1),
                                                                selectInst->getOperand(2), selectInst->getName());
        llvm::ReplaceInstWithInst(selectInst, newSelect);
        return true;
    }

    return false;
}

static bool lSimplifyCall(llvm::CallInst *callInst, llvm::BasicBlock::iterator iter) {
    llvm::Function *calledFunc = callInst->getCalledFunction();
    llvm::Module *M = callInst->getModule();

    // Turn a __movmsk call with a compile-time constant vector into the
    // equivalent scalar value.
    if (calledFunc == nullptr || calledFunc != M->getFunction(builtin::__movmsk)) {
        return false;
    }

    uint64_t mask = 0;
    if (GetMaskFromValue(callInst->getArgOperand(0), &mask) == true) {
        ReplaceInstWithValueWrapper(iter, LLVMInt64(mask));
        return true;
    }
    return false;
}

/** True when v is an element inserted into a poison vector, a shuffle of
    only its first vector, or a select of two such values or constants: a
    per-lane cast of v moves into it. Not into an undef vector, whose other
    lanes would become poison. */
static bool lCastMovesInto(llvm::Value *v, int depth = 0) {
    if (depth > 4) {
        return false;
    }
    if (llvm::InsertElementInst *insert = llvm::dyn_cast<llvm::InsertElementInst>(v)) {
        return llvm::isa<llvm::PoisonValue>(insert->getOperand(0));
    }
    if (llvm::ShuffleVectorInst *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(v)) {
        llvm::VectorType *sourceType = llvm::cast<llvm::VectorType>(shuffle->getOperand(0)->getType());
        const int sourceLanes = (int)sourceType->getElementCount().getKnownMinValue();
        return !sourceType->getElementCount().isScalable() &&
               llvm::all_of(shuffle->getShuffleMask(), [&](int lane) { return lane < sourceLanes; });
    }
    if (llvm::SelectInst *select = llvm::dyn_cast<llvm::SelectInst>(v)) {
        auto arm = [&](llvm::Value *a) { return llvm::isa<llvm::Constant>(a) || lCastMovesInto(a, depth + 1); };
        return arm(select->getTrueValue()) && arm(select->getFalseValue());
    }
    return false;
}

/** The per-lane cast of v to type, inserted before pos, moved into v as far
    as lCastMovesInto() allows: of an inserted element, the insert of the cast
    element; of a shuffle, the shuffle of the cast vector; of a select, the
    select of the cast values. */
static llvm::Value *lCastLanes(llvm::Instruction::CastOps opcode, llvm::Value *v, llvm::Type *type,
                               const llvm::Twine &name, llvm::Instruction *pos, int depth = 0) {
    auto at = [&](llvm::Instruction *inst) {
        inst->setDebugLoc(pos->getDebugLoc());
        return inst;
    };
    if (lCastMovesInto(v, depth)) {
        if (llvm::InsertElementInst *insert = llvm::dyn_cast<llvm::InsertElementInst>(v)) {
            llvm::Value *element = at(llvm::CastInst::Create(opcode, insert->getOperand(1), type->getScalarType(),
                                                             name + "_elt", pos->getIterator()));
            return at(llvm::InsertElementInst::Create(llvm::PoisonValue::get(type), element, insert->getOperand(2),
                                                      name, pos->getIterator()));
        }
        if (llvm::ShuffleVectorInst *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(v)) {
            llvm::VectorType *sourceType = llvm::cast<llvm::VectorType>(shuffle->getOperand(0)->getType());
            llvm::Value *inner =
                lCastLanes(opcode, shuffle->getOperand(0), llvm::VectorType::get(type->getScalarType(), sourceType),
                           name + "_lanes", pos, depth + 1);
            return at(new llvm::ShuffleVectorInst(inner, shuffle->getShuffleMask(), name, pos->getIterator()));
        }
        llvm::SelectInst *select = llvm::cast<llvm::SelectInst>(v);
        llvm::Value *t = lCastLanes(opcode, select->getTrueValue(), type, name + "_t", pos, depth + 1);
        llvm::Value *f = lCastLanes(opcode, select->getFalseValue(), type, name + "_f", pos, depth + 1);
        return at(llvm::SelectInst::Create(select->getCondition(), t, f, name, pos->getIterator()));
    }
    return at(llvm::CastInst::Create(opcode, v, type, name, pos->getIterator()));
}

/** ptrtoint or inttoptr of a splat, an insert into poison or a select of
    them, with the cast moved into it: the cast is per lane. Varying pointers
    are vectors of pointers whose values pass through such casts (pointer
    differences, pointers gathered as integers), and LLVM doesn't move a cast
    across a shuffle, an insert or a select of vectors, so the scalar folds
    that the integer form had, like ptrtoint(gep p, 20) - ptrtoint(p) = 20,
    would be lost. */
static bool lSimplifyPointerCastOfShuffle(llvm::CastInst *cast, llvm::BasicBlock::iterator iter) {
    if ((cast->getOpcode() != llvm::Instruction::PtrToInt && cast->getOpcode() != llvm::Instruction::IntToPtr) ||
        !cast->getType()->isVectorTy() || !lCastMovesInto(cast->getOperand(0))) {
        return false;
    }
    ReplaceInstWithValueWrapper(
        iter, lCastLanes(cast->getOpcode(), cast->getOperand(0), cast->getType(), cast->getName(), cast));
    return true;
}

/** A binary operator of two pointer integers inserted into poison vectors at
    the same lane, as the casts above leave them, as the insert of the
    operator of the integers, so that LLVM folds the scalars: the pointer
    difference ptrtoint(gep p, 20) - ptrtoint(p) is 20. LLVM's VectorCombine
    would scalarize it, which ISPC doesn't run. Only for ptrtoint elements,
    so that integer code without pointers is left as it is, and not for a
    division, whose poison lanes would be undefined behavior. */
static bool lSimplifyBinaryOfInserts(llvm::BinaryOperator *bop, llvm::BasicBlock::iterator iter) {
    if (!bop->getType()->isVectorTy() || bop->isIntDivRem()) {
        return false;
    }
    llvm::InsertElementInst *a = llvm::dyn_cast<llvm::InsertElementInst>(bop->getOperand(0));
    llvm::InsertElementInst *b = llvm::dyn_cast<llvm::InsertElementInst>(bop->getOperand(1));
    if (a == nullptr || b == nullptr || !llvm::isa<llvm::PoisonValue>(a->getOperand(0)) ||
        !llvm::isa<llvm::PoisonValue>(b->getOperand(0)) || !llvm::isa<llvm::ConstantInt>(a->getOperand(2)) ||
        a->getOperand(2) != b->getOperand(2) || !llvm::isa<llvm::PtrToIntOperator>(a->getOperand(1)) ||
        !llvm::isa<llvm::PtrToIntOperator>(b->getOperand(1))) {
        return false;
    }
    llvm::Instruction *scalar = llvm::BinaryOperator::Create(bop->getOpcode(), a->getOperand(1), b->getOperand(1),
                                                             llvm::Twine(bop->getName()) + "_elt", bop->getIterator());
    scalar->copyIRFlags(bop);
    scalar->setDebugLoc(bop->getDebugLoc());
    llvm::Instruction *vector = llvm::InsertElementInst::Create(llvm::PoisonValue::get(bop->getType()), scalar,
                                                                a->getOperand(2), bop->getName(), bop->getIterator());
    vector->setDebugLoc(bop->getDebugLoc());
    ReplaceInstWithValueWrapper(iter, vector);
    return true;
}

/** True when every stride of the GEP and every struct it indexes into, which
    bounds the offsets of its fields, fit in the given number of bits:
    collectOffset() takes them at the index width, so none may be more than it
    can count, as in a type larger than the address space. */
static bool lStridesFitIndexWidth(llvm::GEPOperator *gep, const llvm::DataLayout &DL, unsigned bits) {
    for (llvm::gep_type_iterator it = llvm::gep_type_begin(gep), end = llvm::gep_type_end(gep); it != end; ++it) {
        llvm::StructType *st = it.getStructTypeOrNull();
        llvm::TypeSize size =
            st != nullptr ? DL.getStructLayout(st)->getSizeInBytes() : it.getSequentialElementStride(DL);
        if (size.isScalable() || !llvm::isUIntN(bits, size.getFixedValue())) {
            return false;
        }
    }
    return true;
}

/** An equality comparison of a vector GEP from the scalar pointer p and the
    splat of p, as the comparison of the byte offsets of the GEP with zero:
    &a[i] == a is i == 0. The addresses are equal exactly where the offsets
    are zero at the index width, whatever the flags of the GEP. LLVM folds
    the comparison of a GEP with its base, but not with the splat of it. */
static bool lSimplifyCompareWithBaseSplat(llvm::ICmpInst *cmp, llvm::BasicBlock::iterator iter) {
    if (!cmp->isEquality() || !cmp->getType()->isVectorTy()) {
        return false;
    }
    for (unsigned k = 0; k < 2; ++k) {
        llvm::GEPOperator *gep = llvm::dyn_cast<llvm::GEPOperator>(cmp->getOperand(k));
        if (gep == nullptr || gep->getPointerOperandType()->isVectorTy() ||
            llvm::getSplatValue(cmp->getOperand(1 - k)) != gep->getPointerOperand()) {
            continue;
        }
        const llvm::DataLayout &DL = cmp->getModule()->getDataLayout();
        unsigned bits = DL.getIndexSizeInBits(gep->getPointerAddressSpace());
        if (!lStridesFitIndexWidth(gep, DL, bits)) {
            return false;
        }
        llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variable;
        llvm::APInt constant(bits, 0);
        if (!gep->collectOffset(DL, bits, variable, constant)) {
            return false;
        }
        llvm::IRBuilder<> builder(cmp);
        llvm::VectorType *offsetType = llvm::cast<llvm::VectorType>(DL.getIndexType(gep->getType()));
        llvm::Value *offset = nullptr;
        for (auto &[index, scale] : variable) {
            llvm::Value *lanes = index->getType()->isVectorTy()
                                     ? index
                                     : builder.CreateVectorSplat(offsetType->getElementCount(), index);
            lanes = builder.CreateSExtOrTrunc(lanes, offsetType);
            llvm::Value *term = builder.CreateMul(lanes, llvm::ConstantInt::get(offsetType, scale));
            offset = offset != nullptr ? builder.CreateAdd(offset, term) : term;
        }
        if (offset == nullptr || !constant.isZero()) {
            llvm::Value *c = llvm::ConstantInt::get(offsetType, constant);
            offset = offset != nullptr ? builder.CreateAdd(offset, c) : c;
        }
        llvm::Value *result =
            builder.CreateICmp(cmp->getPredicate(), offset, llvm::Constant::getNullValue(offsetType), cmp->getName());
        ReplaceInstWithValueWrapper(iter, result);
        return true;
    }
    return false;
}

bool InstructionSimplifyPass::simplifyInstructions(llvm::BasicBlock &bb) {
    DEBUG_START_BB("InstructionSimplify");

    bool modifiedAny = false;

    // Note: we do modify instruction list during the traversal, so the iterator
    // is moved forward before the instruction is processed.
    for (llvm::BasicBlock::iterator iter = bb.begin(), e = bb.end(); iter != e;) {
        llvm::BasicBlock::iterator curIter = iter++;
        llvm::SelectInst *selectInst = llvm::dyn_cast<llvm::SelectInst>(&*curIter);
        if (selectInst && lSimplifySelect(selectInst, curIter)) {
            modifiedAny = true;
            continue;
        }
        llvm::CallInst *callInst = llvm::dyn_cast<llvm::CallInst>(&*curIter);
        if (callInst && lSimplifyCall(callInst, curIter)) {
            modifiedAny = true;
            continue;
        }
        llvm::CastInst *castInst = llvm::dyn_cast<llvm::CastInst>(&*curIter);
        if (castInst && lSimplifyPointerCastOfShuffle(castInst, curIter)) {
            modifiedAny = true;
            continue;
        }
        llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(&*curIter);
        if (bop && lSimplifyBinaryOfInserts(bop, curIter)) {
            modifiedAny = true;
            continue;
        }
        llvm::ICmpInst *cmp = llvm::dyn_cast<llvm::ICmpInst>(&*curIter);
        if (cmp && lSimplifyCompareWithBaseSplat(cmp, curIter)) {
            modifiedAny = true;
            continue;
        }
    }

    DEBUG_END_BB("InstructionSimplify");

    return modifiedAny;
}

llvm::PreservedAnalyses InstructionSimplifyPass::run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM) {
    llvm::TimeTraceScope FuncScope("InstructionSimplifyPass::run", F.getName());
    bool modifiedAny = false;
    for (llvm::BasicBlock &BB : F) {
        modifiedAny |= simplifyInstructions(BB);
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
