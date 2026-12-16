/*
  Copyright (c) 2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "LowerPointerVectors.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/MapVector.h>
#include <llvm/IR/ConstantFold.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Operator.h>
#include <llvm/Transforms/Utils/Local.h>
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
#include <llvm/Transforms/Utils/MetadataUtils.h>
#endif

namespace ispc {

namespace {

/** The integer vector type of the pointer vectors that are lowered: integral
    pointers whose index width is the pointer width, so the integer is the
    address. Null otherwise. */
llvm::FixedVectorType *lIntVectorType(llvm::Type *type, const llvm::DataLayout &DL) {
    llvm::FixedVectorType *ptrsType = llvm::dyn_cast<llvm::FixedVectorType>(type);
    if (!ptrsType || !ptrsType->getElementType()->isPointerTy()) {
        return nullptr;
    }
    unsigned addrSpace = ptrsType->getPointerAddressSpace();
    if (DL.isNonIntegralAddressSpace(addrSpace) ||
        DL.getIndexSizeInBits(addrSpace) != DL.getPointerSizeInBits(addrSpace)) {
        return nullptr;
    }
    return llvm::cast<llvm::FixedVectorType>(DL.getIntPtrType(ptrsType));
}

/** v, a pointer, as an integer of type intType: the operand of an inttoptr,
    or a ptrtoint. */
llvm::Value *lScalarToInt(llvm::IRBuilder<> &builder, llvm::Value *v, llvm::Type *intType) {
    if (llvm::IntToPtrInst *i2p = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
        if (i2p->getOperand(0)->getType() == intType) {
            return i2p->getOperand(0);
        }
    }
    return builder.CreatePtrToInt(v, intType, llvm::Twine(v->getName()) + "_ptr2int");
}

/** The constant vector of pointers c as integers, lane by lane, so that no
    vector of pointers is left in it (a vector GEP constant expression
    becomes the integers of its scalar GEPs); nullptr if a lane isn't
    known. */
llvm::Constant *lConstantToInt(llvm::Constant *c, llvm::FixedVectorType *intVectorType) {
    llvm::SmallVector<llvm::Constant *, 16> lanes;
    for (unsigned i = 0; i < intVectorType->getNumElements(); ++i) {
        llvm::Constant *lane = c->getAggregateElement(i);
        if (lane == nullptr) {
            lane = llvm::ConstantFoldExtractElementInstruction(
                c, llvm::ConstantInt::get(llvm::Type::getInt32Ty(c->getContext()), i));
        }
        if (lane == nullptr) {
            return nullptr;
        }
        lanes.push_back(llvm::ConstantExpr::getPtrToInt(lane, intVectorType->getElementType()));
    }
    return llvm::ConstantVector::get(lanes);
}

/** v, a pointer or a vector of pointers, as the integer vector intVectorType:
    the operand of an inttoptr made here, or a ptrtoint. A scalar is
    broadcast. */
llvm::Value *lToInt(llvm::IRBuilder<> &builder, llvm::Value *v, llvm::FixedVectorType *intVectorType) {
    if (llvm::IntToPtrInst *i2p = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
        if (i2p->getOperand(0)->getType() == intVectorType) {
            return i2p->getOperand(0);
        }
    }
    if (v->getType()->isVectorTy()) {
        if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
            if (llvm::Constant *ints = lConstantToInt(c, intVectorType)) {
                return ints;
            }
        }
        return builder.CreatePtrToInt(v, intVectorType, llvm::Twine(v->getName()) + "_ptr2int");
    }
    llvm::Value *scalar = lScalarToInt(builder, v, intVectorType->getElementType());
    return builder.CreateVectorSplat(intVectorType->getNumElements(), scalar,
                                     llvm::Twine(scalar->getName()) + "_smear");
}

/** The instructions that may be dead after lowering: the inttoptrs made
    here and the operands of the instructions replaced. */
using MaybeDead = llvm::SmallVectorImpl<llvm::WeakTrackingVH>;

/** Erases inst, which has no uses left. */
void lErase(llvm::Instruction *inst, MaybeDead &maybeDead) {
    for (llvm::Value *operand : inst->operands()) {
        maybeDead.push_back(operand);
    }
    inst->eraseFromParent();
}

/** Replaces inst by value, or by inttoptr(value) made at the builder's
    insertion point if inst gives a vector of pointers. A new, unnamed value
    takes the name of inst. */
void lReplace(llvm::IRBuilder<> &builder, llvm::Instruction *inst, llvm::Value *value, MaybeDead &maybeDead) {
    std::string name = inst->getName().str();
    if (llvm::Instruction *valueInst = llvm::dyn_cast<llvm::Instruction>(value); valueInst && !valueInst->hasName()) {
        valueInst->takeName(inst);
    }
    if (inst->getType() != value->getType()) {
        value = builder.CreateIntToPtr(value, inst->getType(), name + "_int2ptr");
        maybeDead.push_back(value);
    }
    inst->replaceAllUsesWith(value);
    lErase(inst, maybeDead);
}

/** The byte offsets of the lanes of gep from its base, as the GEP computes
    them at the index width: each index extended or truncated to that width
    times the size it steps by, plus the constant offset. nullptr if LLVM
    can't tell the offset (a scalable type). */
llvm::Value *lGEPOffsets(llvm::IRBuilder<> &builder, llvm::GEPOperator *gep, llvm::FixedVectorType *intVectorType,
                         const llvm::DataLayout &DL) {
    unsigned bits = intVectorType->getScalarSizeInBits();
    llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variable;
    llvm::APInt constant(bits, 0);
    if (!gep->collectOffset(DL, bits, variable, constant)) {
        return nullptr;
    }
    llvm::Value *offsets = nullptr;
    for (auto &[index, scale] : variable) {
        llvm::Value *lanes =
            index->getType()->isVectorTy() ? index : builder.CreateVectorSplat(intVectorType->getNumElements(), index);
        lanes = builder.CreateSExtOrTrunc(lanes, intVectorType);
        if (!scale.isOne()) {
            lanes = builder.CreateMul(lanes, llvm::ConstantInt::get(intVectorType, scale));
        }
        offsets = offsets != nullptr ? builder.CreateAdd(offsets, lanes) : lanes;
    }
    if (offsets == nullptr || !constant.isZero()) {
        llvm::Value *c = llvm::ConstantInt::get(intVectorType, constant);
        offsets = offsets != nullptr ? builder.CreateAdd(offsets, c) : c;
    }
    return offsets;
}

/** Lowers select if it selects vectors of pointers, to a select of their
    integers. SPIR-V wants a condition with as many lanes as the values, so a
    scalar condition is splat to the lanes, also in a select of pointer-sized
    integers that InstCombine made of a select of pointers before this pass.
    Returns true if it changed select. */
bool lLowerSelect(llvm::IRBuilder<> &builder, llvm::SelectInst *select, const llvm::DataLayout &DL,
                  MaybeDead &maybeDead) {
    llvm::FixedVectorType *intVectorType = lIntVectorType(select->getType(), DL);
    llvm::Value *condition = select->getCondition();
    if (!intVectorType) {
        llvm::FixedVectorType *vectorType = llvm::dyn_cast<llvm::FixedVectorType>(select->getType());
        if (!vectorType || condition->getType()->isVectorTy() ||
            vectorType->getElementType() != DL.getIntPtrType(select->getContext())) {
            return false;
        }
        llvm::Value *splat = builder.CreateVectorSplat(vectorType->getNumElements(), condition);
        lReplace(builder, select,
                 builder.CreateSelect(splat, select->getTrueValue(), select->getFalseValue(), "", select), maybeDead);
        return true;
    }
    if (!condition->getType()->isVectorTy()) {
        condition = builder.CreateVectorSplat(intVectorType->getNumElements(), condition);
    }
    llvm::Value *intSelect = builder.CreateSelect(condition, lToInt(builder, select->getTrueValue(), intVectorType),
                                                  lToInt(builder, select->getFalseValue(), intVectorType), "", select);
    lReplace(builder, select, intSelect, maybeDead);
    return true;
}

/** Lowers inst if it is an operation on vectors of pointers: a GEP, an
    address space cast, a load, store, select, phi, insertelement,
    extractelement or shufflevector of vectors of pointers, a comparison of
    two, or the ptrtoint of one lowered here, and the scalar condition of a
    select of pointer-sized integers (lLowerSelect()). A vector of pointers
    that nothing uses is erased instead. Returns true if it did. */
bool lLower(llvm::Instruction *inst, const llvm::DataLayout &DL, MaybeDead &maybeDead) {
    llvm::IRBuilder<> builder(inst);
    builder.SetCurrentDebugLocation(inst->getDebugLoc());

    if (llvm::StoreInst *store = llvm::dyn_cast<llvm::StoreInst>(inst)) {
        llvm::FixedVectorType *intVectorType = lIntVectorType(store->getValueOperand()->getType(), DL);
        if (!intVectorType || store->isAtomic()) {
            return false;
        }
        llvm::Value *value = lToInt(builder, store->getValueOperand(), intVectorType);
        llvm::StoreInst *intStore =
            builder.CreateAlignedStore(value, store->getPointerOperand(), store->getAlign(), store->isVolatile());
        intStore->copyMetadata(*store);
        lErase(store, maybeDead);
        return true;
    }

    if (llvm::PtrToIntInst *p2i = llvm::dyn_cast<llvm::PtrToIntInst>(inst)) {
        // Only between pointer-width integers: a narrower or wider integer is
        // truncated or extended by the casts.
        llvm::IntToPtrInst *i2p = llvm::dyn_cast<llvm::IntToPtrInst>(p2i->getOperand(0));
        llvm::FixedVectorType *intVectorType = i2p ? lIntVectorType(i2p->getType(), DL) : nullptr;
        if (!intVectorType || i2p->getOperand(0)->getType() != intVectorType || p2i->getType() != intVectorType) {
            return false;
        }
        lReplace(builder, p2i, i2p->getOperand(0), maybeDead);
        return true;
    }

    if (llvm::ICmpInst *cmp = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
        llvm::FixedVectorType *intVectorType = lIntVectorType(cmp->getOperand(0)->getType(), DL);
        if (!intVectorType) {
            return false;
        }
        lReplace(builder, cmp,
                 builder.CreateICmp(cmp->getPredicate(), lToInt(builder, cmp->getOperand(0), intVectorType),
                                    lToInt(builder, cmp->getOperand(1), intVectorType)),
                 maybeDead);
        return true;
    }

    if (llvm::ExtractElementInst *extract = llvm::dyn_cast<llvm::ExtractElementInst>(inst)) {
        llvm::FixedVectorType *intVectorType = lIntVectorType(extract->getVectorOperandType(), DL);
        if (!intVectorType) {
            return false;
        }
        lReplace(builder, extract,
                 builder.CreateExtractElement(lToInt(builder, extract->getVectorOperand(), intVectorType),
                                              extract->getIndexOperand()),
                 maybeDead);
        return true;
    }

    if (llvm::SelectInst *select = llvm::dyn_cast<llvm::SelectInst>(inst)) {
        return lLowerSelect(builder, select, DL, maybeDead);
    }

    llvm::FixedVectorType *intVectorType = lIntVectorType(inst->getType(), DL);
    if (!intVectorType) {
        return false;
    }

    // An inttoptr isn't lowered, as it is the form the lowering gives, so one
    // that is dead from the start, like the address of a gather that
    // ImproveMemoryOps replaced at -O0, would reach SPIR-V, which can't
    // convert integers to a vector of pointers.
    if (llvm::isInstructionTriviallyDead(inst)) {
        maybeDead.push_back(inst);
        return true;
    }

    if (llvm::GetElementPtrInst *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(inst)) {
        llvm::Value *offsets = lGEPOffsets(builder, llvm::cast<llvm::GEPOperator>(gep), intVectorType, DL);
        if (offsets == nullptr) {
            return false;
        }
        llvm::Value *base = lToInt(builder, gep->getPointerOperand(), intVectorType);
        lReplace(builder, gep, builder.CreateAdd(base, offsets), maybeDead);
        return true;
    }

    if (llvm::AddrSpaceCastInst *cast = llvm::dyn_cast<llvm::AddrSpaceCastInst>(inst)) {
        // The address may change between the spaces (a private or local
        // address in the generic space), so each lane is cast as a scalar.
        llvm::FixedVectorType *sourceType = lIntVectorType(cast->getSrcTy(), DL);
        if (!sourceType || sourceType->getElementType() != intVectorType->getElementType()) {
            return false;
        }
        llvm::Value *source = lToInt(builder, cast->getOperand(0), sourceType);
        llvm::Type *fromPtr = cast->getSrcTy()->getScalarType();
        llvm::Type *toPtr = cast->getDestTy()->getScalarType();
        llvm::Value *result = llvm::PoisonValue::get(intVectorType);
        for (unsigned i = 0; i < intVectorType->getNumElements(); ++i) {
            llvm::Value *lane = builder.CreateIntToPtr(builder.CreateExtractElement(source, i), fromPtr);
            lane = builder.CreatePtrToInt(builder.CreateAddrSpaceCast(lane, toPtr), intVectorType->getElementType());
            result = builder.CreateInsertElement(result, lane, i);
        }
        lReplace(builder, cast, result, maybeDead);
        return true;
    }

    if (llvm::InsertElementInst *insert = llvm::dyn_cast<llvm::InsertElementInst>(inst)) {
        llvm::Value *element = lScalarToInt(builder, insert->getOperand(1), intVectorType->getElementType());
        lReplace(builder, insert,
                 builder.CreateInsertElement(lToInt(builder, insert->getOperand(0), intVectorType), element,
                                             insert->getOperand(2)),
                 maybeDead);
        return true;
    }

    if (llvm::ShuffleVectorInst *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(inst)) {
        llvm::FixedVectorType *sourceType = lIntVectorType(shuffle->getOperand(0)->getType(), DL);
        if (!sourceType) {
            return false;
        }
        lReplace(builder, shuffle,
                 builder.CreateShuffleVector(lToInt(builder, shuffle->getOperand(0), sourceType),
                                             lToInt(builder, shuffle->getOperand(1), sourceType),
                                             shuffle->getShuffleMask()),
                 maybeDead);
        return true;
    }

    if (llvm::LoadInst *load = llvm::dyn_cast<llvm::LoadInst>(inst)) {
        if (load->isAtomic()) {
            return false;
        }
        llvm::LoadInst *intLoad =
            builder.CreateAlignedLoad(intVectorType, load->getPointerOperand(), load->getAlign(), load->isVolatile());
        llvm::copyMetadataForLoad(*intLoad, *load);
        lReplace(builder, load, intLoad, maybeDead);
        return true;
    }

    if (llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
        // The integer of an incoming value is made before the terminator of
        // its block, which can't be done for the result of an invoke or before
        // a catchswitch, and the pointers after the phis, which a block that
        // only holds an EH pad like catchswitch doesn't allow.
        if (phi->getParent()->getFirstInsertionPt() == phi->getParent()->end()) {
            return false;
        }
        // An EH pad that uses the phi, like cleanuppad, comes before the
        // pointers.
        for (llvm::User *user : phi->users()) {
            if (llvm::Instruction *userInst = llvm::dyn_cast<llvm::Instruction>(user);
                userInst && userInst->isEHPad()) {
                return false;
            }
        }
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            llvm::Instruction *terminator = phi->getIncomingBlock(i)->getTerminator();
            if (phi->getIncomingValue(i) == terminator || terminator->isEHPad()) {
                return false;
            }
        }
        llvm::PHINode *intPhi =
            llvm::PHINode::Create(intVectorType, phi->getNumIncomingValues(), "", phi->getIterator());
        // A block may come in more than once, always with the same value.
        llvm::DenseMap<llvm::BasicBlock *, llvm::Value *> incoming;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            llvm::BasicBlock *block = phi->getIncomingBlock(i);
            llvm::Value *&value = incoming[block];
            if (!value) {
                llvm::IRBuilder<> blockBuilder(block->getTerminator());
                blockBuilder.SetCurrentDebugLocation(phi->getDebugLoc());
                value = lToInt(blockBuilder, phi->getIncomingValue(i), intVectorType);
            }
            intPhi->addIncoming(value, block);
        }
        builder.SetInsertPoint(phi->getParent()->getFirstInsertionPt());
        lReplace(builder, phi, intPhi, maybeDead);
        return true;
    }

    return false;
}

} // namespace

llvm::PreservedAnalyses LowerPointerVectorsPass::run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM) {
    llvm::TimeTraceScope FuncScope("LowerPointerVectorsPass::run", F.getName());
    const llvm::DataLayout &DL = F.getParent()->getDataLayout();
    // In program order, so that a value is lowered before the instructions
    // that use it in the same block, and its inttoptr is looked through. A
    // value that comes into a phi from a later block is lowered after the
    // phi took its ptrtoint, so the function is swept again until nothing
    // changes; the second sweep only folds those ptrtoints.
    bool changed = false;
    for (bool sweep = true; sweep;) {
        sweep = false;
        llvm::SmallVector<llvm::Instruction *, 64> insts;
        for (llvm::BasicBlock &bb : F) {
            for (llvm::Instruction &inst : bb) {
                insts.push_back(&inst);
            }
        }
        llvm::SmallVector<llvm::WeakTrackingVH, 64> maybeDead;
        for (llvm::Instruction *inst : insts) {
            sweep |= lLower(inst, DL, maybeDead);
        }
        llvm::RecursivelyDeleteTriviallyDeadInstructionsPermissive(maybeDead);
        changed |= sweep;
    }
    if (!changed) {
        return llvm::PreservedAnalyses::all();
    }
    llvm::PreservedAnalyses PA;
    PA.preserveSet<llvm::CFGAnalyses>();
    return PA;
}

} // namespace ispc
