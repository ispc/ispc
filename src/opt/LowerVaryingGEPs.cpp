/*
  Copyright (c) 2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "LowerVaryingGEPs.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/IRBuilder.h>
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

/** v, a pointer or a vector of pointers, as the integer vector intVectorType:
    the operand of an inttoptr made here, or a ptrtoint. A scalar is broadcast
    with an insertelement and a shufflevector, as the frontend broadcasts. */
llvm::Value *lToInt(llvm::IRBuilder<> &builder, llvm::Value *v, llvm::FixedVectorType *intVectorType) {
    if (llvm::IntToPtrInst *i2p = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
        if (i2p->getOperand(0)->getType() == intVectorType) {
            return i2p->getOperand(0);
        }
    }
    if (v->getType()->isVectorTy()) {
        return builder.CreatePtrToInt(v, intVectorType, llvm::Twine(v->getName()) + "_ptr2int");
    }
    llvm::Value *scalar = lScalarToInt(builder, v, intVectorType->getElementType());
    llvm::Value *insert =
        builder.CreateInsertElement(llvm::PoisonValue::get(intVectorType), scalar, builder.getInt32(0),
                                    llvm::Twine(scalar->getName()) + "_smear_init");
    return builder.CreateShuffleVector(insert, llvm::PoisonValue::get(intVectorType),
                                       llvm::SmallVector<int, 16>(intVectorType->getNumElements(), 0),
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

/** The byte GEPs that the frontend makes for vectors of pointers: one index
    of the pointer width. */
bool lIsVaryingByteGEP(llvm::GetElementPtrInst *gep, llvm::FixedVectorType *intVectorType) {
    if (gep->getNumIndices() != 1 || !gep->getSourceElementType()->isIntegerTy(8)) {
        return false;
    }
    return gep->getOperand(1)->getType()->getScalarType() == intVectorType->getElementType();
}

/** Lowers inst if it is a varying pointer operation that main's optimizer
    sees as integer arithmetic: a byte GEP, a load, store, select, phi,
    insertelement, extractelement or shufflevector of vectors of pointers, a
    comparison of two, or the ptrtoint of one lowered here. Returns true if it
    did. */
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

    llvm::FixedVectorType *intVectorType = lIntVectorType(inst->getType(), DL);
    if (!intVectorType) {
        return false;
    }

    if (llvm::GetElementPtrInst *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(inst)) {
        if (!lIsVaryingByteGEP(gep, intVectorType)) {
            return false;
        }
        llvm::Value *base = lToInt(builder, gep->getPointerOperand(), intVectorType);
        llvm::Value *offsets = gep->getOperand(1);
        if (!offsets->getType()->isVectorTy()) {
            offsets = builder.CreateVectorSplat(intVectorType->getNumElements(), offsets);
        }
        lReplace(builder, gep, builder.CreateAdd(base, offsets), maybeDead);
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

    if (llvm::SelectInst *select = llvm::dyn_cast<llvm::SelectInst>(inst)) {
        llvm::Value *intSelect =
            builder.CreateSelect(select->getCondition(), lToInt(builder, select->getTrueValue(), intVectorType),
                                 lToInt(builder, select->getFalseValue(), intVectorType), "", select);
        lReplace(builder, select, intSelect, maybeDead);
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

bool LowerVaryingGEPs(llvm::Module &M) {
    // The integers are of the pointer width, which a module without a data
    // layout doesn't give: the default layout has 64-bit pointers also for a
    // 32-bit triple. ISPC always sets the layout; an input to ispc-opt may
    // not, and is left as it is, as by the rewrite of pointer vector globals.
    if (M.getDataLayoutStr().empty()) {
        return false;
    }
    const llvm::DataLayout &DL = M.getDataLayout();
    bool changed = false;
    for (llvm::Function &F : M) {
        // In program order, so that a value is lowered before the
        // instructions that use it in the same block, and its inttoptr is
        // looked through.
        llvm::SmallVector<llvm::Instruction *, 64> insts;
        for (llvm::BasicBlock &bb : F) {
            for (llvm::Instruction &inst : bb) {
                insts.push_back(&inst);
            }
        }
        llvm::SmallVector<llvm::WeakTrackingVH, 64> maybeDead;
        for (llvm::Instruction *inst : insts) {
            changed |= lLower(inst, DL, maybeDead);
        }
        // The optimizer then sees the IR that main makes, without the casts
        // that it would have to fold first.
        llvm::RecursivelyDeleteTriviallyDeadInstructionsPermissive(maybeDead);
    }
    return changed;
}

llvm::PreservedAnalyses LowerVaryingGEPsPass::run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM) {
    if (!LowerVaryingGEPs(M)) {
        return llvm::PreservedAnalyses::all();
    }
    llvm::PreservedAnalyses PA;
    PA.preserveSet<llvm::CFGAnalyses>();
    return PA;
}

} // namespace ispc
