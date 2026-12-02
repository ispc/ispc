/*
  Copyright (c) 2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "SplitUniformLanes.h"

#include <llvm/Analysis/VectorUtils.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/Transforms/Utils/Local.h>

namespace ispc {

namespace {

/** How a narrow value is extended to the index width. */
enum class Extension : uint8_t { Sign, Zero };

/** The index of a GEP as the sum of uniform values times their coefficients
    and a constant per lane, at the index width. */
struct LaneSplit {
    struct Uniform {
        llvm::Value *value; ///< a vector with the same value in every lane (see lScalar()), or a scalar
        Extension extension;
        llvm::APInt coefficient;
    };
    llvm::SmallVector<Uniform, 4> uniforms;
    llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> lanes;
    unsigned nodes = 0;
};

/** The constant c, an integer of at most the index width, extended to it. */
llvm::APInt lExtend(const llvm::APInt &c, Extension extension, unsigned bits) {
    return extension == Extension::Sign ? c.sext(bits) : c.zext(bits);
}

/** The scalar that every lane of v holds, made with builder: the scalar of a
    splat, or the same operations on the scalars of uniform operands. With no
    builder, only whether there is one: v itself if so, else nullptr. Lane 0
    isn't read, as it may be poison in a splat whose mask leaves it out. */
llvm::Value *lScalar(llvm::Value *v, llvm::IRBuilder<> *builder, unsigned depth = 0) {
    if (!v->getType()->isVectorTy()) {
        return v;
    }
    if (llvm::Value *scalar = llvm::getSplatValue(v)) {
        return builder != nullptr ? scalar : v;
    }
    if (depth > 4) {
        return nullptr;
    }
    if (llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        // Not a division: its lanes may trap, and a scalar would trap too.
        if (bop->isIntDivRem()) {
            return nullptr;
        }
        llvm::Value *op0 = lScalar(bop->getOperand(0), builder, depth + 1);
        llvm::Value *op1 = op0 != nullptr ? lScalar(bop->getOperand(1), builder, depth + 1) : nullptr;
        if (op1 == nullptr) {
            return nullptr;
        }
        if (builder == nullptr) {
            return v;
        }
        llvm::BinaryOperator *scalar = llvm::BinaryOperator::Create(bop->getOpcode(), op0, op1);
        scalar->copyIRFlags(bop);
        return builder->Insert(scalar);
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v); cast != nullptr && cast->isIntegerCast()) {
        llvm::Value *op = lScalar(cast->getOperand(0), builder, depth + 1);
        if (op == nullptr || builder == nullptr) {
            return op != nullptr ? v : nullptr;
        }
        llvm::CastInst *scalar = llvm::CastInst::Create(cast->getOpcode(), op, cast->getDestTy()->getScalarType());
        scalar->copyIRFlags(cast);
        return builder->Insert(scalar);
    }
    return nullptr;
}

/** Adds v * coefficient, v extended to the index width as extension says, to
    split. The parts are summed at the index width, so they equal the
    extension of v if every operation that is looked through below an
    extension can't wrap in the way that extension needs: nsw below a sign
    extension, nuw below a zero extension. A disjoint or is both. Returns
    false if v is not a sum of uniform values and constants times constants. */
bool lSplit(llvm::Value *v, Extension extension, const llvm::APInt &coefficient, LaneSplit &split) {
    if (++split.nodes > 64) {
        return false;
    }
    const unsigned bits = coefficient.getBitWidth();
    llvm::Type *type = v->getType();
    if (!type->isIntOrIntVectorTy() || type->getScalarSizeInBits() > bits) {
        return false;
    }
    const bool wide = type->getScalarSizeInBits() == bits;

    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
        for (unsigned i = 0; i < split.lanes.size(); ++i) {
            llvm::ConstantInt *lane = llvm::dyn_cast_or_null<llvm::ConstantInt>(
                type->isVectorTy() ? c->getAggregateElement(i) : llvm::dyn_cast<llvm::ConstantInt>(c));
            if (lane == nullptr) {
                return false;
            }
            split.lanes[i] += lExtend(lane->getValue(), extension, bits) * coefficient;
        }
        return true;
    }
    if (!type->isVectorTy() || lScalar(v, nullptr) != nullptr) {
        split.uniforms.push_back({v, extension, coefficient});
        return true;
    }

    llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (inst == nullptr) {
        return false;
    }
    // The operation can't wrap in the way the extension above it needs. At
    // the index width the parts wrap like the address.
    auto noWrap = [&]() {
        if (wide) {
            return true;
        }
        llvm::OverflowingBinaryOperator *op = llvm::cast<llvm::OverflowingBinaryOperator>(inst);
        return extension == Extension::Sign ? op->hasNoSignedWrap() : op->hasNoUnsignedWrap();
    };
    const llvm::APInt *k = nullptr;
    switch (inst->getOpcode()) {
    case llvm::Instruction::SExt:
        // zext(sext x) isn't a sum of the extended parts of x.
        if (extension != Extension::Sign) {
            return false;
        }
        return lSplit(inst->getOperand(0), Extension::Sign, coefficient, split);
    case llvm::Instruction::ZExt:
        // A zext nneg below a sext is a sext.
        return lSplit(inst->getOperand(0),
                      inst->hasNonNeg() && extension == Extension::Sign ? Extension::Sign : Extension::Zero,
                      coefficient, split);
    case llvm::Instruction::Add:
        return noWrap() && lSplit(inst->getOperand(0), extension, coefficient, split) &&
               lSplit(inst->getOperand(1), extension, coefficient, split);
    case llvm::Instruction::Or:
        return llvm::cast<llvm::PossiblyDisjointInst>(inst)->isDisjoint() &&
               lSplit(inst->getOperand(0), extension, coefficient, split) &&
               lSplit(inst->getOperand(1), extension, coefficient, split);
    case llvm::Instruction::Sub:
        return noWrap() && lSplit(inst->getOperand(0), extension, coefficient, split) &&
               lSplit(inst->getOperand(1), extension, -coefficient, split);
    case llvm::Instruction::Mul:
        for (unsigned i = 0; i < 2; ++i) {
            if (llvm::PatternMatch::match(inst->getOperand(i), llvm::PatternMatch::m_APInt(k))) {
                return noWrap() &&
                       lSplit(inst->getOperand(1 - i), extension, coefficient * lExtend(*k, extension, bits), split);
            }
        }
        return false;
    case llvm::Instruction::Shl:
        if (llvm::PatternMatch::match(inst->getOperand(1), llvm::PatternMatch::m_APInt(k)) &&
            k->ult(type->getScalarSizeInBits())) {
            return noWrap() && lSplit(inst->getOperand(0), extension, coefficient.shl(k->getZExtValue()), split);
        }
        return false;
    default:
        return false;
    }
}

/** Splits the index of gep, a GEP of a scalar pointer with one index that is
    an extension of a narrow vector value, if that is exact. Returns true if
    it did. */
bool lSplitGEP(llvm::GetElementPtrInst *gep, const llvm::DataLayout &DL,
               llvm::SmallVectorImpl<llvm::WeakTrackingVH> &maybeDead) {
    llvm::FixedVectorType *ptrsType = llvm::dyn_cast<llvm::FixedVectorType>(gep->getType());
    if (ptrsType == nullptr || gep->getNumIndices() != 1 || gep->getPointerOperandType()->isVectorTy() ||
        DL.getTypeAllocSize(gep->getSourceElementType()).isScalable()) {
        return false;
    }
    llvm::Value *index = gep->getOperand(1);
    const unsigned bits = DL.getIndexSizeInBits(gep->getPointerAddressSpace());
    // Only an index that is extended: at the index width the address wraps
    // with its parts, and the decoder splits it without flags.
    if (!index->getType()->isVectorTy() || (index->getType()->getScalarSizeInBits() == bits &&
                                            !llvm::isa<llvm::SExtInst>(index) && !llvm::isa<llvm::ZExtInst>(index))) {
        return false;
    }
    LaneSplit split;
    split.lanes.assign(ptrsType->getNumElements(), llvm::APInt(bits, 0));
    // The GEP sign extends a narrower index.
    if (!lSplit(index, Extension::Sign, llvm::APInt(bits, 1), split) || split.uniforms.empty() ||
        llvm::all_equal(split.lanes)) {
        return false;
    }

    llvm::IRBuilder<> builder(gep);
    builder.SetCurrentDebugLocation(gep->getDebugLoc());
    llvm::IntegerType *indexType = builder.getIntNTy(bits);
    llvm::Value *uniform = nullptr;
    for (const LaneSplit::Uniform &part : split.uniforms) {
        llvm::Value *scalar = lScalar(part.value, &builder);
        scalar = part.extension == Extension::Sign ? builder.CreateSExt(scalar, indexType)
                                                   : builder.CreateZExt(scalar, indexType);
        if (!part.coefficient.isOne()) {
            scalar = builder.CreateMul(scalar, llvm::ConstantInt::get(indexType, part.coefficient));
        }
        uniform = uniform != nullptr ? builder.CreateAdd(uniform, scalar) : scalar;
    }
    llvm::SmallVector<llvm::Constant *, ISPC_MAX_NVEC> lanes;
    for (const llvm::APInt &lane : split.lanes) {
        lanes.push_back(llvm::ConstantInt::get(indexType, lane));
    }
    llvm::Type *elementType = gep->getSourceElementType();
    llvm::Value *base =
        builder.CreateGEP(elementType, gep->getPointerOperand(), uniform, llvm::Twine(gep->getName()) + "_uniform");
    llvm::Value *ptrs = builder.CreateGEP(elementType, base, llvm::ConstantVector::get(lanes));
    ptrs->takeName(gep);
    gep->replaceAllUsesWith(ptrs);
    gep->eraseFromParent();
    maybeDead.push_back(index);
    return true;
}

} // namespace

llvm::PreservedAnalyses SplitUniformLanesPass::run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM) {
    llvm::TimeTraceScope FuncScope("SplitUniformLanesPass::run", F.getName());
    const llvm::DataLayout &DL = F.getParent()->getDataLayout();
    llvm::SmallVector<llvm::GetElementPtrInst *, 32> geps;
    for (llvm::Instruction &inst : llvm::instructions(F)) {
        if (llvm::GetElementPtrInst *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
            geps.push_back(gep);
        }
    }
    bool changed = false;
    llvm::SmallVector<llvm::WeakTrackingVH, 32> maybeDead;
    for (llvm::GetElementPtrInst *gep : geps) {
        changed |= lSplitGEP(gep, DL, maybeDead);
    }
    llvm::RecursivelyDeleteTriviallyDeadInstructionsPermissive(maybeDead);
    if (!changed) {
        return llvm::PreservedAnalyses::all();
    }
    llvm::PreservedAnalyses PA;
    PA.preserveSet<llvm::CFGAnalyses>();
    return PA;
}

} // namespace ispc
