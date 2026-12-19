/*
  Copyright (c) 2022-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "ImproveMemoryOps.h"
#include "AddressDecoder.h"
#include "MemoryAccess.h"
#include "MemoryPlan.h"

#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Analysis/VectorUtils.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Operator.h>
#include <llvm/Transforms/Utils/Local.h>

namespace ispc {

/** Returns true if the parts that lExtractConstantOffset() splits the vector
    expression in vec into can't wrap as unsigned values, i.e. each part and
    each partial sum is at most vec. This holds if every add, shl and mul it
    looks through is nuw. Only then can a zext be applied to the parts instead
    of to their sum.
 */
static bool lSplitIsNUW(llvm::Value *vec, int depth = 0) {
    if (llvm::isa<llvm::Constant>(vec)) {
        return true;
    }
    // Deeper values aren't checked, like in lHasConstantAddend(): the
    // operands may share values, which would be visited once for each.
    if (depth > 8) {
        return false;
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(vec)) {
        return cast->getOpcode() == llvm::Instruction::ZExt && lSplitIsNUW(cast->getOperand(0), depth + 1);
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(vec);
    if (bop == nullptr) {
        return true;
    }
    switch (bop->getOpcode()) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Shl:
    case llvm::Instruction::Mul:
        return bop->hasNoUnsignedWrap() && lSplitIsNUW(bop->getOperand(0), depth + 1) &&
               lSplitIsNUW(bop->getOperand(1), depth + 1);
    default:
        // A disjoint or never wraps; anything else is not split.
        return !IsOrEquivalentToAdd(bop) ||
               (lSplitIsNUW(bop->getOperand(0), depth + 1) && lSplitIsNUW(bop->getOperand(1), depth + 1));
    }
}

/** Given a vector expression in vec, separate it into a compile-time
    constant component and a variable component, returning the two parts in
    *constOffset and *variableOffset.  (It should be the case that the sum
    of these two is exactly equal to the original vector.)

    This routine only handles some (important) patterns; in some cases it
    will fail and return components that are actually compile-time
    constants in *variableOffset.

    Finally, if there aren't any constant (or, respectivaly, variable)
    components, the corresponding return value may be set to nullptr.
 */
static bool lSplitIsNSW(llvm::Value *vec, int depth = 0);

/** Removes the parts that lExtractConstantOffset() built when the split
    isn't used. The parts that it took from the program have uses there and
    stay. */
static void lDeleteUnusedParts(llvm::Value *constOffset, llvm::Value *variableOffset) {
    if (constOffset != nullptr) {
        llvm::RecursivelyDeleteTriviallyDeadInstructions(constOffset);
    }
    if (variableOffset != nullptr) {
        llvm::RecursivelyDeleteTriviallyDeadInstructions(variableOffset);
    }
}
/** Returns true if the lanes of v, a constant offset that the split built,
    evaluate without signed overflow. */
static bool lEvaluatesExactly(llvm::Value *v);

/** The parts that lExtractConstantOffset() has split each value into, so
    that a value that several operands share is split once. */
using SplitParts = llvm::DenseMap<llvm::Value *, std::pair<llvm::Value *, llvm::Value *>>;

static void lExtractConstantOffset(llvm::Value *vec, llvm::Value **constOffset, llvm::Value **variableOffset,
                                   llvm::Instruction *insertBefore, SplitParts &split);

/** Splits vec for lExtractConstantOffset(), which has not split it yet.
    Where vec has no constant part, its variable part is vec itself, which
    keeps its flags: a later split under an extension needs its nsw or nuw. */
static void lSplitConstantOffset(llvm::Value *vec, llvm::Value **constOffset, llvm::Value **variableOffset,
                                 llvm::Instruction *insertBefore, SplitParts &split) {
    if (llvm::isa<llvm::ConstantVector>(vec) || llvm::isa<llvm::ConstantDataVector>(vec) ||
        llvm::isa<llvm::ConstantAggregateZero>(vec)) {
        *constOffset = vec;
        *variableOffset = nullptr;
        return;
    }

    llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(vec);
    if (cast != nullptr) {
        llvm::Instruction::CastOps opcode = cast->getOpcode();
        if (opcode == llvm::Instruction::ZExt) {
            if (cast->hasNonNeg() && !lSplitIsNUW(cast->getOperand(0))) {
                // InstCombine turns a sext of a value that is known to be
                // non-negative into a zext nneg. One of the parts may still be
                // negative, so the parts are sign extended, assuming like for
                // a sext that the add doesn't wrap as a signed value. With nuw
                // the parts are zero extended, as for an unsigned index
                // (applyVaryingGEP()), whose loop counter then widens.
                opcode = llvm::Instruction::SExt;
            } else if (!cast->hasNonNeg() && !lSplitIsNUW(cast->getOperand(0))) {
                // zext(c + v) is zext(c) + zext(v) only if c + v doesn't wrap.
                // For example, p[i - 1] with an unsigned i is zext(i + 0xFFFFFFFF).
                *constOffset = nullptr;
                *variableOffset = vec;
                return;
            }
        }
        // Likewise sext(c + v) is sext(c) + sext(v) only if c + v doesn't wrap
        // as a signed value: (int8)(x + 1) for x = 127 is -128, not 128. And
        // a cast other than an extension or a truncation doesn't keep a sum.
        if ((opcode == llvm::Instruction::SExt && !lSplitIsNSW(cast->getOperand(0))) ||
            (opcode != llvm::Instruction::SExt && opcode != llvm::Instruction::ZExt &&
             opcode != llvm::Instruction::Trunc)) {
            *constOffset = nullptr;
            *variableOffset = vec;
            return;
        }

        // Check the cast target.
        llvm::Value *co = nullptr, *vo = nullptr;
        lExtractConstantOffset(cast->getOperand(0), &co, &vo, insertBefore, split);
        // The constants are added in a new order, which may overflow where
        // the sums of the program don't: sext((x + INT32_MAX) + 1) isn't
        // sext(x) + sext(INT32_MAX + 1) (lEvaluateLanes()). Unsigned sums
        // with nuw don't: their constants are no greater than the sum.
        if (opcode == llvm::Instruction::SExt && co != nullptr && !lEvaluatesExactly(co)) {
            // The parts may be shared, so they are deleted at the end of the
            // split (lDeleteDeadParts()).
            *constOffset = nullptr;
            *variableOffset = vec;
            return;
        }

        if (co == nullptr) {
            *constOffset = nullptr;
            *variableOffset = vec;
            return;
        }
        // make new cast instructions for the two parts
        *constOffset = llvm::CastInst::Create(opcode, co, cast->getType(), llvm::Twine(co->getName()) + "_cast",
                                              ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
        if (vo == nullptr) {
            *variableOffset = nullptr;
        } else {
            *variableOffset = llvm::CastInst::Create(opcode, vo, cast->getType(), llvm::Twine(vo->getName()) + "_cast",
                                                     ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
        }
        return;
    }

    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(vec);
    if (bop != nullptr) {
        llvm::Value *op0 = bop->getOperand(0);
        llvm::Value *op1 = bop->getOperand(1);
        llvm::Value *c0 = nullptr, *v0 = nullptr, *c1 = nullptr, *v1 = nullptr;

        if ((bop->getOpcode() == llvm::Instruction::Add) || IsOrEquivalentToAdd(bop)) {
            lExtractConstantOffset(op0, &c0, &v0, insertBefore, split);
            lExtractConstantOffset(op1, &c1, &v1, insertBefore, split);

            if (c0 == nullptr || llvm::isa<llvm::ConstantAggregateZero>(c0)) {
                *constOffset = c1;
            } else if (c1 == nullptr || llvm::isa<llvm::ConstantAggregateZero>(c1)) {
                *constOffset = c0;
            } else {
                *constOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Add, c0, c1, ((llvm::Twine("add_") + c0->getName()) + "_") + c1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            }
            if (*constOffset == nullptr) {
                *variableOffset = vec;
                return;
            }

            if (v0 == nullptr || llvm::isa<llvm::ConstantAggregateZero>(v0)) {
                *variableOffset = v1;
            } else if (v1 == nullptr || llvm::isa<llvm::ConstantAggregateZero>(v1)) {
                *variableOffset = v0;
            } else {
                *variableOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Add, v0, v1, ((llvm::Twine("add_") + v0->getName()) + "_") + v1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            }
            return;
        } else if (bop->getOpcode() == llvm::Instruction::Shl) {
            lExtractConstantOffset(op0, &c0, &v0, insertBefore, split);
            lExtractConstantOffset(op1, &c1, &v1, insertBefore, split);

            // Given the product of constant and variable terms, we have:
            // (c0 + v0) * (2^(c1 + v1))  = c0 * 2^c1 * 2^v1 + v0 * 2^c1 * 2^v1
            // We can optimize only if v1 == nullptr.
            if ((v1 != nullptr) || (c0 == nullptr) || (c1 == nullptr)) {
                *constOffset = nullptr;
                *variableOffset = vec;
            } else if (v0 == nullptr) {
                *constOffset = vec;
                *variableOffset = nullptr;
            } else {
                *constOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Shl, c0, c1, ((llvm::Twine("shl_") + c0->getName()) + "_") + c1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
                // v0 << c1 has no nsw: v0 may be out of the range in which
                // the shift doesn't overflow while c0 + v0 is in it, like
                // x = -2^62 - 1 for (x + 1) << 1. It keeps nuw if c0 + v0
                // doesn't wrap, as then v0 is no greater than c0 + v0.
                llvm::BinaryOperator *shl = llvm::BinaryOperator::Create(
                    llvm::Instruction::Shl, v0, c1, ((llvm::Twine("shl_") + v0->getName()) + "_") + c1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
                if (!g->wrapSignedInt && bop->hasNoUnsignedWrap() && lSplitIsNUW(op0)) {
                    shl->setHasNoUnsignedWrap(true);
                }
                *variableOffset = shl;
            }
            return;
        } else if (bop->getOpcode() == llvm::Instruction::Mul) {
            lExtractConstantOffset(op0, &c0, &v0, insertBefore, split);
            lExtractConstantOffset(op1, &c1, &v1, insertBefore, split);

            // Given the product of constant and variable terms, we have:
            // (c0 + v0) * (c1 + v1) == (c0 c1) + (v0 c1 + c0 v1 + v0 v1)
            // Note that the first term is a constant and the last three are
            // variable. If both sides vary, the split takes three products
            // instead of one to move c0 c1 out of the offsets, so the
            // product stays whole.
            if (c0 == nullptr || c1 == nullptr || (v0 != nullptr && v1 != nullptr)) {
                *constOffset = nullptr;
                *variableOffset = vec;
                return;
            }
            *constOffset = llvm::BinaryOperator::Create(llvm::Instruction::Mul, c0, c1,
                                                        ((llvm::Twine("mul_") + c0->getName()) + "_") + c1->getName(),
                                                        ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));

            // At most one side varies: (c0 + v0) * c1 or c0 * (c1 + v1).
            if (v0 != nullptr) {
                *variableOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Mul, v0, c1, ((llvm::Twine("mul_") + v0->getName()) + "_") + c1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            } else if (v1 != nullptr) {
                *variableOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Mul, c0, v1, ((llvm::Twine("mul_") + c0->getName()) + "_") + v1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            } else {
                *variableOffset = nullptr;
            }
            return;
        }
    }

    // Nothing matched, just return what we have as a variable component
    *constOffset = nullptr;
    *variableOffset = vec;
}

static void lExtractConstantOffset(llvm::Value *vec, llvm::Value **constOffset, llvm::Value **variableOffset,
                                   llvm::Instruction *insertBefore, SplitParts &split) {
    auto found = split.find(vec);
    if (found != split.end()) {
        *constOffset = found->second.first;
        *variableOffset = found->second.second;
        return;
    }
    lSplitConstantOffset(vec, constOffset, variableOffset, insertBefore, split);
    split[vec] = {*constOffset, *variableOffset};
}

/** Deletes the parts in split that the split built and that nothing uses,
    and then the parts that only they used, but not constOffset and
    variableOffset, the result, which has no uses yet. The values that the
    split took from the program are the keys of split. */
static void lDeleteDeadParts(const SplitParts &split, llvm::Value *constOffset, llvm::Value *variableOffset) {
    llvm::SmallSetVector<llvm::Instruction *, 16> dead;
    for (const auto &entry : split) {
        for (llvm::Value *part : {entry.second.first, entry.second.second}) {
            llvm::Instruction *inst = llvm::dyn_cast_or_null<llvm::Instruction>(part);
            if (inst != nullptr && inst != constOffset && inst != variableOffset && split.count(inst) == 0 &&
                inst->use_empty()) {
                dead.insert(inst);
            }
        }
    }
    while (!dead.empty()) {
        llvm::Instruction *inst = dead.pop_back_val();
        for (llvm::Use &op : inst->operands()) {
            llvm::Instruction *opInst = llvm::dyn_cast<llvm::Instruction>(op.get());
            op.set(nullptr);
            if (opInst != nullptr && opInst != constOffset && opInst != variableOffset && split.count(opInst) == 0 &&
                opInst->use_empty()) {
                dead.insert(opInst);
            }
        }
        inst->eraseFromParent();
    }
}

static void lExtractConstantOffset(llvm::Value *vec, llvm::Value **constOffset, llvm::Value **variableOffset,
                                   llvm::Instruction *insertBefore) {
    SplitParts split;
    lExtractConstantOffset(vec, constOffset, variableOffset, insertBefore, split);
    lDeleteDeadParts(split, *constOffset, *variableOffset);
}

/* Returns true if the given value is a constant vector of integers with
   the same value in all of the elements.  (Returns the splatted value in
   *splat, if so). */
static bool lIsIntegerSplat(llvm::Value *v, int *splat) {
    llvm::ConstantDataVector *cvec = llvm::dyn_cast<llvm::ConstantDataVector>(v);
    if (cvec == nullptr) {
        return false;
    }

    llvm::Constant *splatConst = cvec->getSplatValue();
    if (splatConst == nullptr) {
        return false;
    }

    llvm::ConstantInt *ci = llvm::dyn_cast<llvm::ConstantInt>(splatConst);
    if (ci == nullptr) {
        return false;
    }

    // A multiplier that doesn't fit an int isn't one of the small scales;
    // truncating it would drop its high bits.
    if (ci->getBitWidth() > 64 || ci->getSExtValue() != (int)ci->getSExtValue()) {
        return false;
    }
    *splat = (int)ci->getSExtValue();
    return true;
}

static llvm::Value *lExtract248Scale(llvm::Value *splatOperand, int splatValue, llvm::Value *otherOperand,
                                     llvm::Value **result) {
    if (splatValue == 2 || splatValue == 4 || splatValue == 8) {
        *result = otherOperand;
        return LLVMInt32(splatValue);
    }
    // Even if we don't have a common scale by exactly 2, 4, or 8, we'll
    // see if we can pull out that much of the scale anyway; this may in
    // turn allow other optimizations later.
    for (int scale = 8; scale >= 2; scale /= 2) {
        llvm::Instruction *insertBefore = llvm::dyn_cast<llvm::Instruction>(*result);
        Assert(insertBefore != nullptr);

        if ((splatValue % scale) == 0) {
            // *result = otherOperand * splatOperand / scale;
            llvm::Value *splatScaleVec = llvm::ConstantInt::get(splatOperand->getType(), scale);
            llvm::Value *splatDiv = llvm::BinaryOperator::Create(llvm::Instruction::SDiv, splatOperand, splatScaleVec,
                                                                 "div", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            *result = llvm::BinaryOperator::Create(llvm::Instruction::Mul, splatDiv, otherOperand, "mul",
                                                   ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            return LLVMInt32(scale);
        }
    }
    return LLVMInt32(1);
}

/** The scale extraction of lExtractOffsetVector248Scale() for the operand of
    a zext: zext(x * s) is zext(x) * s only if x * s doesn't wrap, so only a
    nuw shl by 1, 2 or 3 or a nuw multiply by 2, 4 or 8 is looked through,
    without recursion or a partial scale. InstCombine turns the multiply of an
    unsigned index by the element size into a shl.
 */
static llvm::Value *lExtractNUWScale(llvm::Value **vec) {
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(*vec);
    if (bop == nullptr) {
        return LLVMInt32(1);
    }
    int splat = 0;
    if (bop->getOpcode() == llvm::Instruction::Shl) {
        if (bop->hasNoUnsignedWrap() && lIsIntegerSplat(bop->getOperand(1), &splat) && splat >= 1 && splat <= 3) {
            *vec = bop->getOperand(0);
            return LLVMInt32(1 << splat);
        }
    } else if (bop->getOpcode() == llvm::Instruction::Mul && bop->hasNoUnsignedWrap()) {
        for (int i = 0; i < 2; ++i) {
            if (lIsIntegerSplat(bop->getOperand(i), &splat) && (splat == 2 || splat == 4 || splat == 8)) {
                *vec = bop->getOperand(1 - i);
                return LLVMInt32(splat);
            }
        }
    }
    return LLVMInt32(1);
}

/** Given a vector of integer offsets to a base pointer being used for a
    gather or a scatter, see if its root operation is a multiply by a
    vector of some value by all 2s/4s/8s.  If not, return nullptr.

    If it is return an i32 value of 2, 4, 8 from the function and modify
    *vec so that it points to the operand that is being multiplied by
    2/4/8.

    We go through all this trouble so that we can pass the i32 scale factor
    to the {gather,scatter}_base_offsets function as a separate scale
    factor for the offsets.  This in turn is used in a way so that the LLVM
    x86 code generator matches it to apply x86's free scale by 2x, 4x, or
    8x to one of two registers being added together for an addressing
    calculation.
 */
static llvm::Value *lExtractOffsetVector248Scale(llvm::Value **vec, bool noWrap) {
    llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(*vec);
    if (cast != nullptr) {
        llvm::Value *castOp = cast->getOperand(0);
        llvm::Value *scale = nullptr;
        if (cast->getOpcode() == llvm::Instruction::ZExt && !cast->hasNonNeg()) {
            // zext(x * s) is zext(x) * s only if x * s doesn't wrap.
            scale = lExtractNUWScale(&castOp);
        } else if (cast->getOpcode() == llvm::Instruction::SExt || cast->getOpcode() == llvm::Instruction::ZExt) {
            // sext(x * s) is sext(x) * s only if x * s doesn't wrap as a
            // signed value, and the same for the sums below: only operators
            // with nsw are looked through. A zext nneg is handled like a sext.
            scale = lExtractOffsetVector248Scale(&castOp, true);
        } else {
            // Another cast, like a truncation or a bitcast of a float, doesn't
            // keep a factor of its operand.
            return LLVMInt32(1);
        }
        if (scale == nullptr) {
            return nullptr;
        }

        // make a new cast instruction so that we end up with the right
        // type
        llvm::CastInst *newCast = llvm::CastInst::Create(cast->getOpcode(), castOp, cast->getType(), "offset_cast",
                                                         ISPC_INSERTION_POINT_INSTRUCTION(cast));
        if (cast->getOpcode() == llvm::Instruction::ZExt) {
            // Like for a sext, x * s is assumed not to overflow as a signed
            // value, so x is non-negative, too.
            newCast->setNonNeg(cast->hasNonNeg());
        }
        *vec = newCast;
        return scale;
    }

    // If we don't have a binary operator, then just give up
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(*vec);
    if (bop == nullptr) {
        return LLVMInt32(1);
    }

    // Below a sign extension, an operator that may wrap isn't looked through.
    if (noWrap) {
        llvm::OverflowingBinaryOperator *ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(bop);
        llvm::PossiblyDisjointInst *pd = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bop);
        if (ob != nullptr ? !ob->hasNoSignedWrap() : !(pd != nullptr && pd->isDisjoint())) {
            return LLVMInt32(1);
        }
    }
    llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
    if ((bop->getOpcode() == llvm::Instruction::Add) || IsOrEquivalentToAdd(bop)) {
        if (llvm::isa<llvm::ConstantAggregateZero>(op0)) {
            *vec = op1;
            return lExtractOffsetVector248Scale(vec, noWrap);
        } else if (llvm::isa<llvm::ConstantAggregateZero>(op1)) {
            *vec = op0;
            return lExtractOffsetVector248Scale(vec, noWrap);
        } else {
            llvm::Value *s0 = lExtractOffsetVector248Scale(&op0, noWrap);
            llvm::Value *s1 = lExtractOffsetVector248Scale(&op1, noWrap);
            if (s0 == s1) {
                *vec = llvm::BinaryOperator::Create(llvm::Instruction::Add, op0, op1, "new_add",
                                                    ISPC_INSERTION_POINT_INSTRUCTION(bop));
                return s0;
            } else {
                return LLVMInt32(1);
            }
        }
    } else if (bop->getOpcode() == llvm::Instruction::Mul) {
        // Check each operand for being one of the scale factors we care about.
        int splat = 0;
        if (lIsIntegerSplat(op0, &splat)) {
            return lExtract248Scale(op0, splat, op1, vec);
        } else if (lIsIntegerSplat(op1, &splat)) {
            return lExtract248Scale(op1, splat, op0, vec);
        } else {
            return LLVMInt32(1);
        }
    } else {
        return LLVMInt32(1);
    }
}

static bool lVectorIs32BitInts(llvm::Value *v) {
    int nElts = 0;
    int64_t elts[ISPC_MAX_NVEC];
    if (!LLVMExtractVectorInts(v, elts, &nElts)) {
        return false;
    }

    for (int i = 0; i < nElts; ++i) {
        if ((int32_t)elts[i] != elts[i]) {
            return false;
        }
    }

    return true;
}

/** Check to see if the two offset vectors can safely be represented with
    32-bit values.  If so, return true and update the pointed-to
    llvm::Value *s to be the 32-bit equivalents. */
static bool lOffsets32BitSafe(llvm::Value **variableOffsetPtr, llvm::Value **constOffsetPtr,
                              llvm::Instruction *insertBefore) {
    llvm::Value *variableOffset = *variableOffsetPtr;
    llvm::Value *constOffset = *constOffsetPtr;

    if (variableOffset->getType() != LLVMTypes::Int32VectorType) {
        if (auto *castInst = llvm::dyn_cast<llvm::CastInst>(variableOffset)) {
            auto opcode = castInst->getOpcode();
            // The 32-bit variants sign extend the offsets, so a zext is only
            // good if the sign bit is known to be clear.
            if ((opcode == llvm::Instruction::SExt || (opcode == llvm::Instruction::ZExt && castInst->hasNonNeg())) &&
                castInst->getOperand(0)->getType() == LLVMTypes::Int32VectorType) {

                // sext or zext nneg of a 32-bit vector -> the 32-bit vector is good
                variableOffset = castInst->getOperand(0);
            } else {
                return false;
            }
        } else if (lVectorIs32BitInts(variableOffset)) {
            // The only constant vector we should have here is a vector of
            // all zeros (i.e. a ConstantAggregateZero, but just in case,
            // do the more general check with lVectorIs32BitInts().
            variableOffset = new llvm::TruncInst(variableOffset, LLVMTypes::Int32VectorType,
                                                 llvm::Twine(variableOffset->getName()) + "_trunc",
                                                 ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
        } else {
            return false;
        }
    }

    if (constOffset->getType() != LLVMTypes::Int32VectorType) {
        if (lVectorIs32BitInts(constOffset)) {
            // Truncate them so we have a 32-bit vector type for them.
            constOffset = new llvm::TruncInst(constOffset, LLVMTypes::Int32VectorType,
                                              llvm::Twine(constOffset->getName()) + "_trunc",
                                              ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
        } else {
            // A zext of a 32-bit constant with the sign bit set, as split off
            // from an unsigned offset, doesn't fit.
            llvm::ZExtInst *zext = llvm::dyn_cast<llvm::ZExtInst>(constOffset);
            if (zext != nullptr && !zext->hasNonNeg() && !lVectorIs32BitInts(zext->getOperand(0))) {
                return false;
            }
            // Neither does a folded constant that lVectorIs32BitInts() rejected,
            // like the 2^31 of p[0x20000000 + programIndex] for a float p.
            int nElts = 0;
            int64_t elts[ISPC_MAX_NVEC];
            if (LLVMExtractVectorInts(constOffset, elts, &nElts)) {
                return false;
            }
            // A constant part that isn't folded yet fits if its sign bits
            // show that it is the sign extension of its low 32 bits; a lane
            // of (programIndex & 1) << 32 doesn't.
            if (llvm::ComputeNumSignBits(constOffset, insertBefore->getModule()->getDataLayout()) <= 32) {
                return false;
            }
            constOffset = new llvm::TruncInst(constOffset, LLVMTypes::Int32VectorType,
                                              llvm::Twine(constOffset->getName()) + "_trunc",
                                              ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
        }
    }

    *variableOffsetPtr = variableOffset;
    *constOffsetPtr = constOffset;
    return true;
}

/** Check to see if the single offset vector can safely be represented with
    32-bit values.  If so, return true and update the pointed-to
    llvm::Value * to be the 32-bit equivalent. */
static bool lOffsets32BitSafe(llvm::Value **offsetPtr, llvm::Instruction *insertBefore) {
    llvm::Value *offset = *offsetPtr;

    if (offset->getType() == LLVMTypes::Int32VectorType) {
        return true;
    }

    llvm::SExtInst *sext = llvm::dyn_cast<llvm::SExtInst>(offset);
    if (sext != nullptr && sext->getOperand(0)->getType() == LLVMTypes::Int32VectorType) {
        // sext of a 32-bit vector -> the 32-bit vector is good
        *offsetPtr = sext->getOperand(0);
        return true;
    } else if (lVectorIs32BitInts(offset) ||
               llvm::ComputeNumSignBits(offset, insertBefore->getModule()->getDataLayout()) > 32) {
        // A constant vector that fits, or a value whose sign bits show that
        // it is the sign extension of its low 32 bits. A sum of two sign
        // extended 32-bit values, for one, may not be.
        *offsetPtr = new llvm::TruncInst(offset, LLVMTypes::Int32VectorType, llvm::Twine(offset->getName()) + "_trunc",
                                         ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
        return true;
    } else {
        return false;
    }
}

/** True when a term of the recovered offsets may hold a pointer: a ptrtoint,
    a loaded value or the result of a call, looked for through the
    arithmetic. A base recovered from integers then only coincides with the
    pointer that the lanes are derived from: lanes built as ptrtoint(a) plus
    the difference of ptrtoint(b) and ptrtoint(a) point into b, and a base
    of a would give them a's provenance. Past a budget of visited values, the
    offsets are assumed to hold one. */
static bool lOffsetsMayCarryPointers(const BaseOffsetsRecipe &recipe) {
    llvm::SmallVector<llvm::Value *, 16> work;
    llvm::SmallPtrSet<llvm::Value *, 16> seen;
    for (const BaseOffsetsRecipe::Term &term : recipe.terms) {
        work.push_back(term.value);
    }
    int budget = 128;
    while (!work.empty()) {
        llvm::Value *v = work.pop_back_val();
        if (!seen.insert(v).second) {
            continue;
        }
        if (--budget < 0) {
            return true;
        }
        if (llvm::Operator::getOpcode(v) == llvm::Instruction::PtrToInt || llvm::isa<llvm::LoadInst>(v) ||
            llvm::isa<llvm::CallBase>(v)) {
            return true;
        }
        // Also into the lanes of a constant vector, which may hold the
        // ptrtoint of a global.
        if (llvm::isa<llvm::Instruction>(v) || (llvm::isa<llvm::Constant>(v) && !llvm::isa<llvm::GlobalValue>(v))) {
            for (llvm::Value *op : llvm::cast<llvm::User>(v)->operands()) {
                work.push_back(op);
            }
        }
    }
    return false;
}

/** True when the recovered offsets are computed from constants only, like
    4 * programIndex: no argument, load, call, phi or other value that could
    hold the distance to another object. */
static bool lOffsetsAreConstant(const BaseOffsetsRecipe &recipe) {
    llvm::SmallVector<llvm::Value *, 16> work;
    llvm::SmallPtrSet<llvm::Value *, 16> seen;
    for (const BaseOffsetsRecipe::Term &term : recipe.terms) {
        work.push_back(term.value);
    }
    int budget = 128;
    while (!work.empty()) {
        llvm::Value *v = work.pop_back_val();
        if (!seen.insert(v).second || llvm::isa<llvm::ConstantInt>(v) || llvm::isa<llvm::ConstantDataVector>(v) ||
            llvm::isa<llvm::ConstantAggregateZero>(v)) {
            continue;
        }
        if (--budget < 0) {
            return false;
        }
        llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(v);
        if (inst == nullptr ||
            !(llvm::isa<llvm::BinaryOperator>(inst) || llvm::isa<llvm::CastInst>(inst) ||
              llvm::isa<llvm::ShuffleVectorInst>(inst) || llvm::isa<llvm::InsertElementInst>(inst)) ||
            llvm::isa<llvm::PtrToIntInst>(inst)) {
            return false;
        }
        for (llvm::Value *op : inst->operands()) {
            work.push_back(op);
        }
    }
    return true;
}

/** Bytes as a constant vector of the given element type, or nullptr if a lane
    doesn't fit it as a signed value. */
static llvm::Constant *lLaneConstants(llvm::ArrayRef<llvm::APInt> lanes, llvm::IntegerType *type) {
    llvm::SmallVector<llvm::Constant *, ISPC_MAX_NVEC> elts;
    for (const llvm::APInt &lane : lanes) {
        if (!lane.isSignedIntN(type->getBitWidth())) {
            return nullptr;
        }
        elts.push_back(llvm::ConstantInt::get(type, lane.sextOrTrunc(type->getBitWidth())));
    }
    return llvm::ConstantVector::get(elts);
}

using PlanBuilder = llvm::IRBuilder<llvm::ConstantFolder, llvm::IRBuilderCallbackInserter>;

/** v as a vector of lanes: a splat of v if it is a scalar. */
static llvm::Value *lSplatToLanes(PlanBuilder &builder, llvm::Value *v, unsigned lanes) {
    return v->getType()->isVectorTy() ? v : builder.CreateVectorSplat(lanes, v);
}

/** The index of term at the index width, sign extended as the GEP extends
    it. */
static llvm::Value *lIndexAtWidth(PlanBuilder &builder, const AddressTerm &term, llvm::IntegerType *wideType,
                                  unsigned lanes) {
    llvm::Value *index = term.index;
    if (index->getType()->getScalarSizeInBits() < wideType->getBitWidth()) {
        index = builder.CreateSExt(index,
                                   term.uniform ? (llvm::Type *)wideType : llvm::FixedVectorType::get(wideType, lanes));
    }
    return index;
}

/** The constant c of type, an integer or a vector of integers. */
static llvm::Constant *lConstantOfType(const llvm::APInt &c, llvm::Type *type) {
    return llvm::ConstantInt::get(type, c.sextOrTrunc(type->getScalarSizeInBits()));
}

/** Whether every use of v is an index of a GEP that steps by c bytes for
    it, as the two GEPs of p[i] + q[i]: the plan of each of them then takes c
    into the same uniform factor, and v is no longer needed once all of them
    are planned. */
static bool lUsedAsIndexOfStride(llvm::Value *v, const llvm::APInt &c, const llvm::DataLayout &DL) {
    for (llvm::User *user : v->users()) {
        llvm::GEPOperator *gep = llvm::dyn_cast<llvm::GEPOperator>(user);
        if (gep == nullptr || gep->getPointerOperand() == v) {
            return false;
        }
        for (llvm::gep_type_iterator it = llvm::gep_type_begin(gep), end = llvm::gep_type_end(gep); it != end; ++it) {
            if (it.getOperand() != v) {
                continue;
            }
            if (it.getStructTypeOrNull() != nullptr) {
                return false;
            }
            llvm::TypeSize stride = it.getSequentialElementStride(DL);
            if (stride.isScalable() || c != stride.getFixedValue()) {
                return false;
            }
        }
    }
    return true;
}

/** offsets * c with c multiplied into the uniform factor, if offsets is the
    product of a varying value and a splat: p[src[k] * b] multiplies b by 4
    once, out of the loop, instead of each lane by 4 after Reassociate. The
    product wraps at the width of offsets in either order. nullptr if offsets
    has no uniform factor, or if the product is used other than as indices
    that step by c, which would keep it. */
static llvm::Value *lMultiplyUniformFactor(PlanBuilder &builder, llvm::Value *offsets, const llvm::APInt &c) {
    llvm::BinaryOperator *mul = llvm::dyn_cast<llvm::BinaryOperator>(offsets);
    if (c.isOne() || mul == nullptr || mul->getOpcode() != llvm::Instruction::Mul ||
        (!mul->hasOneUse() && !lUsedAsIndexOfStride(mul, c, mul->getModule()->getDataLayout()))) {
        return nullptr;
    }
    for (unsigned i = 0; i < 2; ++i) {
        if (llvm::getSplatValue(mul->getOperand(i)) != nullptr) {
            llvm::Value *factor =
                builder.CreateMul(mul->getOperand(i), lConstantOfType(c, offsets->getType()), "factor");
            return builder.CreateMul(mul->getOperand(1 - i), factor, "offsets");
        }
    }
    return nullptr;
}

/** Whether every lane offset is zero. */
static bool lAllLanesZero(llvm::ArrayRef<llvm::APInt> laneOffsets) {
    return llvm::all_of(laneOffsets, [](const llvm::APInt &l) { return l.isZero(); });
}

/** Whether value * c fits in 32 signed bits for every value that the known
    bits of the 32-bit value allow, so that the product computed at 32 bits
    doesn't wrap. (The lowering adds the delta at the width of the pointer.) */
static bool lProductFits32(llvm::Value *value, const llvm::APInt &c, const llvm::DataLayout &DL) {
    llvm::KnownBits known = llvm::computeKnownBits(value, DL);
    if (known.getBitWidth() != 32 || !c.isSignedIntN(32)) {
        return false;
    }
    // At 64 bits, the products of 32-bit values are exact.
    const llvm::APInt factor = c.sext(64);
    llvm::APInt low = known.getSignedMinValue().sext(64) * factor;
    llvm::APInt high = known.getSignedMaxValue().sext(64) * factor;
    return low.isSignedIntN(32) && high.isSignedIntN(32);
}

/** Completes plan with the based form function, its offsets, scale and,
    for a factored form, delta (zero if null); nullopt if function isn't
    declared. */
static std::optional<MemoryPlan> lFinishBasedForm(MemoryPlan &plan, llvm::Function *function, bool native,
                                                  llvm::Value *offsets, uint64_t scale, llvm::Value *delta) {
    if (function == nullptr) {
        return std::nullopt;
    }
    plan.function = function;
    plan.op = LookupMemoryOp(function->getName());
    plan.offsets = offsets;
    plan.scale = LLVMInt32((int32_t)scale);
    if (!native) {
        plan.delta = delta != nullptr ? delta : llvm::Constant::getNullValue(offsets->getType());
    }
    return plan;
}

/** The based form of a general pseudo gather or scatter whose addresses the
    decoder read with a uniform base (AddressDecoder.h). Every based form
    addresses base + sext(offsets) * scale + sext(delta) at the pointer width,
    as its lowering computes them, so the plan is exact:
    - the uniform terms go into the base with a scalar GEP;
    - one varying term whose index is a 32-bit value under a sign extension
      (or a zero extension of a value known to be non-negative) gives 32-bit
      offsets with its coefficient as the scale: a hardware scale of 1, 2, 4
      or 8 for the base-offset forms, any 32-bit one for the factored forms;
    - otherwise the offsets are 64-bit, with as much of the coefficient as
      is a hardware scale; several varying terms are summed at 64 bits;
    - the constant byte offsets of the lanes go to the delta of a factored
      form, or into the base of a base-offset form if they are the same in
      every lane, or into its offsets otherwise.
    No 32-bit product or sum is formed where it could wrap and the address
    doesn't: a scale goes into 32-bit offsets only where their known bits
    show that the product doesn't wrap.
    The plan's values are emitted before the call with builder. */
static std::optional<MemoryPlan> lBuildDecodedBasedForm(const MemoryAccess &access, const AddressDecode &decode,
                                                        MemoryOpKey replacement, PlanBuilder &builder) {
    llvm::CallInst *callInst = access.call;
    llvm::Module *M = callInst->getModule();
    const bool native = replacement.form == MemoryOpForm::BaseOffsets;
    const unsigned bits = decode.indexBits;
    if (bits != replacement.offsetBits) {
        return std::nullopt;
    }
    MemoryOpKey narrowed = replacement;
    narrowed.offsetBits = 32;
    // The function of the width the plan takes must be declared; a late run
    // may find only one of the two, after GlobalDCE.
    llvm::Function *wideFunc = GetMemoryOpFunction(M, replacement);
    llvm::Function *narrowFunc = GetMemoryOpFunction(M, narrowed);
    // The Xe gathers and scatters take 64-bit addresses, and their 32-bit
    // offset forms extend the offsets to 64 bits: with 64-bit pointers the
    // 64-bit forms are taken directly.
    if (g->target->isXeTarget() && bits == 64) {
        narrowFunc = nullptr;
    }
    if (wideFunc == nullptr && narrowFunc == nullptr) {
        return std::nullopt;
    }

    llvm::IntegerType *wideType = builder.getIntNTy(bits);
    llvm::IntegerType *i32 = builder.getInt32Ty();
    const unsigned lanes = decode.laneCount();

    // The base and the uniform terms.
    llvm::Value *base = decode.root;
    llvm::SmallVector<const AddressTerm *, 4> varying;
    for (const AddressTerm &term : decode.terms) {
        if (!term.uniform) {
            varying.push_back(&term);
            continue;
        }
        llvm::Value *bytes = lIndexAtWidth(builder, term, wideType, lanes);
        if (!term.coefficient.isOne()) {
            bytes = builder.CreateMul(bytes, lConstantOfType(term.coefficient, wideType), "uniform_offset");
        }
        base = builder.CreateGEP(builder.getInt8Ty(), base, bytes, "uniform_base");
    }
    llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> laneOffsets(decode.laneOffsets.begin(), decode.laneOffsets.end());
    // A base-offset form takes the constant of lane 0 into the base, so that
    // the accesses to the members of a struct have the same offsets: their
    // lowering then extracts them once. The new base may be outside the
    // object: the lanes that are off read no memory through it, as an
    // emulated gather loads the base for them only where it is known to be
    // readable (lLowerGeneralGather() in ReplacePseudoMemoryOps).
    if (native && !laneOffsets[0].isZero()) {
        const llvm::APInt first = laneOffsets[0];
        base = builder.CreateGEP(builder.getInt8Ty(), base, llvm::ConstantInt::get(wideType, first), "lane_base");
        for (llvm::APInt &lane : laneOffsets) {
            lane -= first;
        }
    }
    // The based forms take an i8 pointer of the default address space. On Xe
    // the base keeps its integer, as the pointers of a gather or scatter do
    // (FunctionEmitContext::CastToPseudoAddresses()): SPIR-V can't cast a
    // global or local pointer to the private space, and a cast of a generic
    // one would say that it points to private memory.
    if (const unsigned space = base->getType()->getPointerAddressSpace(); space != 0) {
        if (!g->target->isXeTarget()) {
            base = builder.CreateAddrSpaceCast(base, LLVMTypes::VoidPointerType);
        } else {
            base = builder.CreateIntToPtr(
                builder.CreatePtrToInt(base, M->getDataLayout().getIntPtrType(base->getType()), "base_ptr2int"),
                LLVMTypes::VoidPointerType, "base_cast");
        }
    }

    MemoryPlan plan(PlanShape::BasedForm, "gs-to-based");
    plan.base = base;
    llvm::FixedVectorType *wideVector = llvm::FixedVectorType::get(wideType, lanes);
    llvm::Constant *wideLanes = lLaneConstants(laneOffsets, wideType);
    llvm::Constant *narrowLanes = lLaneConstants(laneOffsets, i32);

    if (varying.size() == 1) {
        const AddressTerm &term = *varying[0];
        const llvm::APInt &c = term.coefficient;
        // The coefficient of the 32-bit value.
        llvm::APInt narrowC = c;
        // A 32-bit value whose sign extension, times narrowScale, is the
        // index: the operand of a sign extension, or of a zero extension of a
        // value known to be non-negative, extended to 32 bits if it is
        // narrower or truncated to its low bits if the extension was spelled
        // with shifts.
        llvm::Value *narrow = nullptr;
        if (bits == 32) {
            // A narrower GEP index is sign extended by the GEP.
            narrow = lSplatToLanes(builder, lIndexAtWidth(builder, term, wideType, lanes), lanes);
        } else if (term.narrow != nullptr && term.narrowBits <= 32) {
            const unsigned narrowBits = term.narrowBits;
            llvm::Value *value = term.narrow;
            const bool sign = term.extension == AddressTerm::Extension::Sign;
            // A zero extension from fewer than 32 bits is non-negative at 32.
            // A zext nneg of a 32-bit value, which the front end makes of an
            // unsigned index (applyVaryingGEP()), stays zero extended unless
            // the value is known to be non-negative: the sign extension of a
            // loop counter incremented with nuw alone would stay in the loop.
            const bool zero =
                (term.extension == AddressTerm::Extension::ZeroNonNeg && narrowBits < 32) ||
                ((term.extension == AddressTerm::Extension::Zero ||
                  term.extension == AddressTerm::Extension::ZeroNonNeg) &&
                 (narrowBits < 32 || (value->getType()->getScalarSizeInBits() == 32 &&
                                      llvm::computeKnownBits(value, M->getDataLayout()).isNonNegative())));
            if (sign || zero) {
                llvm::Type *narrowType = llvm::FixedVectorType::get(builder.getIntNTy(narrowBits), lanes);
                if (value->getType() != narrowType && value->getType()->getScalarSizeInBits() > narrowBits) {
                    value = builder.CreateTrunc(value, narrowType, "index_low");
                }
                narrow = narrowBits == 32
                             ? value
                             : builder.CreateCast(sign ? llvm::Instruction::SExt : llvm::Instruction::ZExt, value,
                                                  llvm::FixedVectorType::get(i32, lanes), "index32");
                narrowC = c * term.narrowScale;
            }
        }
        const bool narrowOK = narrow != nullptr && (bits == 32 || narrowFunc != nullptr);
        if (native) {
            if (narrowOK && narrowC.getSExtValue() == (int64_t)LLVMLargestHardwareScale(narrowC.getZExtValue()) &&
                lAllLanesZero(laneOffsets)) {
                return lFinishBasedForm(plan, bits != 32 ? narrowFunc : wideFunc, native, narrow,
                                        narrowC.getZExtValue(), nullptr);
            }
            const uint64_t h = LLVMLargestHardwareScale(c.getZExtValue());
            // 64-bit offsets: index * (c / h) + lanes / h, with the scale h.
            uint64_t scale = h;
            for (const llvm::APInt &lane : laneOffsets) {
                if (lane.srem((int64_t)scale) != 0) {
                    scale = 1;
                    break;
                }
            }
            llvm::Value *offsets = lSplatToLanes(builder, lIndexAtWidth(builder, term, wideType, lanes), lanes);
            llvm::APInt rest = c.sdiv(scale);
            if (!rest.isOne()) {
                offsets = builder.CreateMul(offsets, lConstantOfType(rest, wideVector), "offsets");
            }
            if (!lAllLanesZero(laneOffsets)) {
                llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> scaled;
                for (const llvm::APInt &lane : laneOffsets) {
                    scaled.push_back(lane.sdiv(scale));
                }
                offsets = builder.CreateAdd(offsets, lLaneConstants(scaled, wideType), "offsets");
            }
            return lFinishBasedForm(plan, wideFunc, native, offsets, scale, nullptr);
        }
        if (narrowOK && narrowC.isSignedIntN(32) && narrowLanes != nullptr) {
            // With a delta that differs between the lanes, the scale isn't
            // free in the address of each lane: the lowering adds the scaled
            // offsets and the delta first. (The same delta in every lane is a
            // displacement of the base, as for a struct member.) The offsets
            // take the scale where the known bits of the 32-bit value show
            // that the product doesn't wrap.
            uint64_t scale = narrowC.getSExtValue();
            if (scale != 1 && !llvm::all_equal(laneOffsets) && lProductFits32(narrow, narrowC, M->getDataLayout())) {
                narrow = builder.CreateNSWMul(narrow, lConstantOfType(narrowC, narrow->getType()), "scaled_offsets");
                scale = 1;
            }
            return lFinishBasedForm(plan, bits != 32 ? narrowFunc : wideFunc, native, narrow, scale, narrowLanes);
        }
        llvm::Value *offsets = lSplatToLanes(builder, lIndexAtWidth(builder, term, wideType, lanes), lanes);
        // A scale of its own is free in the address of each lane (x86 and
        // NEON scale an index register), unless the coefficient can go into
        // a uniform factor of the index.
        if (llvm::Value *folded = lMultiplyUniformFactor(builder, offsets, c)) {
            return lFinishBasedForm(plan, wideFunc, native, folded, 1, wideLanes);
        }
        uint64_t scale = 1;
        if (c.isSignedIntN(32)) {
            scale = c.getSExtValue();
        } else {
            offsets = builder.CreateMul(offsets, lConstantOfType(c, wideVector), "offsets");
        }
        return lFinishBasedForm(plan, wideFunc, native, offsets, scale, wideLanes);
    }

    // No varying term, or several: the sum of the varying terms at the index
    // width.
    llvm::Value *sum = nullptr;
    for (const AddressTerm *term : varying) {
        llvm::Value *bytes = lSplatToLanes(builder, lIndexAtWidth(builder, *term, wideType, lanes), lanes);
        if (!term->coefficient.isOne()) {
            bytes = builder.CreateMul(bytes, lConstantOfType(term->coefficient, wideVector), "term");
        }
        sum = sum == nullptr ? bytes : builder.CreateAdd(sum, bytes, "terms");
    }
    if (sum == nullptr) {
        // Only constant lanes: 32-bit offsets if they fit.
        bool narrow = bits == 32 || (narrowFunc != nullptr && narrowLanes != nullptr);
        llvm::Constant *lanesConst = narrow ? narrowLanes : wideLanes;
        if (native) {
            return lFinishBasedForm(plan, narrow && bits != 32 ? narrowFunc : wideFunc, native, lanesConst, 1, nullptr);
        }
        return lFinishBasedForm(plan, narrow && bits != 32 ? narrowFunc : wideFunc, native,
                                llvm::Constant::getNullValue(lanesConst->getType()), 1, lanesConst);
    }
    if (native) {
        if (!lAllLanesZero(laneOffsets)) {
            sum = builder.CreateAdd(sum, wideLanes, "offsets");
        }
        return lFinishBasedForm(plan, wideFunc, native, sum, 1, nullptr);
    }
    return lFinishBasedForm(plan, wideFunc, native, sum, 1, wideLanes);
}

/** The plan of lBuildDecodedBasedForm(). A plan it rejects leaves the IR as
    it was: the instructions it emitted are erased, as SCEVExpanderCleaner
    does in LLVM, since the decision is only made after they are emitted. */
static std::optional<MemoryPlan> lPlanDecodedBasedForm(const MemoryAccess &access, const AddressDecode &decode,
                                                       MemoryOpKey replacement) {
    llvm::SmallVector<llvm::Instruction *, 16> emitted;
    PlanBuilder builder(access.call->getContext(), llvm::ConstantFolder(),
                        llvm::IRBuilderCallbackInserter([&](llvm::Instruction *inst) { emitted.push_back(inst); }));
    builder.SetInsertPoint(access.call);
    std::optional<MemoryPlan> plan = lBuildDecodedBasedForm(access, decode, replacement, builder);
    if (!plan) {
        // In reverse order, so that each one is erased after its users.
        for (llvm::Instruction *inst : llvm::reverse(emitted)) {
            inst->eraseFromParent();
        }
    }
    return plan;
}

/** Turns the decode of inttoptr(splat(u) + c), c a constant vector or
    absent, into the uniform base inttoptr(u), inserted before the call, with
    c added to the lane offsets; false, and the decode unchanged, otherwise. */
static bool lPlanIntToPtrOfSplat(AddressDecode &decode, llvm::CallInst *callInst) {
    llvm::Operator *intToPtr = llvm::dyn_cast<llvm::Operator>(decode.root);
    if (intToPtr == nullptr || intToPtr->getOpcode() != llvm::Instruction::IntToPtr) {
        return false;
    }
    llvm::Value *integer = intToPtr->getOperand(0);
    // An inttoptr zero extends a narrower integer: the sum is that of the
    // extended parts only if it doesn't wrap as unsigned, and then the
    // lanes are zero extended too. A wider integer is truncated, which
    // gives the sum of the truncated parts.
    const bool narrower = integer->getType()->getScalarSizeInBits() < decode.indexBits;
    llvm::Constant *lanes = nullptr;
    if (llvm::BinaryOperator *sum = llvm::dyn_cast<llvm::BinaryOperator>(integer);
        sum != nullptr && (sum->getOpcode() == llvm::Instruction::Add || IsOrEquivalentToAdd(sum)) &&
        (!narrower || sum->getOpcode() != llvm::Instruction::Add || sum->hasNoUnsignedWrap())) {
        for (int k = 0; k < 2 && lanes == nullptr; ++k) {
            if (llvm::isa<llvm::ConstantDataVector>(sum->getOperand(k)) ||
                llvm::isa<llvm::ConstantVector>(sum->getOperand(k)) ||
                llvm::isa<llvm::ConstantAggregateZero>(sum->getOperand(k))) {
                lanes = llvm::cast<llvm::Constant>(sum->getOperand(k));
                integer = sum->getOperand(1 - k);
            }
        }
    }
    llvm::Value *uniformInt = llvm::getSplatValue(integer);
    if (uniformInt == nullptr) {
        return false;
    }
    llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> offsets;
    for (unsigned i = 0; i < decode.laneCount(); ++i) {
        llvm::ConstantInt *c =
            lanes != nullptr ? llvm::dyn_cast_or_null<llvm::ConstantInt>(lanes->getAggregateElement(i)) : nullptr;
        if (lanes != nullptr && c == nullptr) {
            return false;
        }
        offsets.push_back(c == nullptr ? llvm::APInt(decode.indexBits, 0)
                          : narrower   ? c->getValue().zext(decode.indexBits)
                                       : c->getValue().sextOrTrunc(decode.indexBits));
    }
    decode.base = AddressBase::Uniform;
    llvm::Instruction *base = new llvm::IntToPtrInst(uniformInt, decode.root->getType()->getScalarType(),
                                                     llvm::Twine(uniformInt->getName()) + "_to_ptr",
                                                     ISPC_INSERTION_POINT_INSTRUCTION(callInst));
    LLVMCopyMetadata(base, callInst);
    decode.root = base;
    for (unsigned i = 0; i < decode.laneCount(); ++i) {
        decode.laneOffsets[i] += offsets[i];
    }
    return true;
}

/** The based form of a general pseudo gather or scatter: a uniform base and
    offsets recovered from the addresses, with a scale of 2, 4 or 8 divided
    out of the offsets and, for the factored form, the constant part of the
    offsets moved to the delta. */
static std::optional<MemoryPlan> lPlanBasedForm(const MemoryAccess &access) {
    // Only the general pseudo gathers and scatters are converted. A prefetch
    // is left alone: no target has a vector prefetch instruction.
    if (!access.isPseudo() || access.form() != MemoryOpForm::General ||
        (access.kind() != MemoryOpKind::Gather && access.kind() != MemoryOpKind::Scatter)) {
        return std::nullopt;
    }
    // The plan's values are vectors of the target width. A call with
    // another lane count, which only hand-written IR has, is left alone;
    // RecoverBaseOffsets() itself accepts any lane count.
    if (access.laneCount() != static_cast<unsigned>(g->target->getVectorWidth())) {
        return std::nullopt;
    }
    llvm::CallInst *callInst = access.call;
    const bool isGather = access.kind() == MemoryOpKind::Gather;
    // The target's preference selects the base-offsets form, or the factored
    // form that the emulated implementations take; the offset width stays
    // that of the addresses unless the offsets are narrowed below.
    const bool native = isGather ? g->target->useGather() : g->target->useScatter();
    MemoryOpKey replacement = access.op->key;
    replacement.form = native ? MemoryOpForm::BaseOffsets : MemoryOpForm::Factored;
    // The offsets have the width of the pointers.
    const llvm::DataLayout &DL = callInst->getModule()->getDataLayout();
    replacement.offsetBits = DL.getPointerSizeInBits(access.addresses()->getType()->getPointerAddressSpace());
    MemoryOpKey narrowed = replacement;
    narrowed.offsetBits = 32;

    // The addresses as the GEPs state them: a uniform base gives the based
    // form directly, per-lane pointers have none. Only pointers made from
    // integers go to the integer recovery below.
    llvm::Value *ptrs = GetPointerAddresses(access.addresses(), DL);
    if (ptrs == nullptr) {
        return std::nullopt;
    }
    std::optional<AddressDecode> decode = DecodeVaryingAddress(ptrs, DL);
    if (!decode) {
        return std::nullopt;
    }
    if (decode->base == AddressBase::Uniform) {
        return lPlanDecodedBasedForm(access, *decode, replacement);
    }
    if (decode->base != AddressBase::Integer) {
        return std::nullopt;
    }
    // inttoptr(splat(u) + c) with constant lanes c, also under GEPs: the
    // uniform base inttoptr(u) with c added to the lanes. Every lane of
    // inttoptr(splat(u)) is that one pointer, and constant offsets keep the
    // lanes in its object in a valid program. (The ptrtoint of a pointer as u
    // is decoded as that pointer.)
    if (lPlanIntToPtrOfSplat(*decode, callInst)) {
        std::optional<MemoryPlan> plan = lPlanDecodedBasedForm(access, *decode, replacement);
        if (!plan) {
            // A rejected plan leaves the IR as it was.
            llvm::cast<llvm::Instruction>(decode->root)->eraseFromParent();
        }
        return plan;
    }
    if (decode->viaGEP) {
        return std::nullopt;
    }

    llvm::Module *M = callInst->getModule();
    llvm::Function *gatherScatterFunc = GetMemoryOpFunction(M, replacement);
    if (gatherScatterFunc == nullptr || (g->opt.force32BitAddressing && GetMemoryOpFunction(M, narrowed) == nullptr)) {
        // The replacement function this conversion may select is not
        // declared in this module (hand-written IR, or a late run after
        // GlobalDCE removed an unused declaration). Which of the two widths
        // is used is only known after the recipe is materialized, so both
        // must be present rather than mutating the IR and then giving up.
        return std::nullopt;
    }

    // Try to describe the integers as a single base and an array of offsets.
    // The query is read-only; the recipe is materialized only once the
    // conversion is accepted, so a general gather/scatter with varying base
    // pointers leaves the IR unchanged and is left as is.
    // The base is made a pointer again with an inttoptr of the uniform
    // integer. An integer loaded from memory has no known provenance, so it
    // may be the base unless the offsets may carry a pointer too. LLVM folds
    // inttoptr(ptrtoint p) to p, which gives every lane p's provenance: right
    // only if the offsets can't take a lane to another object. Any integer
    // value can, like a distance between two objects passed as an argument
    // (#3983), so the ptrtoint of a pointer is the base only for offsets made
    // of constants alone, such as 4 * programIndex.
    std::optional<BaseOffsetsRecipe> recipe = RecoverBaseOffsets(access);
    const bool baseOk =
        recipe && ((recipe->baseOrigin == BaseOrigin::LoadedInteger && !lOffsetsMayCarryPointers(*recipe)) ||
                   (recipe->baseOrigin == BaseOrigin::PtrToInt && lOffsetsAreConstant(*recipe)));
    if (!baseOk) {
        return std::nullopt;
    }
    // The recovered base is a numeric decomposition of the addresses, not a
    // proof of pointer provenance (#3983); this rule treats it as the legacy
    // matcher's result.
    BaseOffsetsValues recovered = MaterializeBaseOffsets(*recipe, callInst);
    llvm::Value *basePtr = recovered.base;
    llvm::Value *offsetVector = recovered.offsets;

    // Cast the base pointer to a void *, since that's what the
    // __pseudo_*_base_offsets_* functions want.
    basePtr = new llvm::IntToPtrInst(basePtr, LLVMTypes::VoidPointerType, llvm::Twine(basePtr->getName()) + "_2void",
                                     ISPC_INSERTION_POINT_INSTRUCTION(callInst));
    LLVMCopyMetadata(basePtr, callInst);
    MemoryPlan plan(PlanShape::BasedForm, "gs-to-based");
    plan.base = basePtr;

    if (native) {

        // See if the offsets are scaled by 2, 4, or 8.  If so,
        // extract that scale factor and rewrite the offsets to remove
        // it.
        llvm::Value *offsetScale = lExtractOffsetVector248Scale(&offsetVector, false);

        // If we're doing 32-bit addressing on a 64-bit target, here we
        // will see if we can call one of the 32-bit variants of the pseudo
        // gather/scatter functions.
        if (g->opt.force32BitAddressing && lOffsets32BitSafe(&offsetVector, callInst)) {
            gatherScatterFunc = GetMemoryOpFunction(M, narrowed);
        }

        plan.op = LookupMemoryOp(gatherScatterFunc->getName());
        plan.function = gatherScatterFunc;
        plan.scale = offsetScale;
        plan.offsets = offsetVector;
    } else {
        // Try to decompose the offset vector into a compile time constant
        // component and a varying component.  The constant component is
        // passed as a separate parameter to the gather/scatter functions,
        // which in turn allows their implementations to end up emitting
        // x86 instructions with constant offsets encoded in them.
        llvm::Value *constOffset = nullptr;
        llvm::Value *variableOffset = nullptr;
        lExtractConstantOffset(offsetVector, &constOffset, &variableOffset, callInst);
        if (constOffset == nullptr) {
            constOffset = LLVMIntAsType(0, offsetVector->getType());
        }
        if (variableOffset == nullptr) {
            variableOffset = LLVMIntAsType(0, offsetVector->getType());
        }

        // See if the varying component is scaled by 2, 4, or 8.  If so,
        // extract that scale factor and rewrite variableOffset to remove
        // it.  (This also is pulled out so that we can match the scales by
        // 2/4/8 offered by x86 addressing operators.)
        llvm::Value *offsetScale = lExtractOffsetVector248Scale(&variableOffset, false);

        // If we're doing 32-bit addressing on a 64-bit target, here we
        // will see if we can call one of the 32-bit variants of the pseudo
        // gather/scatter functions.
        if (g->opt.force32BitAddressing && lOffsets32BitSafe(&variableOffset, &constOffset, callInst)) {
            gatherScatterFunc = GetMemoryOpFunction(M, narrowed);
        }

        plan.op = LookupMemoryOp(gatherScatterFunc->getName());
        plan.function = gatherScatterFunc;
        plan.scale = offsetScale;
        plan.offsets = variableOffset;
        plan.delta = constOffset;
    }
    return plan;
}

/** True when v is computed from constants alone, as lExtractConstantOffset()
    takes it: a constant, or a cast, sum or product of such values, like
    zext(true). */
static bool lIsConstantPart(llvm::Value *v, int depth = 0) {
    if (llvm::isa<llvm::Constant>(v)) {
        return true;
    }
    if (depth > 8) {
        return false;
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
        return lIsConstantPart(cast->getOperand(0), depth + 1);
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v);
    return bop != nullptr && lIsConstantPart(bop->getOperand(0), depth + 1) &&
           lIsConstantPart(bop->getOperand(1), depth + 1);
}

/** True when v, not itself a constant, has a constant addend that
    lExtractConstantOffset() would split off: a sum, or a product or cast of
    one, with a constant somewhere in it. */
static bool lHasConstantAddend(llvm::Value *v, int depth = 0) {
    if (llvm::isa<llvm::Constant>(v) || depth > 8) {
        return depth > 8;
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
        return lHasConstantAddend(cast->getOperand(0), depth + 1);
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (bop == nullptr) {
        return false;
    }
    const bool add = bop->getOpcode() == llvm::Instruction::Add || bop->getOpcode() == llvm::Instruction::Sub ||
                     IsOrEquivalentToAdd(bop);
    const bool product = bop->getOpcode() == llvm::Instruction::Mul || bop->getOpcode() == llvm::Instruction::Shl;
    if (!add && !product) {
        return false;
    }
    for (llvm::Value *op : bop->operands()) {
        if ((add && lIsConstantPart(op)) || lHasConstantAddend(op, depth + 1)) {
            return true;
        }
    }
    return false;
}

/** True when no add, shl or mul that lExtractConstantOffset() splits vec at
    may wrap as a signed value: then sext(c + v) is sext(c) + sext(v). Casts
    are not looked through. */
static bool lSplitIsNSW(llvm::Value *vec, int depth) {
    if (llvm::isa<llvm::Constant>(vec)) {
        return true;
    }
    // As in lSplitIsNUW(), deeper values aren't checked.
    if (depth > 8) {
        return false;
    }
    if (llvm::isa<llvm::CastInst>(vec)) {
        return false;
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(vec);
    if (bop == nullptr) {
        return true;
    }
    // A disjoint or is a sum that wraps neither way, and it is split as one.
    const bool disjointOr = IsOrEquivalentToAdd(bop);
    if (bop->getOpcode() == llvm::Instruction::Add || disjointOr) {
        // Splitting (v0 + c) + v1 makes the new sum v0 + v1, which may wrap
        // where the original sums don't (int8 (-100 + 50) + -70). With two
        // variable operands, neither may have a constant addend.
        llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
        const bool twoVariable = !llvm::isa<llvm::Constant>(op0) && !llvm::isa<llvm::Constant>(op1);
        if (twoVariable && (lHasConstantAddend(op0) || lHasConstantAddend(op1))) {
            return false;
        }
        return (disjointOr || bop->hasNoSignedWrap()) && lSplitIsNSW(op0, depth + 1) && lSplitIsNSW(op1, depth + 1);
    }
    switch (bop->getOpcode()) {
    case llvm::Instruction::Shl:
    case llvm::Instruction::Mul:
        // A product is split by distributing it over the parts of its
        // operands: (c + v) * k is c * k + v * k, and v * k may wrap where the
        // product doesn't (int8 (-65 + 1) * 2). Only a product of operands
        // without a constant addend is split.
        return bop->hasNoSignedWrap() && !lHasConstantAddend(bop->getOperand(0)) &&
               !lHasConstantAddend(bop->getOperand(1));
    default:
        return true;
    }
}

/** The lanes of v, a constant or arithmetic of constants that
    lExtractConstantOffset() made (adds, subtracts, multiplies, shifts and
    extensions), at the width of v; false for anything else, or if an
    operation overflows as a signed value. The constants that
    lExtractConstantOffset() regroups are added in a new order: (v + c1) + c2
    with nsw is v + (c1 + c2) only if c1 + c2 doesn't overflow either, as
    (INT32_MIN + INT32_MAX) + 1 shows. */
static bool lEvaluateLanes(llvm::Value *v, llvm::SmallVectorImpl<llvm::APInt> &lanes, int depth = 0) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    if (vt == nullptr || !vt->getElementType()->isIntegerTy() || depth > 16) {
        return false;
    }
    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
        if (c->containsUndefOrPoisonElement()) {
            return false;
        }
        for (unsigned i = 0; i < vt->getNumElements(); ++i) {
            llvm::ConstantInt *ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getAggregateElement(i));
            if (ci == nullptr) {
                return false;
            }
            lanes.push_back(ci->getValue());
        }
        return true;
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
        llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> from;
        unsigned bits = vt->getScalarSizeInBits();
        if (!lEvaluateLanes(cast->getOperand(0), from, depth + 1)) {
            return false;
        }
        for (const llvm::APInt &lane : from) {
            switch (cast->getOpcode()) {
            case llvm::Instruction::SExt:
                lanes.push_back(lane.sext(bits));
                break;
            case llvm::Instruction::ZExt:
                lanes.push_back(lane.zext(bits));
                break;
            case llvm::Instruction::Trunc:
                if (!lane.isSignedIntN(bits)) {
                    return false;
                }
                lanes.push_back(lane.trunc(bits));
                break;
            default:
                return false;
            }
        }
        return true;
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v);
    llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> a, b;
    if (bop == nullptr || !lEvaluateLanes(bop->getOperand(0), a, depth + 1) ||
        !lEvaluateLanes(bop->getOperand(1), b, depth + 1)) {
        return false;
    }
    for (unsigned i = 0; i < a.size(); ++i) {
        bool overflow = false;
        switch (bop->getOpcode()) {
        case llvm::Instruction::Add:
            lanes.push_back(a[i].sadd_ov(b[i], overflow));
            break;
        case llvm::Instruction::Sub:
            lanes.push_back(a[i].ssub_ov(b[i], overflow));
            break;
        case llvm::Instruction::Mul:
            lanes.push_back(a[i].smul_ov(b[i], overflow));
            break;
        case llvm::Instruction::Shl:
            if (b[i].uge(a[i].getBitWidth())) {
                return false;
            }
            lanes.push_back(a[i].sshl_ov(b[i], overflow));
            break;
        case llvm::Instruction::Or:
            lanes.push_back(a[i] | b[i]);
            break;
        default:
            return false;
        }
        if (overflow) {
            return false;
        }
    }
    return true;
}

/** True when v, a constant or arithmetic of constants that
    lExtractConstantOffset() made, evaluates without a signed overflow
    (lEvaluateLanes()). */
static bool lEvaluatesExactly(llvm::Value *v) {
    llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> lanes;
    return lEvaluateLanes(v, lanes);
}

/** True when scale * constOffset + delta, computed with sign extended lanes,
    fits in 32 bits in every lane; constOffset and delta must evaluate to
    constants (lEvaluateLanes()). */
static bool lDeltaFits32(llvm::Value *constOffset, llvm::Value *scale, llvm::Value *delta) {
    llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> c, d;
    llvm::ConstantInt *s = llvm::dyn_cast<llvm::ConstantInt>(scale);
    if (s == nullptr || !lEvaluateLanes(constOffset, c) || !lEvaluateLanes(delta, d) || c.size() != d.size()) {
        return false;
    }
    for (unsigned i = 0; i < c.size(); ++i) {
        llvm::APInt lane = c[i].sext(128) * s->getValue().sext(128) + d[i].sext(128);
        if (!lane.isSignedIntN(32)) {
            return false;
        }
    }
    return true;
}

/** Try to improve the decomposition between compile-time constant and
    compile-time unknown offsets in calls to the __pseudo_*_base_offsets*
    functions. After other optimizations have run, we will sometimes be
    able to pull more terms out of the unknown part and add them into the
    compile-time-known part.
 */
static std::optional<MemoryPlan> lPlanMoreConst(const MemoryAccess &access) {
    // Only the factored pseudo forms carry a separate constant offset. (The
    // legacy table also listed the non-factored base-offset forms, whose
    // uniform scale in that operand position never decomposed.)
    if (!access.isPseudo() || access.form() != MemoryOpForm::Factored ||
        (access.kind() != MemoryOpKind::Gather && access.kind() != MemoryOpKind::Scatter)) {
        return std::nullopt;
    }
    // A constant moved out of the offsets is multiplied by the scale, which a
    // direct call of the pseudo form may take at run time.
    llvm::ConstantInt *varScale = llvm::dyn_cast<llvm::ConstantInt>(access.scale());
    if (varScale == nullptr) {
        return std::nullopt;
    }
    llvm::CallInst *callInst = access.call;

    // Grab the old variable offset
    llvm::Value *origVariableOffset = access.offsets();

    // If it's zero, we're done.  Don't go and think that we're clever by
    // adding these zeros to the constant offsets.
    if (llvm::isa<llvm::ConstantAggregateZero>(origVariableOffset)) {
        return std::nullopt;
    }

    // The lowering sign extends 32-bit offsets and deltas to 64 bits (with
    // 64-bit pointers), so a constant can only be moved out of the offsets if
    // the arithmetic it is moved out of doesn't wrap as a signed value, and
    // the new delta, scale * constant + delta, must fit in 32 bits.
    const bool extended = access.offsetBits() == 32 && callInst->getModule()->getDataLayout().getPointerSizeInBits(
                                                           access.base()->getType()->getPointerAddressSpace()) == 64;
    if (extended && !lSplitIsNSW(origVariableOffset)) {
        return std::nullopt;
    }

    // Try to decompose the old variable offset
    llvm::Value *constOffset = nullptr;
    llvm::Value *variableOffset = nullptr;
    lExtractConstantOffset(origVariableOffset, &constOffset, &variableOffset, callInst);

    // No luck
    if (constOffset == nullptr) {
        lDeleteUnusedParts(constOffset, variableOffset);
        return std::nullopt;
    }
    if (extended && !lDeltaFits32(constOffset, access.scale(), access.delta())) {
        lDeleteUnusedParts(constOffset, variableOffset);
        return std::nullopt;
    }

    // Total luck: everything could be moved to the constant offset
    if (variableOffset == nullptr) {
        variableOffset = LLVMIntAsType(0, origVariableOffset->getType());
    }

    // We need to scale the value we add to the constant offset by the
    // 2/4/8 scale for the variable offset, if present.
    llvm::Value *scaleSmear = nullptr;
    if (origVariableOffset->getType() == LLVMTypes::Int64VectorType) {
        // The factored scale is signed, as in the lowering (lOffsetAddress).
        scaleSmear = LLVMInt64Vector(varScale->getSExtValue());
    } else {
        scaleSmear = LLVMInt32Vector((int32_t)varScale->getZExtValue());
    }

    constOffset = llvm::BinaryOperator::Create(llvm::Instruction::Mul, constOffset, scaleSmear, constOffset->getName(),
                                               ISPC_INSERTION_POINT_INSTRUCTION(callInst));

    // And add the additional offset to the original constant offset
    constOffset = llvm::BinaryOperator::Create(llvm::Instruction::Add, constOffset, access.delta(),
                                               access.delta()->getName(), ISPC_INSERTION_POINT_INSTRUCTION(callInst));

    // The same builtin, with the new offsets and delta.
    MemoryPlan plan(PlanShape::BasedForm, "more-const");
    plan.op = access.op;
    plan.function = callInst->getCalledFunction();
    plan.base = access.base();
    plan.scale = access.scale();
    plan.offsets = variableOffset;
    plan.delta = constOffset;
    return plan;
}

/** Emits a BasedForm plan. A plan that calls the access's own builtin
    changes the operands that differ in place; otherwise a call to the
    plan's builtin replaces the access. */
static llvm::CallInst *lEmitBasedForm(const MemoryAccess &access, const MemoryPlan &plan) {
    llvm::CallInst *callInst = access.call;
    const MemoryOp *op = plan.op;
    Assert(op != nullptr && (op->form() == MemoryOpForm::BaseOffsets || op->form() == MemoryOpForm::Factored));
    const MemoryOpLayout &layout = op->layout;
    if (plan.function == callInst->getCalledFunction()) {
        auto update = [callInst](int index, llvm::Value *v) {
            if (index >= 0 && callInst->getArgOperand(index) != v) {
                callInst->setArgOperand(index, v);
            }
        };
        update(layout.base, plan.base);
        update(layout.offsets, plan.offsets);
        update(layout.scale, plan.scale);
        update(layout.delta, plan.delta);
        return callInst;
    }

    llvm::SmallVector<llvm::Value *, 6> args(layout.numArgs, nullptr);
    args[layout.base] = plan.base;
    args[layout.scale] = plan.scale;
    args[layout.offsets] = plan.offsets;
    if (layout.delta >= 0) {
        args[layout.delta] = plan.delta;
    }
    if (layout.value >= 0) {
        args[layout.value] = access.value();
    }
    args[layout.mask] = access.mask();
    // Passing no insertion point leaves the call outside of any basic block,
    // as ReplaceInstWithInst() wants it.
    llvm::CallInst *newCall =
        llvm::CallInst::Create(plan.function, args, callInst->getName(), static_cast<llvm::InsertPosition>(nullptr));
    LLVMCopyMetadata(newCall, callInst);
    llvm::ReplaceInstWithInst(callInst, newCall);
    return newCall;
}

static llvm::Value *lComputeCommonPointer(llvm::Value *base, llvm::Type *baseType, llvm::Value *offsets,
                                          llvm::Instruction *insertBefore) {
    llvm::Value *firstOffset = LLVMExtractFirstVectorElement(offsets);
    Assert(firstOffset != nullptr);

    return LLVMGEPInst(base, baseType, firstOffset, "ptr", insertBefore);
}

/** Returns true if the lanes of x hold one value, so that lane 0 is poison
    only if every lane is: llvm::isSplatValue(x), which takes a shuffle for a
    splat only if no lane of its mask is poison, followed through phis, casts
    that keep the lanes and binary operators, like the phi of a uniform loop
    counter.
 */
static bool lLanesAreUniform(llvm::Value *x, llvm::SmallPtrSetImpl<llvm::Value *> &visited, int depth = 0) {
    if (llvm::isSplatValue(x)) {
        return true;
    }
    if (!visited.insert(x).second) {
        // Seen before: found uniform, or on a cycle through a phi.
        return true;
    }
    if (depth > 16) {
        return false;
    }
    if (llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(x)) {
        return llvm::all_of(phi->incoming_values(),
                            [&](llvm::Value *incoming) { return lLanesAreUniform(incoming, visited, depth + 1); });
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(x)) {
        return LLVMCastKeepsLanes(cast) && lLanesAreUniform(cast->getOperand(0), visited, depth + 1);
    }
    if (llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(x)) {
        return lLanesAreUniform(bop->getOperand(0), visited, depth + 1) &&
               lLanesAreUniform(bop->getOperand(1), visited, depth + 1);
    }
    return false;
}

/** The facts, besides being defined, that lLaneZeroIsExact() checks lane 0
    of a vector to have: no greater than every lane that is defined, as a
    signed or as an unsigned number, and non-negative. They are bits of an
    unsigned value, combined with | and &. */
constexpr unsigned LaneZeroLeastSigned = 1;
constexpr unsigned LaneZeroLeastUnsigned = 2;
constexpr unsigned LaneZeroNonNegative = 4;

/** Returns true if lane 0 of v, a vector or a scalar, is non-negative where
    it is defined: if its known bits say so, or through phis (on a cycle, if
    it is so on every way into the loop), splats, inserts into lane 0,
    extensions, ors and the operations below, like the counter of a foreach
    loop. A walk that fails returns false up to the top, so the phis it
    assumed are never relied on. With nsw, the add, mul or shl of non-negative values
    doesn't overflow, where it is defined, and stays non-negative.
 */
static bool lLaneZeroIsNonNegative(llvm::Value *v, llvm::SmallPtrSetImpl<llvm::PHINode *> &phis, int depth = 0) {
    if (!v->getType()->isIntOrIntVectorTy()) {
        return false;
    }
    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
        llvm::Constant *laneZero = v->getType()->isVectorTy() ? c->getAggregateElement(0u) : c;
        llvm::ConstantInt *ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(laneZero);
        return ci != nullptr && !ci->getValue().isNegative();
    }
    llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (inst == nullptr) {
        return false;
    }
    const llvm::DataLayout &DL = inst->getModule()->getDataLayout();
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    llvm::KnownBits known = vt != nullptr
                                ? llvm::computeKnownBits(v, llvm::APInt::getOneBitSet(vt->getNumElements(), 0), DL)
                                : llvm::computeKnownBits(v, DL);
    if (known.isNonNegative()) {
        return true;
    }
    if (depth > 12) {
        return false;
    }
    if (llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
        if (!phis.insert(phi).second) {
            return true;
        }
        return llvm::all_of(phi->incoming_values(),
                            [&](llvm::Value *incoming) { return lLaneZeroIsNonNegative(incoming, phis, depth + 1); });
    }
    if (llvm::ShuffleVectorInst *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(inst)) {
        // Lane 0 of a shuffle is a lane of one of its operands.
        int lane = shuffle->getMaskValue(0);
        unsigned n = llvm::cast<llvm::FixedVectorType>(shuffle->getOperand(0)->getType())->getNumElements();
        if (lane != 0 && lane != (int)n) {
            return false;
        }
        return lLaneZeroIsNonNegative(shuffle->getOperand(lane == 0 ? 0 : 1), phis, depth + 1);
    }
    if (llvm::InsertElementInst *insert = llvm::dyn_cast<llvm::InsertElementInst>(inst)) {
        llvm::ConstantInt *index = llvm::dyn_cast<llvm::ConstantInt>(insert->getOperand(2));
        if (index == nullptr) {
            return false;
        }
        return lLaneZeroIsNonNegative(insert->getOperand(index->isZero() ? 1 : 0), phis, depth + 1);
    }
    if (llvm::isa<llvm::ZExtInst>(inst)) {
        return true;
    }
    if (llvm::isa<llvm::SExtInst>(inst)) {
        return lLaneZeroIsNonNegative(inst->getOperand(0), phis, depth + 1);
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(inst);
    if (bop == nullptr) {
        return false;
    }
    llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
    switch (bop->getOpcode()) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Mul:
    case llvm::Instruction::Shl:
        return bop->hasNoSignedWrap() && lLaneZeroIsNonNegative(op0, phis, depth + 1) &&
               lLaneZeroIsNonNegative(op1, phis, depth + 1);
    case llvm::Instruction::Or:
        return lLaneZeroIsNonNegative(op0, phis, depth + 1) && lLaneZeroIsNonNegative(op1, phis, depth + 1);
    default:
        return false;
    }
}

/** Returns true if lane 0 of v is non-negative where it is defined. */
static bool lLaneZeroIsNonNegative(llvm::Value *v) {
    llvm::SmallPtrSet<llvm::PHINode *, 8> phis;
    return lLaneZeroIsNonNegative(v, phis);
}

/** Returns true if c, a constant vector of integers, has lane 0 no greater
    than every other lane in the given orders. */
static bool lConstantLaneZeroIsLeast(llvm::Constant *c, unsigned order) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(c->getType());
    llvm::ConstantInt *c0 = llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getAggregateElement(0u));
    if (vt == nullptr || c0 == nullptr) {
        return false;
    }
    for (unsigned i = 1; i < vt->getNumElements(); ++i) {
        llvm::ConstantInt *ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getAggregateElement(i));
        if (ci == nullptr || ((order & LaneZeroLeastSigned) && ci->getValue().slt(c0->getValue())) ||
            ((order & LaneZeroLeastUnsigned) && ci->getValue().ult(c0->getValue()))) {
            return false;
        }
    }
    return true;
}

/** Returns the constant that v, an operand of an add or an or, folds to if
    its lanes are smallest in lane 0 as signed numbers, like <0, 1, 2, ...> or
    splat(-1), or nullptr. If lane 0 is non-negative, so are the others, and
    they are in the same order as unsigned numbers. */
static llvm::Constant *lAddedLaneConstants(llvm::Value *v) {
    llvm::Constant *c = LLVMFoldToConstant(v);
    return c != nullptr && lConstantLaneZeroIsLeast(c, LaneZeroLeastSigned) ? c : nullptr;
}

/** Returns true if lane 0 of v, offsets whose lanes that are on are uniform
    or linear, holds the offset that those lanes imply for it, also when it
    is off: it is defined if any lane is, and no greater than the lanes that
    are defined in the given orders (LaneZero bits). The lane facts follow
    from the operations of v in every lane where they are defined, and the
    flags, like nsw, that they use hold in each such lane. But lane 0 of
    s + <-1, 0, 1, ...> with nsw is poison for s = INT32_MIN while the other
    lanes aren't, and the offsets of sext(s + <1, 2, ...>) for s = INT32_MAX
    - 1 are linear but for lane 0, which didn't wrap where the others did:
    the analyses assume that 32-bit lanes that are on don't wrap relative to
    each other, and lane 0 must be in their order to be extended.
    Lane 0 is exact if all lanes hold one value (lLanesAreUniform()), for a
    constant that has the orders, and through phis, extensions, an add of a
    uniform value or of a constant whose lanes are smallest in lane 0 (also
    as an or, if they are non-negative), and a mul or a shl by a constant,
    as long as the flags of the operation that make lane 0 poison or break
    the orders need the operand to have the orders that keep them in lane 0
    when they hold in another.
 */
static bool lLaneZeroIsExact(llvm::Value *v, unsigned order, llvm::DenseMap<llvm::Value *, unsigned> &phis,
                             int depth = 0) {
    bool nonNegative = (order & LaneZeroNonNegative) ||
                       ((order & LaneZeroLeastSigned) && (order & LaneZeroLeastUnsigned) && lLaneZeroIsNonNegative(v));
    if (nonNegative && (order & LaneZeroLeastSigned)) {
        // The lanes that are defined are no less than lane 0 and so are
        // non-negative, too: both orders are the same.
        order &= ~LaneZeroLeastUnsigned;
    }
    if ((order & LaneZeroNonNegative) && lLaneZeroIsNonNegative(v)) {
        order &= ~LaneZeroNonNegative;
    }
    llvm::SmallPtrSet<llvm::Value *, 8> uniformVisited;
    if (lLanesAreUniform(v, uniformVisited)) {
        // The value of every lane may still be negative.
        return (order & LaneZeroNonNegative) == 0;
    }
    if (llvm::Constant *c = LLVMFoldToConstant(v)) {
        if (!lConstantLaneZeroIsLeast(c, order & ~LaneZeroNonNegative)) {
            return false;
        }
        return !(order & LaneZeroNonNegative) ||
               !llvm::cast<llvm::ConstantInt>(c->getAggregateElement(0u))->getValue().isNegative();
    }
    if (depth > 16) {
        return false;
    }
    if (llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        auto [it, inserted] = phis.try_emplace(phi, order);
        if (!inserted) {
            // Seen before: on a cycle, lane 0 is exact if it is on every way
            // into the loop, with the orders assumed for the phi.
            return (order & ~it->second) == 0;
        }
        return llvm::all_of(phi->incoming_values(),
                            [&](llvm::Value *incoming) { return lLaneZeroIsExact(incoming, order, phis, depth + 1); });
    }
    if (llvm::isa<llvm::SExtInst>(v)) {
        // The sext of lane 0 is on the line of the lanes that are on if it
        // didn't wrap where they didn't: if it is the least in the signed
        // order. A sext keeps that order, and both orders of lanes that are
        // in both: they have the same sign.
        llvm::Value *op = llvm::cast<llvm::CastInst>(v)->getOperand(0);
        unsigned opOrder = LaneZeroLeastSigned | (order & (LaneZeroLeastUnsigned | LaneZeroNonNegative));
        return lLaneZeroIsExact(op, opOrder, phis, depth + 1);
    }
    if (llvm::ZExtInst *zext = llvm::dyn_cast<llvm::ZExtInst>(v)) {
        // Likewise for a zext and the unsigned order, which gives both
        // orders, and a non-negative lane 0. With nneg, lane 0 is poison if
        // it is negative.
        unsigned opOrder = LaneZeroLeastUnsigned | (zext->hasNonNeg() ? LaneZeroNonNegative : 0);
        return lLaneZeroIsExact(zext->getOperand(0), opOrder, phis, depth + 1);
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (bop == nullptr) {
        return false;
    }
    llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
    switch (bop->getOpcode()) {
    case llvm::Instruction::Add: {
        // The addend is a constant whose lanes are smallest in lane 0 as
        // signed numbers, or a value that is the same in every lane. With
        // nuw, a lane wraps if lane 0 does, when lane 0 is the least in the
        // unsigned order and so is the addend; nsw likewise, upwards. A
        // negative addend may make lane 0 wrap downwards alone, but not if
        // lane 0 is non-negative, which it stays for a non-negative addend
        // and nsw. Without the flags, an order of the result may break where
        // a lane wraps.
        llvm::Constant *c = lAddedLaneConstants(op1);
        if (c == nullptr) {
            std::swap(op0, op1);
            c = lAddedLaneConstants(op1);
        }
        llvm::SmallPtrSet<llvm::Value *, 8> addendVisited;
        if (c == nullptr && !lLanesAreUniform(op1, addendVisited)) {
            std::swap(op0, op1);
            addendVisited.clear();
            if (!lLanesAreUniform(op1, addendVisited)) {
                return false;
            }
        }
        bool addendNonNegative = c != nullptr ? !llvm::cast<llvm::ConstantInt>(c->getAggregateElement(0u))->isNegative()
                                              : lLaneZeroIsNonNegative(op1);
        // The lanes of a constant that is smallest in lane 0 as signed
        // numbers are in the unsigned order too if they are non-negative.
        bool addendLeastUnsigned = c == nullptr || addendNonNegative;
        bool nsw = bop->hasNoSignedWrap(), nuw = bop->hasNoUnsignedWrap();
        if (((order & (LaneZeroLeastSigned | LaneZeroNonNegative)) && !nsw) ||
            ((order & LaneZeroLeastUnsigned) && !nuw) || ((order & LaneZeroNonNegative) && !addendNonNegative) ||
            (nuw && !addendLeastUnsigned)) {
            return false;
        }
        unsigned opOrder = order;
        if (nsw) {
            opOrder |= LaneZeroLeastSigned | (addendNonNegative ? 0 : LaneZeroNonNegative);
        }
        if (nuw) {
            opOrder |= LaneZeroLeastUnsigned;
        }
        return lLaneZeroIsExact(op0, opOrder, phis, depth + 1);
    }
    case llvm::Instruction::Or: {
        // An or of a non-negative constant makes no lane smaller in either
        // order. It keeps lane 0 the least if it adds without carries, and
        // lane 0 unchanged if its constant is 0 there; otherwise lane 0 is
        // only defined, if the or isn't marked disjoint.
        llvm::Constant *c = lAddedLaneConstants(op1);
        if (c == nullptr || llvm::cast<llvm::ConstantInt>(c->getAggregateElement(0u))->isNegative()) {
            return false;
        }
        bool laneZeroKept = c->getAggregateElement(0u)->isNullValue() ||
                            llvm::haveNoCommonBitsSet(op0, op1, bop->getModule()->getDataLayout());
        bool disjoint = llvm::cast<llvm::PossiblyDisjointInst>(bop)->isDisjoint();
        if (!laneZeroKept && (order != 0 || disjoint)) {
            return false;
        }
        return lLaneZeroIsExact(op0, order, phis, depth + 1);
    }
    case llvm::Instruction::Mul:
    case llvm::Instruction::Shl: {
        // A mul or shl by a positive constant keeps the orders of lanes
        // that don't wrap. With nuw, a lane wraps if lane 0 does, when lane
        // 0 is the least in the unsigned order; with nsw, when it is also
        // non-negative, which it stays.
        if (bop->getOpcode() == llvm::Instruction::Mul && llvm::isa<llvm::Constant>(op0)) {
            std::swap(op0, op1);
        }
        llvm::Constant *c = LLVMFoldToConstant(op1);
        llvm::ConstantInt *factor =
            c != nullptr ? llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getSplatValue()) : nullptr;
        if (factor == nullptr || factor->isZero() || factor->getValue().isNegative() ||
            (bop->getOpcode() == llvm::Instruction::Shl &&
             factor->getValue().uge(bop->getType()->getScalarSizeInBits()))) {
            return false;
        }
        bool nsw = bop->hasNoSignedWrap(), nuw = bop->hasNoUnsignedWrap();
        if (((order & (LaneZeroLeastSigned | LaneZeroNonNegative)) && !nsw) ||
            ((order & LaneZeroLeastUnsigned) && !nuw)) {
            return false;
        }
        unsigned opOrder =
            order | (nsw ? LaneZeroLeastSigned | LaneZeroNonNegative : 0) | (nuw ? LaneZeroLeastUnsigned : 0);
        return lLaneZeroIsExact(op0, opOrder, phis, depth + 1);
    }
    default:
        return false;
    }
}

/** Returns true if the given lane of mask is known to be on: the mask is all
    on, a constant with the lane on, or the known bits of the lane say so.
 */
static bool lLaneIsKnownOn(llvm::Value *mask, unsigned lane, llvm::Instruction *inst) {
    if (GetMaskStatusFromValue(mask) == MaskStatus::all_on) {
        return true;
    }
    uint64_t maskBits = 0;
    if (GetMaskFromValue(mask, &maskBits)) {
        return lane < 64 && ((maskBits >> lane) & 1) != 0;
    }
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(mask->getType());
    if (vt == nullptr || lane >= vt->getNumElements()) {
        return false;
    }
    llvm::APInt demanded = llvm::APInt::getOneBitSet(vt->getNumElements(), lane);
    // A lane is on if its sign bit is set (all ones for a mask of i32 lanes).
    return llvm::computeKnownBits(mask, demanded, inst->getModule()->getDataLayout()).isNegative();
}

/** Returns true if some lane of mask is known to be on (lLaneIsKnownOn()). */
static bool lSomeLaneIsOn(llvm::Value *mask, llvm::Instruction *inst) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(mask->getType());
    unsigned laneCount = vt != nullptr ? vt->getNumElements() : 1;
    for (unsigned lane = 0; lane < laneCount; ++lane) {
        if (lLaneIsKnownOn(mask, lane, inst)) {
            return true;
        }
    }
    return false;
}

/** Returns true if lane 0 of mask is on whenever any lane is: the first lane
    that is on is then lane 0, and so is the lane that
    lComputeCommonPointerFromFirstOnLane() takes when no lane is on. That
    holds if lane 0 is known to be on (lLaneIsKnownOn()), for a mask that is
    all off, and through extensions, phis (on a cycle, if it holds on every
    way into the loop), ands and ors of masks for which it holds, and a
    comparison l < r or l <= r of a uniform r: if lane k is on, l[k] < r, and
    lane 0 of l is no greater than l[k] where that is defined
    (lLaneZeroIsExact()), like the mask i + <0, 1, ...> < end of the last
    iteration of a foreach loop. A samesign comparison may be poison in lane
    0 alone, and isn't taken.
 */
static bool lLaneZeroIsFirstOn(llvm::Value *mask, llvm::Instruction *inst,
                               llvm::SmallPtrSetImpl<llvm::Value *> &visited, int depth = 0) {
    // Every answer is the and of the answers below it, so a no ends the walk.
    // A value visited before has thus answered yes, or is being answered: on
    // a cycle, which goes through a phi, it is assumed to hold.
    if (!visited.insert(mask).second) {
        return true;
    }
    if (lLaneIsKnownOn(mask, 0, inst)) {
        return true;
    }
    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(mask)) {
        return c->isNullValue();
    }
    llvm::Instruction *mi = llvm::dyn_cast<llvm::Instruction>(mask);
    if (mi == nullptr || depth > 12) {
        return false;
    }
    if (llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(mi)) {
        return llvm::all_of(phi->incoming_values(), [&](llvm::Value *incoming) {
            return lLaneZeroIsFirstOn(incoming, inst, visited, depth + 1);
        });
    }
    if (llvm::isa<llvm::SExtInst>(mi) || llvm::isa<llvm::ZExtInst>(mi)) {
        return lLaneZeroIsFirstOn(mi->getOperand(0), inst, visited, depth + 1);
    }
    if (mi->getOpcode() == llvm::Instruction::And || mi->getOpcode() == llvm::Instruction::Or) {
        return lLaneZeroIsFirstOn(mi->getOperand(0), inst, visited, depth + 1) &&
               lLaneZeroIsFirstOn(mi->getOperand(1), inst, visited, depth + 1);
    }
    llvm::ICmpInst *cmp = llvm::dyn_cast<llvm::ICmpInst>(mi);
    if (cmp == nullptr || cmp->hasSameSign()) {
        return false;
    }
    llvm::CmpInst::Predicate pred = cmp->getPredicate();
    llvm::Value *lhs = cmp->getOperand(0), *rhs = cmp->getOperand(1);
    llvm::SmallPtrSet<llvm::Value *, 8> uniformVisited;
    if (!lLanesAreUniform(rhs, uniformVisited)) {
        std::swap(lhs, rhs);
        pred = llvm::CmpInst::getSwappedPredicate(pred);
        uniformVisited.clear();
        if (!lLanesAreUniform(rhs, uniformVisited)) {
            return false;
        }
    }
    unsigned order = 0;
    if (pred == llvm::CmpInst::ICMP_SLT || pred == llvm::CmpInst::ICMP_SLE) {
        order = LaneZeroLeastSigned;
    } else if (pred == llvm::CmpInst::ICMP_ULT || pred == llvm::CmpInst::ICMP_ULE) {
        order = LaneZeroLeastUnsigned;
    } else {
        return false;
    }
    llvm::DenseMap<llvm::Value *, unsigned> lanePhis;
    return lLaneZeroIsExact(lhs, order, lanePhis);
}

/** Returns the width of the pointer of access if its lowering sign-extends
    the offsets to it, as for 32-bit offsets with 64-bit pointers, and 0 if
    the offsets are used at their width.
 */
static unsigned lExtendedOffsetBits(const MemoryAccess &access) {
    const llvm::DataLayout &DL = access.call->getModule()->getDataLayout();
    unsigned pointerBits = DL.getPointerSizeInBits(access.base()->getType()->getPointerAddressSpace());
    return access.offsetBits() != 0 && access.offsetBits() < pointerBits ? pointerBits : 0;
}

/** The byte offsets of the lanes of a based form from its base, as its
    lowering computes them: sext(offsets) * scale + sext(delta) at the width
    of the base pointer, for 32-bit offsets with 64-bit pointers; nullptr for
    other offsets, which the lowering doesn't extend. The lane facts of
    lPlanLoadStore() are about these offsets: computed at 32 bits, they may
    wrap where the addresses don't, and the sign extensions that the lowering
    applies are as much a part of them as those of the program
    (LLVMVectorIsLinear()). */
static llvm::Value *lWideFullOffsets(const MemoryAccess &access) {
    llvm::CallInst *callInst = access.call;
    unsigned pointerBits = lExtendedOffsetBits(access);
    if (pointerBits == 0) {
        return nullptr;
    }
    llvm::FixedVectorType *wideType =
        llvm::FixedVectorType::get(llvm::IntegerType::get(*g->ctx, pointerBits), access.laneCount());
    llvm::IRBuilder<> builder(callInst);
    llvm::Value *offsets = builder.CreateSExt(access.offsets(), wideType, "offsets_wide");
    // The scale is signed in every based form, as in the lowering
    // (lOffsetAddress in ReplacePseudoMemoryOps). A direct call of a pseudo
    // gather or scatter may pass a scale that is known only at run time.
    llvm::Value *scale = builder.CreateVectorSplat(
        access.laneCount(), builder.CreateSExt(access.scale(), wideType->getElementType(), "scale_wide"));
    llvm::Value *wide = builder.CreateMul(offsets, scale, "scaled_wide");
    if (access.delta() != nullptr) {
        wide = builder.CreateAdd(wide, builder.CreateSExt(access.delta(), wideType, "delta_wide"), "full_wide");
    }
    return wide;
}

/** Returns the pointer of a Broadcast, Load or Store plan of access. The
    uniform and linear lane facts hold for the lanes that are on: the
    pointer comes from lane 0 if it is the first lane that is on
    (lLaneZeroIsFirstOn()) or its offsets and delta are exact there
    (lLaneZeroIsExact()), since the scale and the delta are applied at the
    width of the pointer (lWideFullOffsets()), and from the first lane that
    is on otherwise.
 */
static PlanPointer lPlanPointer(const MemoryAccess &access) {
    llvm::SmallPtrSet<llvm::Value *, 16> maskVisited;
    if (lLaneZeroIsFirstOn(access.mask(), access.call, maskVisited)) {
        return PlanPointer::Lane0;
    }
    // 32-bit offsets with 64-bit pointers are sign-extended, and lane 0 must
    // not have wrapped where the lanes that are on didn't.
    unsigned order = lExtendedOffsetBits(access) != 0 ? LaneZeroLeastSigned : 0;
    llvm::DenseMap<llvm::Value *, unsigned> phis;
    if (!lLaneZeroIsExact(access.offsets(), order, phis)) {
        return PlanPointer::FirstOnLane;
    }
    llvm::DenseMap<llvm::Value *, unsigned> deltaPhis;
    if (access.delta() != nullptr && !lLaneZeroIsExact(access.delta(), order, deltaPhis)) {
        return PlanPointer::FirstOnLane;
    }
    return PlanPointer::Lane0;
}

/** Like lComputeCommonPointer(), but computes the pointer from the offset of
    the first lane that is on (or of lane 0 if none is): offsets that are
    linear with the given stride for the lanes that are on give the same
    pointer for each of them.
 */
static llvm::Value *lComputeCommonPointerFromFirstOnLane(llvm::Value *base, llvm::Type *baseType, llvm::Value *offsets,
                                                         llvm::Value *mask, int stride,
                                                         llvm::Instruction *insertBefore) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(offsets->getType());
    Assert(vt != nullptr);
    int nElts = vt->getNumElements();

    // A lane is on if its sign bit is set, as the hardware gathers and the
    // checks of the mask that ISPC emits test it.
    llvm::Value *on = mask;
    if (!mask->getType()->getScalarType()->isIntegerTy(1)) {
        on = new llvm::ICmpInst(ISPC_INSERTION_POINT_INSTRUCTION(insertBefore), llvm::CmpInst::ICMP_SLT, mask,
                                llvm::Constant::getNullValue(mask->getType()), "on");
    }
    llvm::IntegerType *bitsType = llvm::IntegerType::get(*g->ctx, nElts);
    llvm::Value *bits = new llvm::BitCastInst(on, bitsType, "on_bits", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
    llvm::Function *cttz =
        llvm::Intrinsic::getOrInsertDeclaration(insertBefore->getModule(), llvm::Intrinsic::cttz, {bitsType});
    llvm::Value *lane =
        llvm::CallInst::Create(cttz, {bits, LLVMFalse}, "first_on", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
    // cttz gives nElts if no lane is on, which is taken to lane 0: by masking
    // it with nElts - 1 for a power of two, and with a select otherwise.
    if (llvm::isPowerOf2_32(nElts)) {
        lane = llvm::BinaryOperator::Create(llvm::Instruction::And, lane, llvm::ConstantInt::get(bitsType, nElts - 1),
                                            "first_on_lane", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
    } else {
        llvm::Value *noneOn = new llvm::ICmpInst(ISPC_INSERTION_POINT_INSTRUCTION(insertBefore), llvm::CmpInst::ICMP_EQ,
                                                 lane, llvm::ConstantInt::get(bitsType, nElts), "none_on");
        lane = llvm::SelectInst::Create(noneOn, llvm::ConstantInt::get(bitsType, 0), lane, "first_on_lane",
                                        ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
    }
    llvm::Type *offsetType = vt->getElementType();
    lane = llvm::CastInst::CreateIntegerCast(lane, offsetType, false, "first_on_lane_cast",
                                             ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));

    llvm::Value *laneOffset =
        llvm::ExtractElementInst::Create(offsets, lane, "lane_offset", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
    llvm::Value *laneDelta =
        llvm::BinaryOperator::Create(llvm::Instruction::Mul, lane, llvm::ConstantInt::get(offsetType, stride),
                                     "lane_delta", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
    llvm::Value *firstOffset = llvm::BinaryOperator::Create(
        llvm::Instruction::Sub, laneOffset, laneDelta, "first_offset", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));

    return LLVMGEPInst(base, baseType, firstOffset, "ptr", insertBefore);
}

/** For negative stride access patterns (e.g., dst[size-1-i]), we need to compute
    the pointer from the last element of the offset vector (which has the lowest address).
 */
static llvm::Value *lComputeCommonPointerForNegativeStride(llvm::Value *base, llvm::Type *baseType,
                                                           llvm::Value *offsets, llvm::Instruction *insertBefore) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(offsets->getType());
    Assert(vt != nullptr);
    int lastIdx = vt->getNumElements() - 1;

    llvm::Value *lastOffset = llvm::ExtractElementInst::Create(offsets, LLVMInt32(lastIdx), "last_offset",
                                                               ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));

    return LLVMGEPInst(base, baseType, lastOffset, "ptr_backward", insertBefore);
}

/** Create a reversed vector using shuffle. For a vector {a,b,c,d,e,f,g,h},
    returns {h,g,f,e,d,c,b,a}. This is used to transform backward memory
    access patterns into contiguous accesses.
 */
static llvm::Instruction *lReverseVector(llvm::Value *v, llvm::Instruction *insertBefore) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    Assert(vt != nullptr);
    int numElems = vt->getNumElements();

    // Create reverse shuffle mask: {n-1, n-2, ..., 1, 0}
    llvm::SmallVector<int, ISPC_MAX_NVEC> reverseMask;
    for (int i = numElems - 1; i >= 0; --i) {
        reverseMask.push_back(i);
    }

    return new llvm::ShuffleVectorInst(v, llvm::PoisonValue::get(vt), reverseMask, "reversed",
                                       ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
}

/** The scale of a gather or scatter as a vector of vecType, emitted before
    insertBefore if it isn't a constant: a direct call of a pseudo gather or
    scatter may pass a scale that is known only at run time. The i32 scale is
    signed in every based form, as the lowerings sign extend it (lOffsetAddress
    in ReplacePseudoMemoryOps.cpp). */
static llvm::Value *lGetOffsetScaleVec(llvm::Value *offsetScale, llvm::Type *vecType, llvm::Instruction *insertBefore) {
    Assert(vecType == LLVMTypes::Int64VectorType || vecType == LLVMTypes::Int32VectorType);
    llvm::IRBuilder<> builder(insertBefore);
    llvm::FixedVectorType *vt = llvm::cast<llvm::FixedVectorType>(vecType);
    return builder.CreateVectorSplat(vt->getNumElements(),
                                     builder.CreateSExtOrTrunc(offsetScale, vt->getElementType(), "scale"));
}

static std::optional<MemoryPlan> lPlanLoadStoreWithOffsets(const MemoryAccess &access, llvm::Value *fullOffsets);

/** After earlier optimization passes have run, we are sometimes able to
    determine that gathers/scatters are actually accessing memory in a more
    regular fashion and then change the operation to something simpler and
    more efficient.  For example, if all of the lanes in a gather are
    reading from the same location, we can instead do a scalar load and
    broadcast.  This rule examines gathers and scatters and returns the plan
    of the simpler operation if there is one.

    @todo Currently, this only looks for all program instances going to the
    same location and all going to a linear sequence of locations in
    memory.  There are a number of other cases that might make sense to
    look for, including things that could be handled with a vector load +
    shuffle or things that could be handled with hybrids of e.g. 2 4-wide
    vector loads with AVX, etc.
*/
static std::optional<MemoryPlan> lPlanLoadStore(const MemoryAccess &access) {
    // Only a pseudo base-offset or factored gather/scatter is a candidate;
    // its operand layout follows from the callee, not from the target.
    if (!access.isPseudo() || (access.form() != MemoryOpForm::BaseOffsets && access.form() != MemoryOpForm::Factored) ||
        (access.kind() != MemoryOpKind::Gather && access.kind() != MemoryOpKind::Scatter)) {
        return std::nullopt;
    }
    llvm::CallInst *callInst = access.call;
    llvm::Value *mask = access.mask();
    if (GetMaskStatusFromValue(mask) == MaskStatus::all_off) {
        // No lane is on, so the access does nothing. A load or a store from
        // any lane would access memory that it doesn't.
        return MemoryPlan(PlanShape::Removed, "gs-to-load-store");
    }
    // The offsets at the width of the pointer, if the lowering extends them.
    llvm::Value *fullOffsets = lWideFullOffsets(access);
    if (fullOffsets == nullptr && access.form() == MemoryOpForm::Factored) {
        llvm::Value *varyingOffsets = access.offsets();
        llvm::Value *offsetScale = access.scale();
        llvm::Value *constOffsets = access.delta();

        // Compute the full offset vector: offsetScale * varyingOffsets + constOffsets
        llvm::Value *offsetScaleVec = lGetOffsetScaleVec(offsetScale, varyingOffsets->getType(), callInst);

        llvm::Value *scaledVarying =
            llvm::BinaryOperator::Create(llvm::Instruction::Mul, offsetScaleVec, varyingOffsets, "scaled_varying",
                                         ISPC_INSERTION_POINT_INSTRUCTION(callInst));
        fullOffsets = llvm::BinaryOperator::Create(llvm::Instruction::Add, scaledVarying, constOffsets,
                                                   "varying+const_offsets", ISPC_INSERTION_POINT_INSTRUCTION(callInst));
    } else if (fullOffsets == nullptr) {
        llvm::Value *offsetScale = access.scale();
        llvm::Value *offsets = access.offsets();

        // When offsetScale is 1, skip the multiplication to preserve linearity detection
        llvm::ConstantInt *offsetScaleInt = llvm::dyn_cast<llvm::ConstantInt>(offsetScale);
        if (offsetScaleInt != nullptr && offsetScaleInt->isOne()) {
            fullOffsets = offsets;
        } else {
            llvm::Value *offsetScaleVec = lGetOffsetScaleVec(offsetScale, offsets->getType(), callInst);
            fullOffsets = llvm::BinaryOperator::Create(llvm::Instruction::Mul, offsetScaleVec, offsets,
                                                       "scaled_offsets", ISPC_INSERTION_POINT_INSTRUCTION(callInst));
        }
    }

    std::optional<MemoryPlan> plan = lPlanLoadStoreWithOffsets(access, fullOffsets);
    if (!plan) {
        // The instructions that compute the offsets were made for the plan.
        llvm::RecursivelyDeleteTriviallyDeadInstructions(fullOffsets);
    }
    return plan;
}

/** The plan of lPlanLoadStore() for the access, given its full offsets. */
static std::optional<MemoryPlan> lPlanLoadStoreWithOffsets(const MemoryAccess &access, llvm::Value *fullOffsets) {
    llvm::CallInst *callInst = access.call;
    const bool isGather = access.kind() == MemoryOpKind::Gather;
    // The masked load/store of the same element type that replaces the call.
    auto maskedFunc = [&](MemoryOpKind kind, MemoryOpFlavor flavor) {
        MemoryOpKey key;
        key.kind = kind;
        key.form = MemoryOpForm::Pointer;
        key.element = access.element();
        key.flavor = flavor;
        return GetMemoryOpFunction(callInst->getModule(), key);
    };

    SourcePos pos;
    access.sourcePos(&pos);

    Debug(SourcePos(), "GSToLoadStore: %s.", fullOffsets->getName().str().c_str());

    // The plans of this rule: base plus the full offsets.
    auto makePlan = [&](PlanShape shape) {
        MemoryPlan plan(shape, "gs-to-load-store");
        plan.base = access.base();
        plan.offsets = fullOffsets;
        return plan;
    };
    if (LLVMVectorValuesAllEqual(fullOffsets)) {
        // If all the offsets are equal, then compute the single
        // pointer they all represent based on the first one of them
        // (arbitrarily).
        if (isGather) {
            // A gather with everyone going to the same location is
            // handled as a scalar load and broadcast across the lanes.
            MemoryPlan plan = makePlan(PlanShape::Broadcast);
            plan.pointer = lPlanPointer(access);
            if (plan.pointer == PlanPointer::FirstOnLane && g->target->isXeTarget()) {
                // lComputeCommonPointerFromFirstOnLane() bitcasts the mask
                // to an integer, which SPIR-V has no form of for a vector of
                // booleans.
                return std::nullopt;
            }
            // The gather reads nothing if no lane is on, and its address
            // may then be invalid.
            plan.guarded = !lSomeLaneIsOn(access.mask(), access.call);
            if (plan.guarded && g->target->isXeTarget()) {
                // The SPIR-V translator has no masked load of one lane.
                return std::nullopt;
            }
            return plan;
        } else {
            // A scatter with everyone going to the same location is
            // undefined or poison (if there's more than one program instance in
            // the gang).  Issue a warning.
            if (g->target->getVectorWidth() > 1) {
                Warning(pos, "Undefined behavior: all program instances are "
                             "writing to the same location!");
            }

            // We could do something similar to the gather case, where
            // we arbitrarily write one of the values, but we need to
            // a) check to be sure the mask isn't all off and b) pick
            // the value from an executing program instance in that
            // case.  We'll just let a bunch of the program instances
            // do redundant writes, since this isn't important to make
            // fast anyway...
            return std::nullopt;
        }
    } else {
        int step = access.elementBytes();

        // Check for positive stride (forward access pattern)
        if (step > 0 && LLVMVectorIsLinear(fullOffsets, step)) {
            // The lanes access consecutive elements.
            MemoryPlan plan = makePlan(isGather ? PlanShape::Load : PlanShape::Store);
            plan.pointer = lPlanPointer(access);
            if (plan.pointer == PlanPointer::FirstOnLane && g->target->isXeTarget()) {
                // As for a broadcast.
                return std::nullopt;
            }
            plan.stride = plan.pointer == PlanPointer::FirstOnLane ? step : 0;

            if (isGather) {
                bool doBlendLoad = false;
#ifdef ISPC_XE_ENABLED
                doBlendLoad = g->target->isXeTarget() && g->opt.enableXeUnsafeMaskedLoad;
#endif
                plan.function =
                    maskedFunc(MemoryOpKind::MaskedLoad, doBlendLoad ? MemoryOpFlavor::Blend : MemoryOpFlavor::Lowered);
            } else {
                plan.function = maskedFunc(MemoryOpKind::MaskedStore, MemoryOpFlavor::Pseudo);
            }
            if (plan.function == nullptr) {
                // Not declared in this module (hand-written IR).
                return std::nullopt;
            }
            return plan;
        }

        // Check for negative stride (backward access pattern like dst[size-1-i])
        // This transforms scatter to: reverse data + contiguous store
        // And gather to: contiguous load + reverse result
        if (step > 0 && LLVMVectorIsLinear(fullOffsets, -step)) {
            // Phase 1 safety check: Only optimize when mask is all-on to avoid
            // partial mask complexity. For partial masks, the base pointer
            // calculation becomes complex since we'd need to find the last
            // active lane dynamically.
            MaskStatus maskStatus = GetMaskStatusFromValue(access.mask());
            if (maskStatus != MaskStatus::all_on) {
                return std::nullopt; // The gather or scatter stays for other masks
            }

#ifdef ISPC_XE_ENABLED
            // Skip Xe targets until we verify shuffle support
            if (g->target->isXeTarget()) {
                return std::nullopt;
            }
#endif

            MemoryPlan plan = makePlan(isGather ? PlanShape::ReverseLoad : PlanShape::ReverseStore);
            plan.pointer = PlanPointer::LastLane;
            plan.function = isGather ? maskedFunc(MemoryOpKind::MaskedLoad, MemoryOpFlavor::Lowered)
                                     : maskedFunc(MemoryOpKind::MaskedStore, MemoryOpFlavor::Pseudo);
            if (plan.function == nullptr) {
                return std::nullopt; // not declared in this module (hand-written IR)
            }
            return plan;
        }

        return std::nullopt;
    }
}

/** Emits a Broadcast, Load, ReverseLoad, Store or ReverseStore plan of
    lPlanLoadStore() in place of the access. */
static llvm::Instruction *lEmitLoadStore(const MemoryAccess &access, const MemoryPlan &plan) {
    llvm::CallInst *callInst = access.call;
    // Pseudo gather/scatter base pointers are i8 pointers, e.g.
    // @__pseudo_gather_base_offsets32_i8(ptr, i32, <WIDTH x i32>, <WIDTH x MASK>)
    llvm::Type *baseType = LLVMTypes::Int8Type;
    llvm::Value *base = plan.base;
    llvm::Value *fullOffsets = plan.offsets;
    llvm::Value *mask = access.mask();

    SourcePos pos;
    access.sourcePos(&pos);

    auto pointer = [&]() {
        switch (plan.pointer) {
        case PlanPointer::Lane0:
            return lComputeCommonPointer(base, baseType, fullOffsets, callInst);
        case PlanPointer::FirstOnLane:
            return lComputeCommonPointerFromFirstOnLane(base, baseType, fullOffsets, mask, plan.stride, callInst);
        case PlanPointer::LastLane:
            return lComputeCommonPointerForNegativeStride(base, baseType, fullOffsets, callInst);
        }
        FATAL("Unexpected plan pointer");
        return static_cast<llvm::Value *>(nullptr);
    };

    auto callName = callInst->getName();
    switch (plan.shape) {
    case PlanShape::Broadcast: {
        Debug(pos, "Transformed gather to scalar load and broadcast!");
        llvm::Value *ptr = pointer();

        LLVMCopyMetadata(ptr, callInst);
        Assert(llvm::isa<llvm::PointerType>(ptr->getType()));
        llvm::Value *scalarValue = nullptr;
        if (plan.guarded) {
            // A masked load of one lane that is on if any lane of the mask
            // is, aligned as the load below: InstCombine makes it a load if
            // the pointer is known to be dereferenceable, and the backend
            // branches around it or uses a masked move. A lane is on if its
            // sign bit is set, as the checks of the mask that ISPC emits
            // test, so that LLVM folds the guard where such a check
            // dominates it.
            llvm::IRBuilder<> builder(callInst);
            llvm::Value *on = builder.CreateICmpSLT(mask, llvm::Constant::getNullValue(mask->getType()), "on");
            llvm::Value *anyOn = builder.CreateOrReduce(on);
            llvm::Type *oneLane = llvm::FixedVectorType::get(access.elementType(), 1);
            llvm::Value *loaded = builder.CreateMaskedLoad(
                oneLane, ptr, callInst->getModule()->getDataLayout().getABITypeAlign(access.elementType()),
                builder.CreateInsertElement(llvm::PoisonValue::get(llvm::FixedVectorType::get(builder.getInt1Ty(), 1)),
                                            anyOn, (uint64_t)0, "any_on"),
                nullptr, callName);
            scalarValue = builder.CreateExtractElement(loaded, (uint64_t)0, callName);
        } else {
            scalarValue = new llvm::LoadInst(access.elementType(), ptr, callInst->getName(),
                                             ISPC_INSERTION_POINT_INSTRUCTION(callInst));
        }

        // Generate the following sequence:
        //   %name123 = insertelement <4 x i32> poison, i32 %val, i32 0
        //   %name124 = shufflevector <4 x i32> %name123, <4 x i32> poison,
        //                                              <4 x i32> zeroinitializer
        llvm::Value *undef1Value = llvm::PoisonValue::get(callInst->getType());
        llvm::Value *undef2Value = llvm::PoisonValue::get(callInst->getType());
        llvm::Value *insertVec = llvm::InsertElementInst::Create(undef1Value, scalarValue, LLVMInt32(0), callName,
                                                                 ISPC_INSERTION_POINT_INSTRUCTION(callInst));
        llvm::FixedVectorType *FVT = llvm::dyn_cast<llvm::FixedVectorType>(callInst->getType());
        if (!FVT) {
            Error(pos, "Unable to cast return type of \"%s\" to FixedVectorType", callName.str().c_str());
            return nullptr;
        }
        llvm::Value *zeroMask =
            llvm::ConstantVector::getSplat(llvm::ElementCount::get(FVT->getNumElements(), false),
                                           llvm::Constant::getNullValue(llvm::Type::getInt32Ty(*g->ctx)));
        llvm::Instruction *shufInst = new llvm::ShuffleVectorInst(insertVec, undef2Value, zeroMask, callName);

        LLVMCopyMetadata(shufInst, callInst);
        llvm::ReplaceInstWithInst(callInst, shufInst);
        return shufInst;
    }
    case PlanShape::Load: {
        llvm::Value *ptr = pointer();
        LLVMCopyMetadata(ptr, callInst);
        Debug(pos, "Transformed gather to unaligned vector load!");
        llvm::Instruction *newCall =
            LLVMCallInst(plan.function, ptr, mask, llvm::Twine(ptr->getName()) + "_masked_load");
        LLVMCopyMetadata(newCall, callInst);
        llvm::ReplaceInstWithInst(callInst, newCall);
        return newCall;
    }
    case PlanShape::Store: {
        Debug(pos, "Transformed scatter to unaligned vector store!");
        llvm::Value *ptr = pointer();
        llvm::Instruction *newCall = LLVMCallInst(plan.function, ptr, access.value(), mask, "");
        LLVMCopyMetadata(newCall, callInst);
        llvm::ReplaceInstWithInst(callInst, newCall);
        return newCall;
    }
    case PlanShape::ReverseLoad: {
        // For backward gather: load from lowest address, then reverse
        llvm::Value *ptr = pointer();
        LLVMCopyMetadata(ptr, callInst);
        Debug(pos, "Transformed backward gather to load + reverse!");

        llvm::Instruction *newCall =
            LLVMCallInst(plan.function, ptr, mask, llvm::Twine(ptr->getName()) + "_masked_load");
        newCall->insertBefore(ISPC_INSERTION_POINT_INSTRUCTION(callInst));
        LLVMCopyMetadata(newCall, callInst);

        // Reverse the loaded vector to restore correct lane order.
        // Insert after newCall, replace uses, then erase callInst.
        llvm::Instruction *reversed = lReverseVector(newCall, callInst);
        LLVMCopyMetadata(reversed, callInst);
        callInst->replaceAllUsesWith(reversed);
        callInst->eraseFromParent();
        return reversed;
    }
    case PlanShape::ReverseStore: {
        // For backward scatter: reverse data, then store to lowest address
        Debug(pos, "Transformed backward scatter to reverse + store!");

        llvm::Value *ptr = pointer();
        LLVMCopyMetadata(ptr, callInst);

        // Reverse the data vector before storing
        llvm::Value *reversedData = lReverseVector(access.value(), callInst);
        LLVMCopyMetadata(reversedData, callInst);

        llvm::Instruction *newCall = LLVMCallInst(plan.function, ptr, reversedData, mask, "");
        LLVMCopyMetadata(newCall, callInst);
        llvm::ReplaceInstWithInst(callInst, newCall);
        return newCall;
    }
    case PlanShape::BasedForm:
    case PlanShape::Unmasked:
    case PlanShape::Removed:
        break;
    }
    FATAL("Unexpected plan shape in lEmitLoadStore()");
    return nullptr;
}

///////////////////////////////////////////////////////////////////////////
// MaskedStoreOptPass

/** Masked stores are generally more complex than regular stores; for
    example, they require multiple instructions to simulate under SSE.
    This rule detects cases where masked stores can be replaced
    with regular stores or removed entirely, for the cases of an 'all on'
    mask and an 'all off' mask, respectively.
*/
static std::optional<MemoryPlan> lPlanMaskedStore(const MemoryAccess &access) {
    // A masked store of any flavor; it is assumed aligned to its element.
    if (access.kind() != MemoryOpKind::MaskedStore) {
        return std::nullopt;
    }
    // The legacy mask status chooses values for undef lanes; it is kept here
    // to preserve the existing codegen (MemoryAccess::maskStatus() reports
    // only proven statuses).
    MaskStatus maskStatus = GetMaskStatusFromValue(access.mask());
    if (maskStatus == MaskStatus::all_off) {
        // Zero mask - no-op, so remove the store completely.  (This
        // may in turn lead to being able to optimize out instructions
        // that compute the rvalue...)
        return MemoryPlan(PlanShape::Removed, "masked-store");
    } else if (maskStatus == MaskStatus::all_on) {
        // The mask is all on, so turn this into a regular store
        MemoryPlan plan(PlanShape::Unmasked, "masked-store");
        plan.base = access.base();
        plan.align = g->opt.forceAlignedMemory ? g->target->getNativeVectorAlignment() : access.naturalAlignment();
        return plan;
#ifdef ISPC_XE_ENABLED
    } else {
        if (g->target->isXeTarget() && GetAddressSpace(access.base()) == AddressSpace::ispc_global) {
            // In this case we use masked_store which on Xe target causes scatter usage.
            // Get the source position from the metadata attached to the call
            // instruction so that we can issue PerformanceWarning()s below.
            SourcePos pos;
            bool gotPosition = LLVMGetSourcePosFromMetadata(access.call, &pos);
            if (gotPosition) {
                PerformanceWarning(pos, "Scatter required to store value.");
            }
        }
#endif
    }
    return std::nullopt;
}

/** A masked load with the mask all on is a regular load, and with the mask
    all off it has no result. */
static std::optional<MemoryPlan> lPlanMaskedLoad(const MemoryAccess &access) {
    // A masked load of any flavor; it is assumed aligned to its element.
    if (access.kind() != MemoryOpKind::MaskedLoad) {
        return std::nullopt;
    }
    MaskStatus maskStatus = GetMaskStatusFromValue(access.mask());
    if (maskStatus == MaskStatus::all_off) {
        // Zero mask - no-op, so replace the load with a poison value
        return MemoryPlan(PlanShape::Removed, "masked-load");
    } else if (maskStatus == MaskStatus::all_on) {
        // The mask is all on, so turn this into a regular load
        MemoryPlan plan(PlanShape::Unmasked, "masked-load");
        plan.base = access.base();
        plan.align = g->opt.forceAlignedMemory ? g->target->getNativeVectorAlignment() : access.naturalAlignment();
        return plan;
    }
    return std::nullopt;
}

/** The vector of pointers that value is the lossless ptrtoint of, or nullptr:
    of a ptrtoint, of a splat of the ptrtoint of a pointer (inserted before
    insertBefore), or of a constant vector of ptrtoints. The frontend stores
    varying pointers as integers through the masked stores of integers but
    loads them as pointers; a plain store of the pointers lets the loads of
    them be forwarded. */
static llvm::Value *lPointersOfPtrToInt(llvm::Value *value, const llvm::DataLayout &DL,
                                        llvm::Instruction *insertBefore) {
    auto lossless = [&](llvm::Value *ptrs) {
        return ptrs->getType()->isPtrOrPtrVectorTy() &&
               DL.getTypeSizeInBits(ptrs->getType()) == DL.getTypeSizeInBits(value->getType());
    };
    if (llvm::Operator::getOpcode(value) == llvm::Instruction::PtrToInt) {
        llvm::Value *ptrs = llvm::cast<llvm::Operator>(value)->getOperand(0);
        return lossless(ptrs) ? ptrs : nullptr;
    }
    // InstructionSimplify moves the ptrtoint of a splat into it.
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(value->getType());
    llvm::Value *scalar = vt != nullptr && !llvm::isa<llvm::Constant>(value) ? llvm::getSplatValue(value) : nullptr;
    if (scalar != nullptr && llvm::Operator::getOpcode(scalar) == llvm::Instruction::PtrToInt) {
        llvm::Value *ptr = llvm::cast<llvm::Operator>(scalar)->getOperand(0);
        if (!ptr->getType()->isPointerTy() || DL.getTypeSizeInBits(ptr->getType()) != vt->getScalarSizeInBits()) {
            return nullptr;
        }
        llvm::IRBuilder<> builder(insertBefore);
        return builder.CreateVectorSplat(vt->getNumElements(), ptr, value->getName() + "_ptrs");
    }
    llvm::ConstantVector *cv = llvm::dyn_cast<llvm::ConstantVector>(value);
    if (cv == nullptr) {
        return nullptr;
    }
    llvm::SmallVector<llvm::Constant *, ISPC_MAX_NVEC> ptrs;
    for (llvm::Value *op : cv->operands()) {
        llvm::ConstantExpr *ce = llvm::dyn_cast<llvm::ConstantExpr>(op);
        if (ce == nullptr || ce->getOpcode() != llvm::Instruction::PtrToInt ||
            (!ptrs.empty() && ce->getOperand(0)->getType() != ptrs[0]->getType())) {
            return nullptr;
        }
        ptrs.push_back(ce->getOperand(0));
    }
    llvm::Constant *vec = llvm::ConstantVector::get(ptrs);
    return lossless(vec) ? vec : nullptr;
}

/** Emits an Unmasked or Removed plan of a masked load or store, or a Removed
    plan of a gather or scatter. iter points to the call. */
static llvm::Value *lEmitUnmasked(const MemoryAccess &access, const MemoryPlan &plan, llvm::BasicBlock::iterator iter) {
    llvm::CallInst *callInst = access.call;
    Assert(access.kind() == MemoryOpKind::MaskedLoad || access.kind() == MemoryOpKind::MaskedStore ||
           (plan.shape == PlanShape::Removed &&
            (access.kind() == MemoryOpKind::Gather || access.kind() == MemoryOpKind::Scatter)));
    const bool isStore = access.kind() == MemoryOpKind::MaskedStore || access.kind() == MemoryOpKind::Scatter;
    if (plan.shape == PlanShape::Removed) {
        if (isStore) {
            callInst->eraseFromParent();
            // Return some fake poison value to signal that we did transformation.
            return llvm::PoisonValue::get(LLVMTypes::Int32Type);
        }
        llvm::Value *undef = llvm::PoisonValue::get(callInst->getType());
        ReplaceInstWithValueWrapper(iter, undef);
        return undef;
    }
    Assert(plan.shape == PlanShape::Unmasked);
    if (isStore) {
        llvm::Value *lvalue = new llvm::BitCastInst(plan.base, LLVMTypes::PtrType, "lvalue_to_ptr_type",
                                                    ISPC_INSERTION_POINT_INSTRUCTION(callInst));
        LLVMCopyMetadata(lvalue, callInst);
        llvm::Value *value = access.value();
        if (llvm::Value *ptrs = lPointersOfPtrToInt(value, callInst->getModule()->getDataLayout(), callInst)) {
            value = ptrs;
        }
        llvm::Instruction *store =
            new llvm::StoreInst(value, lvalue, false /* not volatile */, llvm::MaybeAlign(plan.align).valueOrOne());
        LLVMCopyMetadata(store, callInst);
        llvm::ReplaceInstWithInst(callInst, store);
        return store;
    }
    Assert(llvm::isa<llvm::PointerType>(plan.base->getType()));
    llvm::Instruction *load = new llvm::LoadInst(callInst->getType(), plan.base, callInst->getName(),
                                                 false /* not volatile */, llvm::MaybeAlign(plan.align).valueOrOne());
    LLVMCopyMetadata(load, callInst);
    llvm::ReplaceInstWithInst(callInst, load);
    return load;
}

/** The plan of the first of the rules below that has one for the access. */
static std::optional<MemoryPlan> lPlanAccess(const MemoryAccess &access) {
    if (std::optional<MemoryPlan> plan = lPlanBasedForm(access)) {
        return plan;
    }
    if (std::optional<MemoryPlan> plan = lPlanMoreConst(access)) {
        return plan;
    }
    if (std::optional<MemoryPlan> plan = lPlanLoadStore(access)) {
        return plan;
    }
    if (std::optional<MemoryPlan> plan = lPlanMaskedStore(access)) {
        return plan;
    }
    return lPlanMaskedLoad(access);
}

/** Rewrites the access as the plan says. iter points to the call. Returns
    the replacement, or nullptr if the plan couldn't be emitted. */
static llvm::Value *lEmitPlan(const MemoryAccess &access, const MemoryPlan &plan, llvm::BasicBlock::iterator iter) {
    switch (plan.shape) {
    case PlanShape::BasedForm:
        return lEmitBasedForm(access, plan);
    case PlanShape::Broadcast:
    case PlanShape::Load:
    case PlanShape::ReverseLoad:
    case PlanShape::Store:
    case PlanShape::ReverseStore:
        return lEmitLoadStore(access, plan);
    case PlanShape::Unmasked:
    case PlanShape::Removed:
        return lEmitUnmasked(access, plan, iter);
    }
    FATAL("Unexpected plan shape in lEmitPlan()");
    return nullptr;
}

bool ImproveMemoryOpsPass::improveMemoryOps(llvm::BasicBlock &bb, MemoryPlanDump *dump) {
    DEBUG_START_BB("ImproveMemoryOps");

    bool modifiedAny = false;

    // Iterate through all of the instructions in the basic block.
    // Note: we do modify instruction list during the traversal, so the iterator
    // is moved forward before the instruction is processed.
    for (llvm::BasicBlock::iterator iter = bb.begin(), e = bb.end(); iter != e;) {
        llvm::BasicBlock::iterator curIter = iter++;
        llvm::CallInst *callInst = llvm::dyn_cast<llvm::CallInst>(&*curIter);
        // The access's step in the dump.
        unsigned step = 0;

        while (callInst != nullptr) {
            // Decode the call once; every optimization below reads its
            // operands by role. Calls that are not memory operations, or
            // whose signature does not match their name, are left alone.
            std::optional<MemoryAccess> access = DecodeMemoryAccess(callInst);
            if (!access) {
                break;
            }
            llvm::Value *newValue = nullptr;

            std::optional<MemoryPlan> plan = lPlanAccess(*access);
            // In the bodies of the memory builtins, which are not code of the
            // program, only the rewrites are printed.
            if (dump != nullptr &&
                (plan || step > 0 || LookupMemoryOp(callInst->getFunction()->getName()) == nullptr)) {
                if (step == 0) {
                    dump->identify(callInst);
                }
                dump->print(llvm::errs(), *access, step++, plan);
            }
            if (plan) {
                if ((newValue = lEmitPlan(*access, *plan, curIter))) {
                    modifiedAny = true;
                }
            }

            // More than one of optimizations above may be applied subsequently
            // to a single call. If the returned value is another call instruction,
            // try again.
            callInst = llvm::dyn_cast_or_null<llvm::CallInst>(newValue);
            // After the an old call instruction is removed, "curIter" is invalid,
            // so we reestablish it be moving back from "iter", which looks one
            // instruction ahead.
            curIter = iter;
            curIter--;
        }
    }

    DEBUG_END_BB("ImproveMemoryOps");

    return modifiedAny;
}

llvm::PreservedAnalyses ImproveMemoryOpsPass::run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM) {
    llvm::TimeTraceScope FuncScope("ImproveMemoryOpsPass::run", F.getName());
    bool modifiedAny = false;

    std::optional<MemoryPlanDump> dump = StartMemoryPlanDump("ImproveMemoryOps", memoryPlanStage, memoryPlanIds);
    for (llvm::BasicBlock &BB : F) {
        modifiedAny |= improveMemoryOps(BB, dump ? &*dump : nullptr);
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
