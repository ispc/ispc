/*
  Copyright (c) 2022-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "ImproveMemoryOps.h"
#include "MemoryAccess.h"
#include "MemoryPlan.h"

#include <llvm/ADT/DenseSet.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Analysis/VectorUtils.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/Support/KnownBits.h>

namespace ispc {

/** Returns true if the parts that lExtractConstantOffset() splits the vector
    expression in vec into can't wrap as unsigned values, i.e. each part and
    each partial sum is at most vec. This holds if every add, shl and mul it
    looks through is nuw. Only then can a zext be applied to the parts instead
    of to their sum.
 */
static bool lSplitIsNUW(llvm::Value *vec) {
    if (llvm::isa<llvm::Constant>(vec)) {
        return true;
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(vec)) {
        return cast->getOpcode() == llvm::Instruction::ZExt && lSplitIsNUW(cast->getOperand(0));
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(vec);
    if (bop == nullptr) {
        return true;
    }
    switch (bop->getOpcode()) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Shl:
    case llvm::Instruction::Mul:
        return bop->hasNoUnsignedWrap() && lSplitIsNUW(bop->getOperand(0)) && lSplitIsNUW(bop->getOperand(1));
    default:
        // A disjoint or never wraps; anything else is not split.
        return !IsOrEquivalentToAdd(bop) || (lSplitIsNUW(bop->getOperand(0)) && lSplitIsNUW(bop->getOperand(1)));
    }
}

// A single exact signed add can be split without regrouping its operands.
static llvm::Constant *lSplitSignedAdd(llvm::Value *value, llvm::Value *&variable) {
    if (auto *constant = llvm::dyn_cast<llvm::Constant>(value)) {
        variable = nullptr;
        return constant;
    }
    auto *op = llvm::dyn_cast<llvm::BinaryOperator>(value);
    if (!op || !(op->getOpcode() == llvm::Instruction::Add ? op->hasNoSignedWrap() : IsOrEquivalentToAdd(op))) {
        return nullptr;
    }
    for (unsigned i = 0; i < 2; ++i) {
        if (auto *constant = llvm::dyn_cast<llvm::Constant>(op->getOperand(i))) {
            variable = op->getOperand(1 - i);
            return constant;
        }
    }
    return nullptr;
}

// If every lane of (u + lanes) << k is defined and the shift is nsw,
// those narrow inputs all fit the reduced signed range. When its span is
// too small to hide a wrap of u + lanes, the scaled offsets differ exactly
// by the scaled lane constants, even if the unscaled add lost nsw.
using DefinedShifts = llvm::DenseSet<std::pair<llvm::Value *, llvm::Value *>>;

static bool lSplitScaledLanes(llvm::Value *value, llvm::Value *&constant, llvm::Value *&variable,
                              llvm::Instruction *before, DefinedShifts &definedShifts) {
    auto *shift = llvm::dyn_cast<llvm::BinaryOperator>(value);
    if (!shift || shift->getOpcode() != llvm::Instruction::Shl) {
        return false;
    }
    auto *amount = llvm::dyn_cast<llvm::Constant>(shift->getOperand(1));
    auto *splat = amount ? llvm::dyn_cast_or_null<llvm::ConstantInt>(amount->getSplatValue()) : nullptr;
    const unsigned bits = value->getType()->getScalarSizeInBits();
    if (!splat || splat->isZero() || splat->getValue().uge(bits - 1)) {
        return false;
    }
    const auto key = std::make_pair(shift->getOperand(0), shift->getOperand(1));
    if (!shift->hasNoSignedWrap() && !definedShifts.contains(key)) {
        return false;
    }
    auto *add = llvm::dyn_cast<llvm::BinaryOperator>(shift->getOperand(0));
    if (!add || (add->getOpcode() != llvm::Instruction::Add && !IsOrEquivalentToAdd(add))) {
        return false;
    }
    llvm::Value *uniform = add->getOperand(0);
    auto *lanes = llvm::dyn_cast<llvm::Constant>(add->getOperand(1));
    auto *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(uniform);
    if (!lanes || !shuffle || shuffle->getMaskValue(0) < 0 ||
        !llvm::all_of(shuffle->getShuffleMask(), [&](int lane) { return lane == shuffle->getMaskValue(0); })) {
        return false;
    }
    auto *first = llvm::dyn_cast_or_null<llvm::ConstantInt>(lanes->getAggregateElement(0u));
    const unsigned k = splat->getZExtValue();
    const bool disjoint = IsOrEquivalentToAdd(add);
    if (!first || (!disjoint && !first->isZero())) {
        return false;
    }
    for (unsigned i = 0, n = llvm::cast<llvm::FixedVectorType>(lanes->getType())->getNumElements(); i < n; ++i) {
        auto *lane = llvm::dyn_cast_or_null<llvm::ConstantInt>(lanes->getAggregateElement(i));
        if (!lane || !lane->getValue().isSignedIntN(bits - k) || (disjoint && lane->isNegative())) {
            return false;
        }
    }
    llvm::IRBuilder<> builder(before);
    constant = builder.CreateShl(lanes, amount);
    variable = builder.CreateShl(uniform, amount, "scaled_base", /*HasNUW=*/false, /*HasNSW=*/true);
    // An earlier all-on access in this block already required every lane
    // of this shift to be defined. Its partner can retain the same proof
    // even if InstCombine dropped nsw when forming a displacement with or.
    definedShifts.insert(key);
    return true;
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
static void lExtractConstantOffset(llvm::Value *vec, llvm::Value **constOffset, llvm::Value **variableOffset,
                                   llvm::Instruction *insertBefore, DefinedShifts *definedShifts = nullptr) {
    if (llvm::isa<llvm::ConstantVector>(vec) || llvm::isa<llvm::ConstantDataVector>(vec) ||
        llvm::isa<llvm::ConstantAggregateZero>(vec)) {
        *constOffset = vec;
        *variableOffset = nullptr;
        return;
    }

    llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(vec);
    if (cast != nullptr) {
        llvm::Instruction::CastOps opcode = cast->getOpcode();
        auto *operand = cast->getOperand(0);
        llvm::Value *co = nullptr, *vo = nullptr;
        if (opcode == llvm::Instruction::Trunc ||
            (opcode == llvm::Instruction::ZExt && !cast->hasNonNeg() && lSplitIsNUW(operand))) {
            lExtractConstantOffset(operand, &co, &vo, insertBefore);
        } else if (opcode == llvm::Instruction::SExt || (opcode == llvm::Instruction::ZExt && cast->hasNonNeg())) {
            opcode = llvm::Instruction::SExt;
            co = lSplitSignedAdd(operand, vo);
            if (!co && definedShifts) {
                lSplitScaledLanes(operand, co, vo, insertBefore, *definedShifts);
            } else if (vo && definedShifts && IsOrEquivalentToAdd(operand)) {
                llvm::Value *lanes = nullptr, *uniform = nullptr;
                if (lSplitScaledLanes(vo, lanes, uniform, insertBefore, *definedShifts)) {
                    llvm::IRBuilder<> builder(insertBefore);
                    *constOffset = builder.CreateAdd(builder.CreateSExt(co, cast->getType()),
                                                     builder.CreateSExt(lanes, cast->getType()));
                    *variableOffset = builder.CreateSExt(uniform, cast->getType());
                    return;
                }
            }
        }
        if (!co) {
            *constOffset = nullptr;
            *variableOffset = vec;
            return;
        }

        llvm::IRBuilder<> builder(insertBefore);
        *constOffset = builder.CreateCast(opcode, co, cast->getType());
        if (vo == nullptr) {
            *variableOffset = nullptr;
        } else {
            *variableOffset = builder.CreateCast(opcode, vo, cast->getType());
        }
        return;
    }

    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(vec);
    if (bop != nullptr) {
        llvm::Value *op0 = bop->getOperand(0);
        llvm::Value *op1 = bop->getOperand(1);
        llvm::Value *c0 = nullptr, *v0 = nullptr, *c1 = nullptr, *v1 = nullptr;

        if ((bop->getOpcode() == llvm::Instruction::Add) || IsOrEquivalentToAdd(bop)) {
            lExtractConstantOffset(op0, &c0, &v0, insertBefore, definedShifts);
            lExtractConstantOffset(op1, &c1, &v1, insertBefore, definedShifts);

            if (c0 == nullptr || llvm::isa<llvm::ConstantAggregateZero>(c0)) {
                *constOffset = c1;
            } else if (c1 == nullptr || llvm::isa<llvm::ConstantAggregateZero>(c1)) {
                *constOffset = c0;
            } else {
                *constOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Add, c0, c1, ((llvm::Twine("add_") + c0->getName()) + "_") + c1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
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
            lExtractConstantOffset(op0, &c0, &v0, insertBefore);
            lExtractConstantOffset(op1, &c1, &v1, insertBefore);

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
                // The original flags do not prove that the new shift fits.
                *variableOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Shl, v0, c1, ((llvm::Twine("shl_") + v0->getName()) + "_") + c1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            }
            return;
        } else if (bop->getOpcode() == llvm::Instruction::Mul) {
            lExtractConstantOffset(op0, &c0, &v0, insertBefore);
            lExtractConstantOffset(op1, &c1, &v1, insertBefore);

            // Given the product of constant and variable terms, we have:
            // (c0 + v0) * (c1 + v1) == (c0 c1) + (v0 c1 + c0 v1 + v0 v1)
            // Note that the first term is a constant and the last three are
            // variable.
            if (c0 != nullptr && c1 != nullptr) {
                *constOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Mul, c0, c1, ((llvm::Twine("mul_") + c0->getName()) + "_") + c1->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            } else {
                *constOffset = nullptr;
            }

            llvm::Value *va = nullptr, *vb = nullptr, *vc = nullptr;
            if (v0 != nullptr && c1 != nullptr) {
                va = llvm::BinaryOperator::Create(llvm::Instruction::Mul, v0, c1,
                                                  ((llvm::Twine("mul_") + v0->getName()) + "_") + c1->getName(),
                                                  ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            }
            if (c0 != nullptr && v1 != nullptr) {
                vb = llvm::BinaryOperator::Create(llvm::Instruction::Mul, c0, v1,
                                                  ((llvm::Twine("mul_") + c0->getName()) + "_") + v1->getName(),
                                                  ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            }
            if (v0 != nullptr && v1 != nullptr) {
                vc = llvm::BinaryOperator::Create(llvm::Instruction::Mul, v0, v1,
                                                  ((llvm::Twine("mul_") + v0->getName()) + "_") + v1->getName(),
                                                  ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            }

            llvm::Value *vab = nullptr;
            if (va != nullptr && vb != nullptr) {
                vab = llvm::BinaryOperator::Create(llvm::Instruction::Add, va, vb,
                                                   ((llvm::Twine("add_") + va->getName()) + "_") + vb->getName(),
                                                   ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            } else if (va != nullptr) {
                vab = va;
            } else {
                vab = vb;
            }

            if (vab != nullptr && vc != nullptr) {
                *variableOffset = llvm::BinaryOperator::Create(
                    llvm::Instruction::Add, vab, vc, ((llvm::Twine("add_") + vab->getName()) + "_") + vc->getName(),
                    ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
            } else if (vab != nullptr) {
                *variableOffset = vab;
            } else {
                *variableOffset = vc;
            }

            return;
        }
    }

    // Nothing matched, just return what we have as a variable component
    *constOffset = nullptr;
    *variableOffset = vec;
}

/* Returns true if the given value is a constant vector of integers with
   the same value in all of the elements.  (Returns the splatted value in
   *splat, if so). */
static bool lIsIntegerSplat(llvm::Value *v, int64_t *splat) {
    auto *cvec = llvm::dyn_cast<llvm::Constant>(v);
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

    *splat = ci->getSExtValue();
    return true;
}

static llvm::Value *lExtract248Scale(llvm::Value *splatOperand, int64_t splatValue, llvm::Value *otherOperand,
                                     llvm::Value **result) {
    if (splatValue == 2 || splatValue == 4 || splatValue == 8) {
        *result = otherOperand;
        return LLVMInt32(splatValue);
    }
    // Even if we don't have a common scale by exactly 2, 4, or 8, we'll
    // see if we can pull out that much of the scale anyway; this may in
    // turn allow other optimizations later.
    for (int scale = 8; scale >= 2; scale /= 2) {
        if (splatValue % scale == 0) {
            llvm::IRBuilder<> builder(llvm::cast<llvm::Instruction>(*result));
            auto *type = llvm::cast<llvm::FixedVectorType>(splatOperand->getType());
            auto *factor = llvm::ConstantInt::getSigned(type->getElementType(), splatValue / scale);
            *result = builder.CreateMul(otherOperand, llvm::ConstantVector::getSplat(type->getElementCount(), factor));
            return LLVMInt32(scale);
        }
    }
    return LLVMInt32(1);
}

// Look through a multiply or shift below an extension only with a no-wrap proof.
static llvm::Value *lExtractNoWrapScale(llvm::Value **vec, bool signedOffset) {
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(*vec);
    if (bop == nullptr) {
        return LLVMInt32(1);
    }
    const auto opcode = bop->getOpcode();
    if (opcode != llvm::Instruction::Shl && opcode != llvm::Instruction::Mul) {
        return LLVMInt32(1);
    }
    if (signedOffset ? !bop->hasNoSignedWrap() : !bop->hasNoUnsignedWrap()) {
        return LLVMInt32(1);
    }
    int64_t splat = 0;
    if (opcode == llvm::Instruction::Shl) {
        if (lIsIntegerSplat(bop->getOperand(1), &splat) && splat >= 1 && splat <= 3 &&
            (!signedOffset || splat < bop->getType()->getScalarSizeInBits() - 1)) {
            *vec = bop->getOperand(0);
            return LLVMInt32(1 << splat);
        }
    } else {
        for (int i = 0; i < 2; ++i) {
            if (lIsIntegerSplat(bop->getOperand(i), &splat) && (signedOffset || splat > 0)) {
                return lExtract248Scale(bop->getOperand(i), splat, bop->getOperand(1 - i), vec);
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
static llvm::Value *lExtractOffsetVector248Scale(llvm::Value **vec) {
    llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(*vec);
    if (cast != nullptr) {
        llvm::Value *castOp = cast->getOperand(0);
        llvm::Value *scale = LLVMInt32(1);
        if (auto *zext = llvm::dyn_cast<llvm::ZExtInst>(cast)) {
            scale = lExtractNoWrapScale(&castOp, zext->hasNonNeg());
        } else if (llvm::isa<llvm::SExtInst>(cast)) {
            scale = lExtractNoWrapScale(&castOp, /*signedOffset=*/true);
        } else if (llvm::isa<llvm::TruncInst>(cast)) {
            scale = lExtractOffsetVector248Scale(&castOp);
        }
        if (castOp == cast->getOperand(0)) {
            return scale;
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

    llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
    if ((bop->getOpcode() == llvm::Instruction::Add) || IsOrEquivalentToAdd(bop)) {
        if (llvm::isa<llvm::ConstantAggregateZero>(op0)) {
            *vec = op1;
            return lExtractOffsetVector248Scale(vec);
        } else if (llvm::isa<llvm::ConstantAggregateZero>(op1)) {
            *vec = op0;
            return lExtractOffsetVector248Scale(vec);
        } else {
            llvm::Value *s0 = lExtractOffsetVector248Scale(&op0);
            llvm::Value *s1 = lExtractOffsetVector248Scale(&op1);
            if (s0 == s1 && s0 != LLVMInt32(1)) {
                *vec = llvm::BinaryOperator::Create(llvm::Instruction::Add, op0, op1, "new_add",
                                                    ISPC_INSERTION_POINT_INSTRUCTION(bop));
                return s0;
            } else {
                return LLVMInt32(1);
            }
        }
    } else if (bop->getOpcode() == llvm::Instruction::Mul) {
        // Check each operand for being one of the scale factors we care about.
        int64_t splat = 0;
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

// Recovered offset sums start at zero. Look through the identity without
// rebuilding the rest of the tree or losing its flags.
static llvm::Value *lSkipZeroAdds(llvm::Value *value) {
    while (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(value)) {
        if (add->getOpcode() != llvm::Instruction::Add) {
            break;
        }
        if (llvm::isa<llvm::ConstantAggregateZero>(add->getOperand(0))) {
            value = add->getOperand(1);
        } else if (llvm::isa<llvm::ConstantAggregateZero>(add->getOperand(1))) {
            value = add->getOperand(0);
        } else {
            break;
        }
    }
    return value;
}

// Prove the complete offset fits, not just the leaves of its expression.
static llvm::Value *lNarrowOffset(llvm::Value *value, llvm::Instruction *before) {
    value = lSkipZeroAdds(value);
    auto *type = llvm::cast<llvm::FixedVectorType>(value->getType());
    unsigned bits = type->getScalarSizeInBits();
    if (bits == 32) {
        return value;
    }
    if (auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
        if (cast->getOperand(0)->getType()->getScalarType()->isIntegerTy(32) &&
            (llvm::isa<llvm::SExtInst>(cast) || (llvm::isa<llvm::ZExtInst>(cast) && cast->hasNonNeg()))) {
            return cast->getOperand(0);
        }
    }
    const auto &dl = before->getModule()->getDataLayout();
    if (llvm::ComputeNumSignBits(value, dl) < bits - 31) {
        return nullptr;
    }
    llvm::IRBuilder<> builder(before);
    return builder.CreateTrunc(value, llvm::FixedVectorType::get(LLVMTypes::Int32Type, type->getNumElements()));
}

static bool lCanNarrowBased(const MemoryOpKey &key, llvm::Value *scale, llvm::Value *delta) {
    auto arithmetic = GetBasedArithmetic(key);
    return arithmetic && (arithmetic->extendOperands || (llvm::cast<llvm::ConstantInt>(scale)->isOne() &&
                                                         (!delta || llvm::isa<llvm::ConstantAggregateZero>(delta))));
}

enum class LaneArithmetic { Modular, Signed, Unsigned };

static bool lLinearOffsets(llvm::Value *v, int stride, LaneArithmetic mode = LaneArithmetic::Modular,
                           unsigned depth = 0);

/** The based form of a general pseudo gather or scatter: a uniform base and
    offsets recovered from the addresses, with a scale of 2, 4 or 8 divided
    out of the offsets and, for the factored form, the constant part of the
    offsets moved to the delta. */
static std::optional<MemoryPlan> lPlanBasedForm(const MemoryAccess &access, DefinedShifts &definedShifts) {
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
    MemoryOpKey narrowed = replacement;
    narrowed.offsetBits = 32;
    llvm::Module *M = callInst->getModule();
    if (access.offsetBits() != M->getDataLayout().getPointerSizeInBits(0)) {
        // Narrow absolute addresses do not preserve the high bits of a
        // base-plus-offset calculation on a wider pointer target.
        return std::nullopt;
    }
    llvm::Function *gatherScatterFunc = GetMemoryOpFunction(M, replacement);
    if (gatherScatterFunc == nullptr || (g->opt.force32BitAddressing && GetMemoryOpFunction(M, narrowed) == nullptr)) {
        // The replacement function this conversion may select is not
        // declared in this module (the frontend always declares them; only
        // hand-written IR lacks them). Which of the two widths is used is
        // only known after the recipe is materialized, so both must be
        // present rather than mutating the IR and then giving up.
        return std::nullopt;
    }

    // Try to describe the array of pointers as a single base pointer and
    // an array of offsets. The query is read-only; the recipe is
    // materialized only once the conversion is accepted, so a general
    // gather/scatter with varying base pointers leaves the IR unchanged and
    // is left as is.
    std::optional<BaseOffsetsRecipe> recipe = RecoverBaseOffsets(access);
    if (!recipe) {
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
        llvm::Value *offsetScale = LLVMInt32(1);
        // Keep the original nowrap proof if it already describes a
        // contiguous store; extracting a scale can erase that proof.
        const bool contiguousStore = !isGather && lLinearOffsets(offsetVector, access.elementBytes());
        if (contiguousStore) {
            offsetVector = lSkipZeroAdds(offsetVector);
        } else {
            offsetScale = lExtractOffsetVector248Scale(&offsetVector);
        }

        // If we're doing 32-bit addressing on a 64-bit target, here we
        // will see if we can call one of the 32-bit variants of the pseudo
        // gather/scatter functions.
        if (g->opt.force32BitAddressing && lCanNarrowBased(narrowed, offsetScale, nullptr)) {
            if (auto *index = lNarrowOffset(offsetVector, callInst)) {
                offsetVector = index;
                gatherScatterFunc = GetMemoryOpFunction(M, narrowed);
            } else if (!contiguousStore && offsetScale == LLVMInt32(1) &&
                       offsetVector->getType()->getScalarSizeInBits() == 64) {
                const auto &dl = M->getDataLayout();
                unsigned shift = std::min(3u, llvm::computeKnownBits(offsetVector, dl).countMinTrailingZeros());
                if (shift && llvm::ComputeNumSignBits(offsetVector, dl) + shift >= 33 &&
                    lCanNarrowBased(narrowed, LLVMInt32(1 << shift), nullptr)) {
                    llvm::IRBuilder<> builder(callInst);
                    offsetVector =
                        builder.CreateTrunc(builder.CreateAShr(offsetVector, shift), LLVMTypes::Int32VectorType);
                    offsetScale = LLVMInt32(1 << shift);
                    gatherScatterFunc = GetMemoryOpFunction(M, narrowed);
                }
            }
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
        const auto target = g->target->getISPCTarget();
        const bool split = !ISPCTargetIsGeneric(target) && !ISPCTargetIsRiscV(target) && !ISPCTargetIsVSX(target);
        llvm::Value *constOffset = nullptr;
        llvm::Value *variableOffset = offsetVector;
        if (split) {
            lExtractConstantOffset(offsetVector, &constOffset, &variableOffset, callInst,
                                   access.maskStatus() == MaskStatus::all_on ? &definedShifts : nullptr);
        }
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
        llvm::Value *offsetScale = split ? lExtractOffsetVector248Scale(&variableOffset) : LLVMInt32(1);

        // If we're doing 32-bit addressing on a 64-bit target, here we
        // will see if we can call one of the 32-bit variants of the pseudo
        // gather/scatter functions.
        if (g->opt.force32BitAddressing && lCanNarrowBased(narrowed, offsetScale, constOffset)) {
            if (auto *index = lNarrowOffset(variableOffset, callInst)) {
                if (auto *delta = lNarrowOffset(constOffset, callInst)) {
                    variableOffset = index;
                    constOffset = delta;
                    gatherScatterFunc = GetMemoryOpFunction(M, narrowed);
                }
            }
        }

        plan.op = LookupMemoryOp(gatherScatterFunc->getName());
        plan.function = gatherScatterFunc;
        plan.scale = offsetScale;
        plan.offsets = variableOffset;
        plan.delta = constOffset;
    }
    return plan;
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
    llvm::CallInst *callInst = access.call;

    // Grab the old variable offset
    llvm::Value *origVariableOffset = access.offsets();

    // If it's zero, we're done.  Don't go and think that we're clever by
    // adding these zeros to the constant offsets.
    if (llvm::isa<llvm::ConstantAggregateZero>(origVariableOffset)) {
        return std::nullopt;
    }

    auto arithmetic = GetBasedArithmetic(access.op->key);
    auto *scale = llvm::dyn_cast<llvm::ConstantInt>(access.scale());
    if (!arithmetic || !scale) {
        return std::nullopt;
    }
    auto *type = llvm::cast<llvm::IntegerType>(origVariableOffset->getType()->getScalarType());
    const bool extends = access.offsetBits() == 32 && !g->target->is32Bit();
    if (!arithmetic->canReassociate) {
        // ISPC-defined builtins have signed nowrap intermediates at both widths.
        return std::nullopt;
    }
    llvm::Value *constant = nullptr, *variableOffset = nullptr;
    if (extends) {
        constant = lSplitSignedAdd(origVariableOffset, variableOffset);
        type = llvm::cast<llvm::IntegerType>(LLVMTypes::Int64Type);
    } else {
        lExtractConstantOffset(origVariableOffset, &constant, &variableOffset, callInst);
    }
    if (!constant || llvm::isa<llvm::ConstantAggregateZero>(constant)) {
        return std::nullopt;
    }
    auto *delta = MaterializeByteOffset(*arithmetic, constant, scale, access.delta(), type, callInst);
    if (extends) {
        delta = lNarrowOffset(delta, callInst);
        if (!delta) {
            return std::nullopt;
        }
    }
    if (!variableOffset) {
        variableOffset = llvm::Constant::getNullValue(origVariableOffset->getType());
    }

    // The same builtin, with the new offsets and delta.
    MemoryPlan plan(PlanShape::BasedForm, "more-const");
    plan.op = access.op;
    plan.function = callInst->getCalledFunction();
    plan.base = access.base();
    plan.scale = access.scale();
    plan.offsets = variableOffset;
    plan.delta = delta;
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

// A narrow modular sequence is not necessarily consecutive after extension.
static bool lLinearOffsets(llvm::Value *v, int stride, LaneArithmetic mode, unsigned depth) {
    if (depth == 12) {
        return false;
    }
    if (auto *constant = llvm::dyn_cast<llvm::Constant>(v)) {
        auto *type = llvm::cast<llvm::FixedVectorType>(v->getType());
        std::optional<llvm::APInt> previous;
        for (unsigned i = 0; i < type->getNumElements(); ++i) {
            auto *c = llvm::dyn_cast_or_null<llvm::ConstantInt>(constant->getAggregateElement(i));
            if (!c) {
                return false;
            }
            auto n = c->getValue();
            if (mode == LaneArithmetic::Signed) {
                n = n.sext(n.getBitWidth() + 1);
            } else if (mode == LaneArithmetic::Unsigned) {
                n = n.zext(n.getBitWidth() + 1);
            }
            if (previous && n - *previous != llvm::APInt(n.getBitWidth(), stride, true)) {
                return false;
            }
            previous = n;
        }
        return true;
    }
    if (auto *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
        auto *operand = cast->getOperand(0);
        if (llvm::isa<llvm::SExtInst>(cast) && mode != LaneArithmetic::Unsigned) {
            return lLinearOffsets(operand, stride, LaneArithmetic::Signed, depth + 1);
        }
        if (auto *zext = llvm::dyn_cast<llvm::ZExtInst>(cast)) {
            return lLinearOffsets(operand, stride, LaneArithmetic::Unsigned, depth + 1) ||
                   (zext->hasNonNeg() && lLinearOffsets(operand, stride, LaneArithmetic::Signed, depth + 1));
        }
        if (llvm::isa<llvm::TruncInst>(cast) && mode == LaneArithmetic::Modular) {
            return lLinearOffsets(operand, stride, mode, depth + 1);
        }
        return false;
    }
    auto *op = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (!op) {
        return false;
    }
    const auto opcode = op->getOpcode();
    auto *a = op->getOperand(0), *b = op->getOperand(1);
    const bool disjoint = IsOrEquivalentToAdd(op);
    if (!disjoint && mode != LaneArithmetic::Modular &&
        (!llvm::isa<llvm::OverflowingBinaryOperator>(op) ||
         (mode == LaneArithmetic::Signed ? !op->hasNoSignedWrap() : !op->hasNoUnsignedWrap()))) {
        return false;
    }
    if (opcode == llvm::Instruction::Add || opcode == llvm::Instruction::Sub || disjoint) {
        const int rhsStride = opcode == llvm::Instruction::Sub ? -stride : stride;
        return (LLVMVectorValuesAllEqual(a) && lLinearOffsets(b, rhsStride, mode, depth + 1)) ||
               (LLVMVectorValuesAllEqual(b) && lLinearOffsets(a, stride, mode, depth + 1));
    }
    int64_t scale = 0;
    if (opcode == llvm::Instruction::Mul) {
        if (lIsIntegerSplat(a, &scale)) {
            std::swap(a, b);
        } else if (!lIsIntegerSplat(b, &scale)) {
            return false;
        }
    } else if (opcode == llvm::Instruction::Shl) {
        int64_t shift = 0;
        if (!lIsIntegerSplat(b, &shift) || shift < 0 || shift >= 31 || shift >= op->getType()->getScalarSizeInBits()) {
            return false;
        }
        scale = int64_t{1} << shift;
        if (mode == LaneArithmetic::Signed && shift > 0) {
            // A defined nsw shift puts every participating input in the
            // reduced signed range. Two such inputs can only differ by
            // the small modular lane distance, not by that distance ± 2^N.
            auto *type = llvm::cast<llvm::FixedVectorType>(v->getType());
            if (stride % scale == 0 &&
                llvm::APInt(64, (stride / scale) * (static_cast<int64_t>(type->getNumElements()) - 1), true)
                    .isSignedIntN(type->getScalarSizeInBits() - 1)) {
                return lLinearOffsets(a, stride / scale, LaneArithmetic::Modular, depth + 1);
            }
        }
    }
    return scale > 0 && stride % scale == 0 && lLinearOffsets(a, stride / scale, mode, depth + 1);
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
    // cttz gives nElts if no lane is on.
    lane = llvm::BinaryOperator::Create(llvm::Instruction::And, lane, llvm::ConstantInt::get(bitsType, nElts - 1),
                                        "first_on_lane", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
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

static llvm::IntegerType *lAddressIndexType(const MemoryAccess &access) {
    const auto &dl = access.call->getModule()->getDataLayout();
    return llvm::cast<llvm::IntegerType>(dl.getIndexType(access.base()->getType()));
}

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

    auto maskStatus = access.maskStatus();
    if (maskStatus == MaskStatus::all_off) {
        return MemoryPlan(PlanShape::Removed, "all-off");
    }
    auto arithmetic = GetBasedArithmetic(access.op->key);
    auto *scale = llvm::dyn_cast<llvm::ConstantInt>(access.scale());
    if (!arithmetic || !scale) {
        return std::nullopt;
    }
    auto *fullOffsets = MaterializeByteOffset(*arithmetic, access.offsets(), scale, access.delta(),
                                              lAddressIndexType(access), callInst);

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
            if (maskStatus == MaskStatus::all_on) {
                return makePlan(PlanShape::Broadcast);
            }
            return std::nullopt;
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
        if (lLinearOffsets(fullOffsets, step)) {
            bool fromOnLane = maskStatus != MaskStatus::all_on;
            MemoryPlan plan = makePlan(isGather ? PlanShape::Load : PlanShape::Store);
            plan.pointer = fromOnLane ? PlanPointer::FirstOnLane : PlanPointer::Lane0;
            plan.stride = fromOnLane ? step : 0;

            if (fromOnLane && ISPCTargetIsGen(g->target->getISPCTarget())) {
                // Xe's masked load can read inactive lanes. Keep the gather
                // rather than turning it into a load with a larger footprint.
                return std::nullopt;
            }
            if (!fromOnLane) {
                plan.function = isGather ? maskedFunc(MemoryOpKind::MaskedLoad, MemoryOpFlavor::Lowered)
                                         : maskedFunc(MemoryOpKind::MaskedStore, MemoryOpFlavor::Pseudo);
            } else {
                auto *vec = llvm::FixedVectorType::get(access.elementType(), access.laneCount());
                auto intrinsic = isGather ? llvm::Intrinsic::masked_load : llvm::Intrinsic::masked_store;
                plan.function = llvm::Intrinsic::getOrInsertDeclaration(callInst->getModule(), intrinsic,
                                                                        {vec, access.base()->getType()});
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
        if (lLinearOffsets(fullOffsets, -step)) {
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

    auto exactMask = [&](llvm::IRBuilder<> &builder) {
        if (mask->getType()->getScalarType()->isIntegerTy(1)) {
            return mask;
        }
        return builder.CreateICmpSLT(mask, llvm::Constant::getNullValue(mask->getType()));
    };

    auto callName = callInst->getName();
    switch (plan.shape) {
    case PlanShape::Broadcast: {
        Debug(pos, "Transformed gather to scalar load and broadcast!");
        llvm::Value *ptr = pointer();

        LLVMCopyMetadata(ptr, callInst);
        Assert(llvm::isa<llvm::PointerType>(ptr->getType()));
        llvm::Value *scalarValue = new llvm::LoadInst(access.elementType(), ptr, callInst->getName(),
                                                      ISPC_INSERTION_POINT_INSTRUCTION(callInst));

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
        if (plan.function->getIntrinsicID() == llvm::Intrinsic::masked_load) {
            llvm::IRBuilder<> builder(callInst);
            auto *load =
                builder.CreateMaskedLoad(callInst->getType(), ptr, llvm::Align(access.naturalAlignment()),
                                         exactMask(builder), llvm::PoisonValue::get(callInst->getType()), callName);
            LLVMCopyMetadata(load, callInst);
            callInst->replaceAllUsesWith(load);
            callInst->eraseFromParent();
            return load;
        }
        llvm::Instruction *newCall =
            LLVMCallInst(plan.function, ptr, mask, llvm::Twine(ptr->getName()) + "_masked_load");
        LLVMCopyMetadata(newCall, callInst);
        llvm::ReplaceInstWithInst(callInst, newCall);
        return newCall;
    }
    case PlanShape::Store: {
        Debug(pos, "Transformed scatter to unaligned vector store!");
        llvm::Value *ptr = pointer();
        if (plan.function->getIntrinsicID() == llvm::Intrinsic::masked_store) {
            llvm::IRBuilder<> builder(callInst);
            auto *store = builder.CreateMaskedStore(access.value(), ptr, llvm::Align(access.naturalAlignment()),
                                                    exactMask(builder));
            LLVMCopyMetadata(store, callInst);
            callInst->eraseFromParent();
            return store;
        }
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

/** Emits an Unmasked or Removed plan of a masked load or store. iter points
    to the call. */
static llvm::Value *lEmitUnmasked(const MemoryAccess &access, const MemoryPlan &plan, llvm::BasicBlock::iterator iter) {
    llvm::CallInst *callInst = access.call;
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
        llvm::Instruction *store = new llvm::StoreInst(access.value(), lvalue, false /* not volatile */,
                                                       llvm::MaybeAlign(plan.align).valueOrOne());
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
static std::optional<MemoryPlan> lPlanAccess(const MemoryAccess &access, DefinedShifts &definedShifts) {
    if (std::optional<MemoryPlan> plan = lPlanBasedForm(access, definedShifts)) {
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
    DefinedShifts definedShifts;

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

            std::optional<MemoryPlan> plan = lPlanAccess(*access, definedShifts);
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
