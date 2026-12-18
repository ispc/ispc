/*
  Copyright (c) 2022-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "ReplacePseudoMemoryOps.h"
#include "MemoryOpRegistry.h"

#include <llvm/Analysis/AliasAnalysis.h>
#include <llvm/Analysis/CaptureTracking.h>
#include <llvm/Analysis/Loads.h>
#include <llvm/Analysis/MemoryLocation.h>
#include <llvm/Analysis/SimplifyQuery.h>
#include <llvm/Analysis/TargetTransformInfo.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Analysis/VectorUtils.h>
#include <llvm/IR/AttributeMask.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/PatternMatch.h>

namespace ispc {

using namespace llvm::PatternMatch;

/** Helper function to return a FixedVectorType if the type (after unwrapping arrays)
    is a vector, or nullptr otherwise.
*/
static llvm::FixedVectorType *lExtractVectorType(llvm::Type *type) {
    // First unwrap arrays
    llvm::ArrayType *at = nullptr;
    while ((at = llvm::dyn_cast<llvm::ArrayType>(type))) {
        type = at->getElementType();
    }

    // Return the type if it's a FixedVectorType, nullptr otherwise
    return llvm::dyn_cast<llvm::FixedVectorType>(type);
}

/** Helper function to recursively analyze struct field access at a given offset.
    Returns the FixedVectorType if found, or nullptr otherwise.
*/
static llvm::FixedVectorType *lCheckStructFieldAtOffset(llvm::StructType *st, uint64_t targetOffset,
                                                        const llvm::DataLayout &DL) {
    const llvm::StructLayout *SL = DL.getStructLayout(st);
    uint64_t structSize = SL->getSizeInBytes().getFixedValue();

    // Check bounds
    if (targetOffset >= structSize) {
        return nullptr;
    }

    // Find containing field
    unsigned fieldIndex = SL->getElementContainingOffset(targetOffset);
    if (fieldIndex >= st->getNumElements()) {
        return nullptr;
    }

    llvm::Type *fieldType = st->getElementType(fieldIndex);

    // If this field is a nested struct, recurse
    if (llvm::StructType *nestedSt = llvm::dyn_cast<llvm::StructType>(fieldType)) {
        uint64_t fieldOffset = SL->getElementOffset(fieldIndex).getFixedValue();
        uint64_t offsetWithinField = targetOffset - fieldOffset;
        return lCheckStructFieldAtOffset(nestedSt, offsetWithinField, DL);
    }

    // Leaf field - extract vector type
    return lExtractVectorType(fieldType);
}

/** This routine attempts to find the target vector type for blend operations
    on the given pointer. Returns the FixedVectorType if the pointer points to
    stack-allocated memory suitable for blending, or nullptr otherwise.
    It's conservative and may return nullptr for memory that could actually
    support blending. The basic strategy is to traverse through the operands
    and analyze the underlying allocated type.
*/
static llvm::FixedVectorType *lGetUnderlyingVectorType(llvm::Value *lvalue) {
    // Handle bitcast by recursing to operand
    if (llvm::BitCastInst *bc = llvm::dyn_cast<llvm::BitCastInst>(lvalue)) {
        return lGetUnderlyingVectorType(bc->getOperand(0));
    }

    // Handle direct alloca access
    if (llvm::AllocaInst *ai = llvm::dyn_cast<llvm::AllocaInst>(lvalue)) {
        llvm::Type *allocatedType = ai->getAllocatedType();

        if (llvm::StructType *st = llvm::dyn_cast<llvm::StructType>(allocatedType)) {
            llvm::Module *M = ai->getModule();
            const llvm::DataLayout &DL = M->getDataLayout();
            return lCheckStructFieldAtOffset(st, 0, DL);
        } else {
            // For non-struct types, use the existing logic
            return lExtractVectorType(allocatedType);
        }
    }

    // Handle GEP instruction
    if (llvm::GetElementPtrInst *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(lvalue)) {
        // Must have constant indices for analysis
        if (!gep->hasAllConstantIndices()) {
            return lGetUnderlyingVectorType(gep->getOperand(0));
        }

        // Must be based on a struct alloca
        llvm::Value *basePtr = gep->getOperand(0);
        llvm::AllocaInst *ai = llvm::dyn_cast<llvm::AllocaInst>(basePtr);
        if (!ai) {
            return lGetUnderlyingVectorType(basePtr);
        }

        llvm::StructType *st = llvm::dyn_cast<llvm::StructType>(ai->getAllocatedType());
        if (!st) {
            return lGetUnderlyingVectorType(basePtr);
        }

        // Calculate offset and recursively analyze struct
        llvm::Module *M = ai->getModule();
        const llvm::DataLayout &DL = M->getDataLayout();
        llvm::APInt offset(DL.getIndexSizeInBits(gep->getPointerAddressSpace()), 0);

        if (!gep->accumulateConstantOffset(DL, offset)) {
            return nullptr;
        }

        uint64_t targetOffset = offset.getZExtValue();
        return lCheckStructFieldAtOffset(st, targetOffset, DL);
    }

    return nullptr;
}

static bool lReplacePseudoMaskedStore(llvm::CallInst *callInst) {
    const MemoryOp *op = LookupMemoryOp(callInst->getCalledFunction()->getName());
    if (op == nullptr || op->kind() != MemoryOpKind::MaskedStore || op->flavor() != MemoryOpFlavor::Pseudo) {
        return false;
    }

    llvm::Value *lvalue = callInst->getArgOperand(0);
    llvm::Value *rvalue = callInst->getArgOperand(1);
    llvm::Value *mask = callInst->getArgOperand(2);

    // We need to choose between doing the load + blend + store trick,
    // or serializing the masked store. Even on targets with a native
    // masked store instruction, this is preferable since it lets us
    // keep values in registers rather than going out to the stack.
    bool doBlend = false;
    if (!g->opt.disableBlendedMaskedStores) {
        if (llvm::FixedVectorType *vt = lGetUnderlyingVectorType(lvalue)) {
            auto &DL = callInst->getModule()->getDataLayout();
            doBlend = DL.getTypeSizeInBits(vt) >= DL.getTypeSizeInBits(rvalue->getType());
        }
    }

    // Generate the call to the appropriate masked store function and
    // replace the __pseudo_* one with it.
    llvm::Module *M = callInst->getModule();
    MemoryOpKey lowered = op->key;
    lowered.flavor = doBlend ? MemoryOpFlavor::Blend : MemoryOpFlavor::Lowered;
    llvm::Function *fms = GetMemoryOpFunction(M, lowered);
    llvm::Instruction *inst = LLVMCallInst(fms, lvalue, rvalue, mask, "", callInst);
    LLVMCopyMetadata(inst, callInst);

    callInst->eraseFromParent();
    return true;
}

/** True if the builtin that the target has, or had, for this gather or
    scatter comes from builtins/generic.ispc: its addresses are the base plus
    the offsets added as integers, and it accesses the lanes with byte
    alignment. The other builtins (util.m4, util-xe.m4) use getelementptr and
    the alignment of the element. The lowering of the emulated gathers and
    lane-by-lane scatters builds the addresses and alignment of each one as
    the builtin it replaces did, so it changes only which lanes access memory:

        targets                  factored       base+offsets   factored
                                 gathers        gathers        scatters
        x86                      util.m4        generic.ispc;  util.m4
                                                util.m4 with
                                                gathers
        NEON                     util.m4        generic.ispc   generic.ispc
        WebAssembly              util.m4        generic.ispc   util.m4
        Xe                       util-xe.m4     the target     util-xe.m4
        generic, RISC-V, VSX     generic.ispc   generic.ispc   generic.ispc

    The scatters and masked stores that the x86 targets store lane by lane
    (lIsPerLaneStore()) came from util.m4. */
static bool lHasGenericIspcBuiltin(const MemoryOp *op) {
    ISPCTarget target = g->target->getISPCTarget();
    bool x86 = ISPCTargetIsX86(target);
    if (op->kind() == MemoryOpKind::Scatter && op->form() == MemoryOpForm::Factored) {
        return !x86 && !ISPCTargetIsWasm(target) && !ISPCTargetIsGen(target);
    }
    bool m4 = x86 || ISPCTargetIsNeon(target) || ISPCTargetIsWasm(target) || ISPCTargetIsGen(target);
    if (op->form() == MemoryOpForm::Factored) {
        return !m4;
    }
    if (op->form() == MemoryOpForm::BaseOffsets) {
        Assert(op->kind() == MemoryOpKind::Gather);
        return !ISPCTargetIsGen(target) && !(x86 && g->target->hasGather());
    }
    return false;
}

/** The signed range of the lanes of v, an integer or vector of them, at its
    own width: from its known bits, narrowed through the constants, splats,
    extensions, additions, subtractions, multiplications and left shifts that
    compute it. Known bits alone lose the bound of a sign extension of a value
    that may be negative, as of an int16 stride. */
static llvm::ConstantRange lSignedRange(llvm::Value *v, const llvm::DataLayout &DL, unsigned depth) {
    llvm::ConstantRange r = llvm::ConstantRange::fromKnownBits(llvm::computeKnownBits(v, DL), true);
    if (depth >= 6) {
        return r;
    }
    llvm::ConstantRange exact = r;
    llvm::Value *splat = llvm::getSplatValue(v);
    llvm::Value *a = nullptr, *b = nullptr;
    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
        llvm::ConstantRange lanes = llvm::ConstantRange::getEmpty(r.getBitWidth());
        unsigned n = llvm::isa<llvm::FixedVectorType>(c->getType())
                         ? llvm::cast<llvm::FixedVectorType>(c->getType())->getNumElements()
                         : 1;
        for (unsigned i = 0; i < n; ++i) {
            llvm::ConstantInt *lane = llvm::dyn_cast_or_null<llvm::ConstantInt>(n == 1 ? c : c->getAggregateElement(i));
            if (lane == nullptr) {
                return r;
            }
            lanes = lanes.unionWith(llvm::ConstantRange(lane->getValue()), llvm::ConstantRange::Signed);
        }
        exact = lanes;
    } else if (splat != nullptr) {
        exact = lSignedRange(splat, DL, depth + 1);
    } else if (match(v, m_SExt(m_Value(a)))) {
        exact = lSignedRange(a, DL, depth + 1).signExtend(r.getBitWidth());
    } else if (match(v, m_ZExt(m_Value(a)))) {
        exact = lSignedRange(a, DL, depth + 1).zeroExtend(r.getBitWidth());
    } else if (match(v, m_Add(m_Value(a), m_Value(b)))) {
        exact = lSignedRange(a, DL, depth + 1).add(lSignedRange(b, DL, depth + 1));
    } else if (match(v, m_Sub(m_Value(a), m_Value(b)))) {
        exact = lSignedRange(a, DL, depth + 1).sub(lSignedRange(b, DL, depth + 1));
    } else if (match(v, m_Mul(m_Value(a), m_Value(b)))) {
        exact = lSignedRange(a, DL, depth + 1).multiply(lSignedRange(b, DL, depth + 1));
    } else if (match(v, m_Shl(m_Value(a), m_Value(b)))) {
        exact = lSignedRange(a, DL, depth + 1).shl(lSignedRange(b, DL, depth + 1));
    }
    return r.intersectWith(exact, llvm::ConstantRange::Signed);
}

/** The signed range of v, a 32-bit integer or vector of them
    (lSignedRange()), sign extended to 64 bits. */
static llvm::ConstantRange lSignedRange64(llvm::Value *v, const llvm::DataLayout &DL) {
    return lSignedRange(v, DL, 0).signExtend(64);
}

/** True if the range of 64-bit values r holds only values of a signed i32. */
static bool lFitsInt32(const llvm::ConstantRange &r) {
    return r.getSignedMin().isSignedIntN(32) && r.getSignedMax().isSignedIntN(32);
}

/** Sets operand i of call to v. Drops the attributes of the call on the
    operand that constrain its value, which describe the value it replaces,
    and those that don't apply to the type of v; the ABI attributes, such as
    inreg, stay. */
static void lSetArgOperand(llvm::CallInst *call, unsigned i, llvm::Value *v) {
    static const llvm::Attribute::AttrKind valueAttrs[] = {llvm::Attribute::NoUndef,
                                                           llvm::Attribute::NonNull,
                                                           llvm::Attribute::Alignment,
                                                           llvm::Attribute::Dereferenceable,
                                                           llvm::Attribute::DereferenceableOrNull,
                                                           llvm::Attribute::Range,
                                                           llvm::Attribute::NoFPClass};
    llvm::AttributeMask drop = llvm::AttributeFuncs::typeIncompatible(v->getType(), call->getParamAttributes(i));
    for (llvm::Attribute::AttrKind kind : valueAttrs) {
        drop.addAttribute(kind);
    }
    call->setArgOperand(i, v);
    call->removeParamAttrs(i, drop);
}

/** For a factored scatter call with 32-bit offsets of a target whose builtin
    comes from builtins/generic.ispc (lHasGenericIspcBuiltin()): passes the
    offsets as offset * scale + delta, summed at 32 bits, with a scale of 1
    and no delta, where the ranges of the operands prove that neither the
    product nor the sum overflows. The builtin computes the address at 64
    bits, so that it doesn't wrap where the 32-bit sum would (#4025), and once
    its own code adds the delta to the base, the offsets and the delta can't
    be added at 32 bits after inlining. Summed first, the code generator can
    use 32-bit multiply-adds (NEON umlal) and extend the sum once, as the
    32-bit address computation did before #4025. */
static void lSumFactoredScatterOffsets(llvm::CallInst *call, const MemoryOp *op) {
    if (op->kind() != MemoryOpKind::Scatter || op->form() != MemoryOpForm::Factored || op->offsetBits() != 32 ||
        !lHasGenericIspcBuiltin(op)) {
        return;
    }
    const MemoryOpLayout &L = op->layout;
    llvm::Value *offset = call->getArgOperand(L.offsets);
    llvm::Value *scale = call->getArgOperand(L.scale);
    llvm::Value *delta = call->getArgOperand(L.delta);
    if (match(scale, m_One()) && match(delta, m_Zero())) {
        return;
    }
    const llvm::DataLayout &DL = call->getModule()->getDataLayout();
    llvm::ConstantRange products = lSignedRange64(offset, DL).multiply(lSignedRange64(scale, DL));
    if (!lFitsInt32(products) || !lFitsInt32(products.add(lSignedRange64(delta, DL)))) {
        return;
    }
    llvm::IRBuilder<> B(call);
    unsigned lanes = llvm::cast<llvm::FixedVectorType>(offset->getType())->getNumElements();
    llvm::Value *product = B.CreateMul(offset, B.CreateVectorSplat(lanes, scale), "", false, true);
    lSetArgOperand(call, L.offsets, B.CreateNSWAdd(product, delta, llvm::Twine(offset->getName()) + "_sum"));
    lSetArgOperand(call, L.scale, llvm::ConstantInt::get(scale->getType(), 1));
    lSetArgOperand(call, L.delta, llvm::Constant::getNullValue(delta->getType()));
}

static bool lReplacePseudoGS(llvm::CallInst *callInst) {
    const MemoryOp *op = LookupMemoryOp(callInst->getCalledFunction()->getName());
    if (op == nullptr || op->flavor() != MemoryOpFlavor::Pseudo ||
        (op->kind() != MemoryOpKind::Gather && op->kind() != MemoryOpKind::Scatter &&
         op->kind() != MemoryOpKind::Prefetch)) {
        return false;
    }
    const bool isGather = op->kind() == MemoryOpKind::Gather;
    const bool isPrefetch = op->kind() == MemoryOpKind::Prefetch;

    // The target builtin of the same form, or for a general gather/scatter
    // the generic one when the native instruction is disabled.
    MemoryOpKey lowered = op->key;
    lowered.flavor = MemoryOpFlavor::Lowered;
    if (op->form() == MemoryOpForm::General) {
        if ((isGather && g->target->hasGather() && g->opt.disableGathers) ||
            (op->kind() == MemoryOpKind::Scatter && g->target->hasScatter() && g->opt.disableScatters)) {
            lowered.flavor = MemoryOpFlavor::Generic;
        }
    }

    // Get the source position from the metadata attached to the call
    // instruction so that we can issue PerformanceWarning()s below.
    SourcePos pos;
    bool gotPosition = LLVMGetSourcePosFromMetadata(callInst, &pos);

    llvm::Module *M = callInst->getModule();
    // The general pseudo forms take a vector of pointers, their lowerings
    // integers: of the pointer width for gathers and scatters, of 64 bits
    // for prefetches.
    llvm::Value *ints = nullptr;
    if (op->form() == MemoryOpForm::General && op->offsetBits() == 0) {
        llvm::Value *ptrs = callInst->getArgOperand(op->layout.addresses);
        const llvm::DataLayout &DL = M->getDataLayout();
        unsigned bits = isPrefetch ? 64 : DL.getPointerSizeInBits(ptrs->getType()->getPointerAddressSpace());
        lowered.offsetBits = bits;
        llvm::Type *intType =
            llvm::FixedVectorType::get(llvm::IntegerType::get(M->getContext(), bits),
                                       llvm::cast<llvm::FixedVectorType>(ptrs->getType())->getNumElements());
        ints = new llvm::PtrToIntInst(ptrs, intType, llvm::Twine(ptrs->getName()) + "_ptr2int",
                                      ISPC_INSERTION_POINT_INSTRUCTION(callInst));
    }
    llvm::Function *target = GetMemoryOpFunction(M, lowered);
    Assert(target != nullptr);
    callInst->setCalledFunction(target);
    if (ints != nullptr) {
        lSetArgOperand(callInst, op->layout.addresses, ints);
    }
    lSumFactoredScatterOffsets(callInst, op);
    // Check for alloca and if not alloca - generate __gather and change arguments
    if (gotPosition && (g->target->getVectorWidth() > 1) && (g->opt.level > 0)) {
        if (isGather) {
            PerformanceWarning(pos, "Gather required to load value.");
        } else if (!isPrefetch) {
            PerformanceWarning(pos, "Scatter required to store value.");
        }
    }
    return true;
}

/** True for a gather of the base+offsets or factored form that the target
    defines no builtin for, so that this pass lowers it: to
    llvm.masked.gather or lane by lane, see lLowerEmulatedGathers(). It is a
    pseudo gather, or a direct call of the builtin, which core.isph declares
    for every target. */
static bool lIsEmulatedGather(llvm::Module *M, const MemoryOp *op) {
    if (op == nullptr || op->kind() != MemoryOpKind::Gather ||
        (op->flavor() != MemoryOpFlavor::Pseudo && op->flavor() != MemoryOpFlavor::Lowered) ||
        (op->form() != MemoryOpForm::Factored && op->form() != MemoryOpForm::BaseOffsets)) {
        return false;
    }
    MemoryOpKey lowered = op->key;
    lowered.flavor = MemoryOpFlavor::Lowered;
    llvm::Function *f = GetMemoryOpFunction(M, lowered);
    return f == nullptr || f->isDeclaration();
}

/** True for a pseudo store that the target lowers to a test and a store per
    lane. */
static bool lIsPerLaneStore(const MemoryOp *op, llvm::CallInst *call) {
    if (op == nullptr || op->flavor() != MemoryOpFlavor::Pseudo) {
        return false;
    }
    if (!ISPCTargetIsX86(g->target->getISPCTarget())) {
        return false;
    }
    if (op->kind() == MemoryOpKind::Scatter) {
        // Only the factored form: a target without scatters is given a
        // base+offsets scatter only by a direct call, and its builtin comes
        // from generic.ispc or from the target (avx2-i8x32, avx2-i16x16).
        return op->form() == MemoryOpForm::Factored && !g->target->hasScatter();
    }
    if (op->kind() != MemoryOpKind::MaskedStore) {
        return false;
    }
    // The masked stores of the target builtins that store lane by lane
    // (gen_masked_store in util.m4): all of them on SSE, which has no masked
    // store instruction, and on avx2-i8x32 and avx2-i16x16; those of 8- and
    // 16-bit elements on the other AVX and AVX2 targets, whose vmaskmov has
    // only 32- and 64-bit lanes. This only decides whether fusing pays off; a
    // wrong guess costs speed, not correctness.
    Target::ISA isa = g->target->getISA();
    bool sse = isa == Target::SSE2 || isa == Target::SSE41 || isa == Target::SSE42;
    bool avx = isa == Target::AVX || isa == Target::AVX2 || isa == Target::AVX2VNNI;
    unsigned eltBits = call->getArgOperand(op->layout.value)->getType()->getScalarSizeInBits();
    if (!sse && !(avx && (eltBits < 32 || g->target->getMaskBitCount() < 32))) {
        return false;
    }
    // A store to a local vector is lowered to a blend, see lReplacePseudoMaskedStore.
    if (!g->opt.disableBlendedMaskedStores && lGetUnderlyingVectorType(call->getArgOperand(op->layout.base))) {
        return false;
    }
    return true;
}

/** The alignment of the lane accesses of an emulated memory operation on
    elements of type elt, see lHasGenericIspcBuiltin(). */
static llvm::Align lLaneAlign(const llvm::DataLayout &DL, const MemoryOp *op, llvm::Type *elt) {
    return lHasGenericIspcBuiltin(op) ? llvm::Align(1) : DL.getABITypeAlign(elt);
}

/** v (an integer or a vector of integers) sign extended to 64 bits. A value
    known to be non-negative is extended with a zext nneg, so that the code
    generator can use the 32-bit register as it is. */
static llvm::Value *lExtendTo64(llvm::IRBuilder<> &B, llvm::Value *v, bool nonNegative) {
    llvm::Type *i64 = v->getType()->getWithNewBitWidth(64);
    if (!nonNegative || v->getType() == i64) {
        return B.CreateSExt(v, i64);
    }
    llvm::Value *z = B.CreateZExt(v, i64);
    if (llvm::Instruction *zi = llvm::dyn_cast<llvm::Instruction>(z)) {
        zi->setNonNeg(true);
    }
    return z;
}

/** The address base + offset * scale + delta of one lane of a gather or
    scatter, computed as the builtin it replaces did (lHasGenericIspcBuiltin()):
    the offset, the scale and the delta are sign extended to 64 bits and the
    offset is scaled after the extension, so the address doesn't wrap where
    the 32-bit product would. The builtins of util.m4 and util-xe.m4 add the
    offset and the delta to the base with getelementptr. Those of generic.ispc
    add them to the base as integers: the address is not based on the base,
    which ImproveMemoryOps may have recovered from integer arithmetic that
    reaches another object (#3983), so alias analysis doesn't take it as an
    access of the base. With vectors of offsets and deltas, it is the vector
    of the addresses of all lanes. */
static llvm::Value *lOffsetAddress(llvm::IRBuilder<> &B, llvm::CallInst *call, const MemoryOp *op, llvm::Value *offset,
                                   llvm::Value *delta, bool offsetNonNegative = false, bool deltaNonNegative = false) {
    const MemoryOpLayout &L = op->layout;
    llvm::Value *base = call->getArgOperand(L.base);
    llvm::Value *scale = call->getArgOperand(L.scale);
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(offset->getType());
    if (vt != nullptr) {
        scale = B.CreateVectorSplat(vt->getNumElements(), scale);
    }
    llvm::Type *offset64 = offset->getType()->getWithNewBitWidth(64);
    llvm::Value *offsetBytes = lExtendTo64(B, offset, offsetNonNegative);
    offsetBytes = B.CreateMul(offsetBytes, B.CreateSExt(scale, offset64));
    if (!lHasGenericIspcBuiltin(op)) {
        llvm::Value *ptr = B.CreateGEP(B.getInt8Ty(), base, offsetBytes);
        return delta == nullptr ? ptr : B.CreateGEP(B.getInt8Ty(), ptr, lExtendTo64(B, delta, deltaNonNegative));
    }
    if (delta != nullptr) {
        offsetBytes = B.CreateAdd(offsetBytes, lExtendTo64(B, delta, deltaNonNegative));
    }
    llvm::Value *address = B.CreatePtrToInt(base, B.getInt64Ty());
    llvm::Type *ptrType = base->getType();
    if (vt != nullptr) {
        address = B.CreateVectorSplat(vt->getNumElements(), address);
        ptrType = llvm::FixedVectorType::get(ptrType, vt->getNumElements());
    }
    return B.CreateIntToPtr(B.CreateAdd(address, offsetBytes), ptrType);
}

/** True if v is a vector constant whose elements are all non-negative
    integers. */
static bool lIsNonNegativeConstant(llvm::Value *v) {
    llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v);
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    if (c == nullptr || vt == nullptr) {
        return false;
    }
    for (unsigned lane = 0; lane < vt->getNumElements(); ++lane) {
        llvm::ConstantInt *e = llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getAggregateElement(lane));
        if (e == nullptr || e->isNegative()) {
            return false;
        }
    }
    return true;
}

/** The address of one lane of a gather or scatter, or of a masked store. */
static llvm::Value *lLaneAddress(llvm::IRBuilder<> &B, llvm::CallInst *call, const MemoryOp *op, llvm::Type *elt,
                                 unsigned lane) {
    const MemoryOpLayout &L = op->layout;
    llvm::Value *base = call->getArgOperand(L.base);
    if (op->form() == MemoryOpForm::Pointer) {
        // Not inbounds: the pointer may be before the object when the lanes
        // before the first lane that is on are off, as the builtin allows.
        return B.CreateConstGEP1_32(elt, base, lane);
    }
    // The operands are extracted in order, not as arguments of one call,
    // whose order of evaluation C++ leaves to the compiler.
    llvm::Value *offset = B.CreateExtractElement(call->getArgOperand(L.offsets), lane);
    llvm::Value *delta = L.delta < 0 ? nullptr : B.CreateExtractElement(call->getArgOperand(L.delta), lane);
    return lOffsetAddress(B, call, op, offset, delta);
}

/** The memory builtin a call instruction calls, or nullptr. */
static const MemoryOp *lMemoryOpOf(llvm::Instruction *inst) {
    llvm::CallInst *call = llvm::dyn_cast<llvm::CallInst>(inst);
    if (call == nullptr || call->getCalledFunction() == nullptr) {
        return nullptr;
    }
    return LookupMemoryOp(call->getCalledFunction()->getName());
}

/** True if ptr points into an alloca or a noalias argument whose address
    is never taken as an integer or stored. The address of a gather may
    come from integer arithmetic (ImproveMemoryOps recovers a base from it),
    so that alias analysis of its base doesn't bound the memory it reads;
    such an address can't reach this object. */
static bool lIsUncapturedObject(llvm::Value *ptr) {
    const llvm::Value *object = llvm::getUnderlyingObject(ptr);
    if (!llvm::isIdentifiedFunctionLocal(object)) {
        return false;
    }
#if ISPC_LLVM_VERSION >= ISPC_LLVM_21_0
    return !llvm::PointerMayBeCaptured(object, true);
#else
    return !llvm::PointerMayBeCaptured(object, true, true);
#endif
}

/** A masked emulated gather whose only use is the value of an emulated
    store with the same mask is lowered together with the store: each lane
    that is on loads its element and stores it,

        if (bit i of the mask) dst[i] = *address_i;

    so the lanes that are off load nothing. The loads move behind the stores
    of the earlier lanes and behind everything between the gather and the
    store, so none of those may write the memory the gather reads. */
static llvm::CallInst *lFindStoreToFuse(llvm::CallInst *gather, llvm::AAResults &AA) {
    const MemoryOp *gop = lMemoryOpOf(gather);
    if (!lIsEmulatedGather(gather->getModule(), gop)) {
        return nullptr;
    }
    llvm::Value *mask = gather->getArgOperand(gop->layout.mask);
    if (llvm::isa<llvm::Constant>(mask) || !gather->hasOneUse()) {
        return nullptr;
    }
    llvm::CallInst *store = llvm::dyn_cast<llvm::CallInst>(gather->user_back());
    if (store == nullptr || store->getParent() != gather->getParent()) {
        return nullptr;
    }
    const MemoryOp *sop = lMemoryOpOf(store);
    if (!lIsPerLaneStore(sop, store) || store->getArgOperand(sop->layout.value) != gather ||
        store->getArgOperand(sop->layout.mask) != mask) {
        return nullptr;
    }

    llvm::MemoryLocation src = llvm::MemoryLocation::getBeforeOrAfter(gather->getArgOperand(gop->layout.base));
    for (llvm::Instruction *inst = gather->getNextNode(); inst != nullptr; inst = inst->getNextNode()) {
        llvm::Value *written = nullptr;
        if (const MemoryOp *op = lMemoryOpOf(inst)) {
            if (op->kind() == MemoryOpKind::Gather || op->kind() == MemoryOpKind::MaskedLoad ||
                op->kind() == MemoryOpKind::Prefetch) {
                continue;
            }
            if (op->layout.base < 0) {
                return nullptr;
            }
            written = llvm::cast<llvm::CallInst>(inst)->getArgOperand(op->layout.base);
        } else if (llvm::StoreInst *si = llvm::dyn_cast<llvm::StoreInst>(inst)) {
            // The loads may not move behind an ordered store.
            if (!si->isSimple()) {
                return nullptr;
            }
            written = si->getPointerOperand();
        } else if (inst->mayWriteToMemory() || inst->mayThrow() || inst->isAtomic()) {
            return nullptr;
        }
        if (written != nullptr &&
            (!lIsUncapturedObject(written) || !AA.isNoAlias(src, llvm::MemoryLocation::getBeforeOrAfter(written)))) {
            return nullptr;
        }
        if (inst == store) {
            break;
        }
    }
    return store;
}

/** One i1 per lane of a mask. Every lane of a mask is 0 or ~0, as the
    compiler builds them; a lane is on when its sign bit is set, as movmsk
    tests it. (A direct call of a builtin with other mask values got results
    that differ by target from the builtins this replaces: their offset blends
    tested the low bit on some targets and the sign bit on others.) */
static llvm::Value *lLanesOn(llvm::IRBuilder<> &B, llvm::Value *mask) {
    if (mask->getType()->getScalarSizeInBits() == 1) {
        return mask;
    }
    return B.CreateICmpSLT(mask, llvm::Constant::getNullValue(mask->getType()), "lanes_on");
}

/** Lowers a gather and the store lFindStoreToFuse() found for it. */
static void lFuseGatherIntoStore(llvm::CallInst *gather, llvm::CallInst *store) {
    const MemoryOp *gop = lMemoryOpOf(gather);
    const MemoryOp *sop = lMemoryOpOf(store);
    llvm::Value *mask = gather->getArgOperand(gop->layout.mask);

    SourcePos pos;
    if (g->target->getVectorWidth() > 1 && g->opt.level > 0) {
        if (sop->kind() == MemoryOpKind::Scatter && LLVMGetSourcePosFromMetadata(store, &pos)) {
            PerformanceWarning(pos, "Scatter required to store value.");
        }
    }

    llvm::FixedVectorType *vt = llvm::cast<llvm::FixedVectorType>(gather->getType());
    llvm::Type *elt = vt->getElementType();
    llvm::IRBuilder<> B(store);
    // One bit per lane, as __movmsk gives.
    llvm::Value *bits = B.CreateZExt(B.CreateBitCast(lLanesOn(B, mask), B.getIntNTy(vt->getNumElements())),
                                     B.getInt64Ty(), "lane_bits");
    for (unsigned lane = 0; lane < vt->getNumElements(); ++lane) {
        B.SetInsertPoint(store);
        llvm::Value *bit = B.CreateAnd(bits, B.getInt64(1ull << lane));
        llvm::Value *laneOn = B.CreateICmpNE(bit, B.getInt64(0), "lane_on");
        llvm::Instruction *then = llvm::SplitBlockAndInsertIfThen(laneOn, store->getIterator(), false);
        llvm::IRBuilder<> LB(then);
        llvm::Value *value = LB.CreateAlignedLoad(elt, lLaneAddress(LB, gather, gop, elt, lane),
                                                  lLaneAlign(gather->getModule()->getDataLayout(), gop, elt));
        LB.CreateAlignedStore(value, lLaneAddress(LB, store, sop, elt, lane),
                              lLaneAlign(store->getModule()->getDataLayout(), sop, elt));
    }
    store->eraseFromParent();
    gather->eraseFromParent();
}

/** Loads every lane of an emulated gather with these offsets and deltas
    (deltas is nullptr for the base+offsets form). */
static llvm::Value *lLoadLanes(llvm::IRBuilder<> &B, llvm::CallInst *gather, const MemoryOp *gop, llvm::Value *offsets,
                               llvm::Value *deltas, bool offsetsNonNegative = false, bool deltasNonNegative = false) {
    llvm::FixedVectorType *vt = llvm::cast<llvm::FixedVectorType>(gather->getType());
    llvm::Align align = lLaneAlign(gather->getModule()->getDataLayout(), gop, vt->getElementType());
    llvm::Value *result = llvm::PoisonValue::get(vt);
    for (unsigned lane = 0; lane < vt->getNumElements(); ++lane) {
        llvm::Value *offset = B.CreateExtractElement(offsets, lane);
        llvm::Value *delta = deltas == nullptr ? nullptr : B.CreateExtractElement(deltas, lane);
        llvm::Value *address = lOffsetAddress(B, gather, gop, offset, delta, offsetsNonNegative, deltasNonNegative);
        result = B.CreateInsertElement(result, B.CreateAlignedLoad(vt->getElementType(), address, align), lane);
    }
    return result;
}

/** True if v is the bits of the lanes that are on of mask, as the
    frontend's test for a lane that is on computes them (after InstCombine):
    bitcast(mask < 0) or bitcast(mask) for an i1 mask, possibly extended. */
static bool lIsLaneBitsOf(llvm::Value *v, llvm::Value *mask) {
    llvm::Value *x = nullptr;
    if (match(v, m_ZExtOrSExt(m_Value(x)))) {
        v = x;
    }
    if (!match(v, m_BitCast(m_Value(x)))) {
        return false;
    }
    if (x == mask) {
        return mask->getType()->getScalarSizeInBits() == 1;
    }
    return match(x, m_SpecificICmp(llvm::ICmpInst::ICMP_SLT, m_Specific(mask), m_Zero()));
}

/** True if a branch that dominates inst has tested that a lane of mask is
    on. */
static bool lHasLaneOn(llvm::Value *mask, llvm::Instruction *inst, llvm::DominatorTree &DT) {
    llvm::DomTreeNode *node = DT.getNode(inst->getParent());
    for (; node != nullptr && node->getIDom() != nullptr; node = node->getIDom()) {
        llvm::BasicBlock *idom = node->getIDom()->getBlock();
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
        llvm::CondBrInst *br = llvm::dyn_cast<llvm::CondBrInst>(idom->getTerminator());
        if (br == nullptr) {
            continue;
        }
#else
        llvm::BranchInst *br = llvm::dyn_cast<llvm::BranchInst>(idom->getTerminator());
        if (br == nullptr || !br->isConditional()) {
            continue;
        }
#endif
        llvm::Value *bits = nullptr;
        llvm::CmpPredicate cmp;
        if (!match(br->getCondition(), m_ICmp(cmp, m_Value(bits), m_Zero())) || !lIsLaneBitsOf(bits, mask)) {
            continue;
        }
        llvm::BasicBlock *onSucc = nullptr;
        if (cmp == llvm::ICmpInst::ICMP_NE) {
            onSucc = br->getSuccessor(0);
        } else if (cmp == llvm::ICmpInst::ICMP_EQ) {
            onSucc = br->getSuccessor(1);
        } else {
            continue;
        }
        if (DT.dominates(llvm::BasicBlockEdge(idom, onSucc), inst->getParent())) {
            return true;
        }
    }
    return false;
}

/** Replaces the gather with the loads of lLoadLanes(), which run only when
    a lane is on. */
static void lReplaceWithGuardedLoads(llvm::CallInst *gather, const MemoryOp *gop, llvm::Value *bits,
                                     llvm::Value *offsets, llvm::Value *deltas, bool offsetsNonNegative,
                                     bool deltasNonNegative) {
    llvm::IRBuilder<> B(gather);
    llvm::Value *any = B.CreateICmpNE(bits, llvm::ConstantInt::get(bits->getType(), 0), "any_on");
    llvm::BasicBlock *head = gather->getParent();
    llvm::Instruction *then = llvm::SplitBlockAndInsertIfThen(any, gather->getIterator(), false);
    llvm::IRBuilder<> TB(then);
    llvm::Value *loaded = lLoadLanes(TB, gather, gop, offsets, deltas, offsetsNonNegative, deltasNonNegative);
    llvm::IRBuilder<> PB(gather);
    llvm::PHINode *result = PB.CreatePHI(gather->getType(), 2);
    result->addIncoming(llvm::PoisonValue::get(gather->getType()), head);
    result->addIncoming(loaded, then->getParent());
    gather->replaceAllUsesWith(result);
    gather->eraseFromParent();
}

/** A gather whose mask is a constant loads the lanes that are on. */
static bool lLowerConstantMaskGather(llvm::CallInst *gather) {
    const MemoryOp *gop = lMemoryOpOf(gather);
    const MemoryOpLayout &L = gop->layout;
    llvm::Constant *mask = llvm::dyn_cast<llvm::Constant>(gather->getArgOperand(L.mask));
    if (mask == nullptr) {
        return false;
    }
    llvm::FixedVectorType *vt = llvm::cast<llvm::FixedVectorType>(gather->getType());
    // A lane is on when its sign bit is set, as in lLanesOn().
    llvm::SmallVector<bool, 64> lanesOn;
    for (unsigned lane = 0; lane < vt->getNumElements(); ++lane) {
        llvm::ConstantInt *on = llvm::dyn_cast_or_null<llvm::ConstantInt>(mask->getAggregateElement(lane));
        if (on == nullptr) {
            return false;
        }
        lanesOn.push_back(on->isNegative());
    }
    llvm::IRBuilder<> B(gather);
    llvm::Type *elt = vt->getElementType();
    llvm::Align align = lLaneAlign(gather->getModule()->getDataLayout(), gop, elt);
    llvm::Value *result = llvm::PoisonValue::get(vt);
    for (unsigned lane = 0; lane < vt->getNumElements(); ++lane) {
        if (!lanesOn[lane]) {
            continue;
        }
        result = B.CreateInsertElement(result, B.CreateAlignedLoad(elt, lLaneAddress(B, gather, gop, elt, lane), align),
                                       lane);
    }
    gather->replaceAllUsesWith(result);
    gather->eraseFromParent();
    return true;
}

/** max(v, v shuffled) over log2(width) butterfly steps: every lane holds
    the maximum of all lanes. */
static llvm::Value *lButterflyMax(llvm::IRBuilder<> &B, llvm::Value *v) {
    unsigned width = llvm::cast<llvm::FixedVectorType>(v->getType())->getNumElements();
    for (unsigned step = width / 2; step >= 1; step /= 2) {
        llvm::SmallVector<int, 64> lanes;
        for (unsigned lane = 0; lane < width; ++lane) {
            lanes.push_back(int(lane ^ step));
        }
        v = B.CreateBinaryIntrinsic(llvm::Intrinsic::smax, v, B.CreateShuffleVector(v, lanes));
    }
    return v;
}

/** True if every lane of v has the same value: a constant splat, a
    broadcast shuffle, or an operation on such values. Poison is then in all
    lanes or none, so no lane that is off gets an address that the lanes that
    are on don't have. Not llvm::isSplatValue or LLVMVectorValuesAllEqual:
    they take a value with some poison lanes as equal in every lane. */
static bool lIsUniform(llvm::Value *v, unsigned depth = 0) {
    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
        return c->getSplatValue() != nullptr;
    }
    if (llvm::ShuffleVectorInst *sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(v)) {
        return llvm::all_of(sv->getShuffleMask(), [](int lane) { return lane == 0; });
    }
    if (depth >= 4) {
        return false;
    }
    if (llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        return lIsUniform(bop->getOperand(0), depth + 1) && lIsUniform(bop->getOperand(1), depth + 1);
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
        // Not a bitcast that splits or joins lanes.
        llvm::FixedVectorType *from = llvm::dyn_cast<llvm::FixedVectorType>(cast->getSrcTy());
        llvm::FixedVectorType *to = llvm::cast<llvm::FixedVectorType>(cast->getDestTy());
        return from != nullptr && from->getNumElements() == to->getNumElements() &&
               lIsUniform(cast->getOperand(0), depth + 1);
    }
    return false;
}

/** How the lanes that are off of a gather read the operands of a lane that
    is on: with pshufb, with vpermd, or with the index of the last lane that
    is on. */
enum class OnLaneKind { Pshufb, Permd, Index };

/** The selector of a mask, which names for every lane the lane whose
    operands it reads: itself if it is on, the last lane that is on
    otherwise. Every kind (pshufb, vpermd, lLastOn()) picks that same lane, so
    the offsets and the deltas of a lane that is off come from one lane that
    is on, even when they take different kinds, and its address is the
    address of that lane. Gathers with the same mask share the selector, and
    each of their operands costs one shuffle, as the blend with 0 of the
    builtins did. */
struct OnLaneSelector {
    OnLaneKind kind = OnLaneKind::Index;
    /** The mask as one i1 per lane, and as an integer of one bit per lane. */
    llvm::Value *on = nullptr;
    llvm::Value *bits = nullptr;
    unsigned width = 0;
    /** The control of pshufb or vpermd; nullptr for Index. */
    llvm::Value *control = nullptr;
    /** The number of the last lane that is on, made by lLastOn() when an
        operand first needs it. */
    llvm::Value *lastOn = nullptr;
};

/** The pshufb control of a mask of 4 lanes. The control of lane i reads the
    bytes 4i..4i+3; the controls grow with the lane, so their maximum over the
    lanes that are on (log2(4) shuffles and maxima, all in vector registers)
    is the control of a lane that is on. */
static llvm::Value *lPshufbControl(llvm::IRBuilder<> &B, llvm::Value *on) {
    llvm::SmallVector<llvm::Constant *, 4> controls;
    for (unsigned lane = 0; lane < 4; ++lane) {
        controls.push_back(B.getInt32(0x03020100u + 0x04040404u * lane));
    }
    llvm::Constant *own = llvm::ConstantVector::get(controls);
    llvm::Value *candidates = B.CreateSelect(on, own, llvm::Constant::getAllOnesValue(own->getType()));
    return B.CreateSelect(on, own, lButterflyMax(B, candidates));
}

/** The vpermd control of a mask of 8 lanes: the row of the mask bits in a
    table of 256 rows of 8 lane numbers. A lane that is off reads the highest
    bit of the row. */
static llvm::Value *lPermdControl(llvm::IRBuilder<> &B, llvm::Value *bits) {
    llvm::Module *M = B.GetInsertBlock()->getModule();
    llvm::Type *rowType = llvm::FixedVectorType::get(B.getInt8Ty(), 8);
    llvm::ArrayType *tt = llvm::ArrayType::get(rowType, 256);
    // The name has a dot, which no ISPC identifier has, so that a user global can't take the place of the table.
    llvm::GlobalVariable *table = M->getGlobalVariable("__gather_on_lane.permd8", true);
    if (table == nullptr) {
        llvm::SmallVector<llvm::Constant *, 256> rows;
        for (unsigned b = 0; b < 256; ++b) {
            llvm::SmallVector<uint8_t, 8> row;
            for (unsigned lane = 0; lane < 8; ++lane) {
                row.push_back(((b >> lane) & 1) || b == 0 ? lane : llvm::Log2_32(b));
            }
            rows.push_back(llvm::ConstantDataVector::get(B.getContext(), row));
        }
        table = new llvm::GlobalVariable(*M, tt, true, llvm::GlobalValue::PrivateLinkage,
                                         llvm::ConstantArray::get(tt, rows), "__gather_on_lane.permd8");
        table->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
        table->setAlignment(llvm::Align(8));
    }
    llvm::Value *row = B.CreateInBoundsGEP(tt, table, {B.getInt64(0), B.CreateZExt(bits, B.getInt64Ty())});
    return B.CreateZExt(B.CreateAlignedLoad(rowType, row, llvm::Align(8)),
                        llvm::FixedVectorType::get(B.getInt32Ty(), 8));
}

/** The selector of the mask whose lanes on are on, one i1 per lane, and
    bits, the same as an integer. */
static OnLaneSelector lOnLaneSelector(llvm::IRBuilder<> &B, llvm::Value *on, llvm::Value *bits) {
    OnLaneSelector sel;
    sel.on = on;
    sel.bits = bits;
    sel.width = llvm::cast<llvm::FixedVectorType>(on->getType())->getNumElements();
    Target::ISA isa = g->target->getISA();
    bool x86 = ISPCTargetIsX86(g->target->getISPCTarget());
    if (x86 && sel.width == 4 && isa >= Target::SSE41) {
        sel.kind = OnLaneKind::Pshufb;
        sel.control = lPshufbControl(B, on);
    } else if (x86 && sel.width == 8 && isa >= Target::AVX2) {
        sel.kind = OnLaneKind::Permd;
        sel.control = lPermdControl(B, bits);
    }
    // Otherwise the lanes that are off read the last lane that is on, see
    // lLastOn().
    return sel;
}

/** The number of the last lane that is on, (width - 1) - ctlz(bits), from
    the bits of the mask in a scalar register. When no lane is on it is out
    of range, and the lanes that are off get poison, which no load uses. */
static llvm::Value *lLastOn(llvm::IRBuilder<> &B, OnLaneSelector &sel) {
    if (sel.lastOn == nullptr) {
        llvm::Value *zeros = B.CreateBinaryIntrinsic(llvm::Intrinsic::ctlz, sel.bits, B.getFalse());
        sel.lastOn = B.CreateZExtOrTrunc(B.CreateSub(llvm::ConstantInt::get(sel.bits->getType(), sel.width - 1), zeros),
                                         B.getInt32Ty(), "last_on");
    }
    return sel.lastOn;
}

/** v with the lanes that are off replaced by the lane that sel names. */
static llvm::Value *lRedirectToOnLane(llvm::IRBuilder<> &B, OnLaneSelector &sel, llvm::Value *v) {
    if (lIsUniform(v)) {
        return v;
    }
    // u + x, u | x (u uniform) and the extensions of x work lane by lane, so
    // only x needs the redirect, at its own width: redirect(u + x) is
    // u + redirect(x), redirect(sext(x)) is sext(redirect(x)). The copy keeps
    // the flags (nsw, disjoint, nneg): each of its lanes computes what a lane
    // that is on of v computes.
    if (llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        int varying = -1;
        switch (inst->getOpcode()) {
        case llvm::Instruction::Add:
        case llvm::Instruction::Or:
            varying = lIsUniform(inst->getOperand(0)) ? 1 : lIsUniform(inst->getOperand(1)) ? 0 : -1;
            break;
        case llvm::Instruction::SExt:
        case llvm::Instruction::ZExt:
            varying = 0;
            break;
        default:
            break;
        }
        if (varying >= 0) {
            llvm::Value *x = lRedirectToOnLane(B, sel, inst->getOperand(varying));
            llvm::Instruction *copy = inst->clone();
            copy->setOperand(varying, x);
            return B.Insert(copy);
        }
    }
    llvm::FixedVectorType *vt = llvm::cast<llvm::FixedVectorType>(v->getType());
    bool dwords = vt->getScalarSizeInBits() == 32;
    if (sel.kind == OnLaneKind::Pshufb && dwords) {
        llvm::Type *bytes = llvm::FixedVectorType::get(B.getInt8Ty(), 16);
        return B.CreateBitCast(B.CreateIntrinsic(llvm::Intrinsic::x86_ssse3_pshuf_b_128, {},
                                                 {B.CreateBitCast(v, bytes), B.CreateBitCast(sel.control, bytes)}),
                               vt);
    }
    if (sel.kind == OnLaneKind::Permd && dwords) {
        return B.CreateIntrinsic(llvm::Intrinsic::x86_avx2_permd, {}, {v, sel.control});
    }
    llvm::Value *element = B.CreateExtractElement(v, lLastOn(B, sel));
    return B.CreateSelect(sel.on, v, B.CreateVectorSplat(sel.width, element));
}

/** v with the lanes that are off set to 0. */
static llvm::Value *lZeroLanesOff(llvm::IRBuilder<> &B, llvm::Value *on, llvm::Value *v) {
    llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v);
    if (c != nullptr && c->isNullValue()) {
        return v;
    }
    return B.CreateSelect(on, v, llvm::Constant::getNullValue(v->getType()));
}

/** Any other masked emulated gather: the lanes that are off load the
    address of a lane that is on, and nothing is loaded when no lane is on.
    True if it split the block. */
static bool lLowerGeneralGather(llvm::CallInst *gather, bool hasLaneOn, bool baseReadable) {
    const MemoryOp *gop = lMemoryOpOf(gather);
    const MemoryOpLayout &L = gop->layout;
    llvm::Value *mask = gather->getArgOperand(L.mask);
    unsigned width = llvm::cast<llvm::FixedVectorType>(mask->getType())->getNumElements();
    llvm::IRBuilder<> B(gather);
    llvm::Value *on = lLanesOn(B, mask);
    if (baseReadable) {
        // The lanes that are off load the base, which is known to be
        // readable: offset and delta 0.
        llvm::Value *offsets = lZeroLanesOff(B, on, gather->getArgOperand(L.offsets));
        llvm::Value *deltas = L.delta < 0 ? nullptr : lZeroLanesOff(B, on, gather->getArgOperand(L.delta));
        llvm::Value *loaded = lLoadLanes(B, gather, gop, offsets, deltas);
        gather->replaceAllUsesWith(loaded);
        gather->eraseFromParent();
        return false;
    }
    llvm::Value *bits = B.CreateBitCast(on, B.getIntNTy(width), "lane_bits");
    // Only the loads need the guard. The selector and the offsets are
    // computed before it, so that the gathers with the same mask share them.
    OnLaneSelector sel = lOnLaneSelector(B, on, bits);
    llvm::Value *offsets = lRedirectToOnLane(B, sel, gather->getArgOperand(L.offsets));
    llvm::Value *deltas = L.delta < 0 ? nullptr : lRedirectToOnLane(B, sel, gather->getArgOperand(L.delta));
    // The redirected lanes hold elements of the same vector, so a vector of
    // non-negative constants stays non-negative.
    bool offsetsNonNegative = lIsNonNegativeConstant(gather->getArgOperand(L.offsets));
    bool deltasNonNegative = L.delta >= 0 && lIsNonNegativeConstant(gather->getArgOperand(L.delta));
    if (hasLaneOn) {
        llvm::Value *loaded = lLoadLanes(B, gather, gop, offsets, deltas, offsetsNonNegative, deltasNonNegative);
        gather->replaceAllUsesWith(loaded);
        gather->eraseFromParent();
        return false;
    }
    lReplaceWithGuardedLoads(gather, gop, bits, offsets, deltas, offsetsNonNegative, deltasNonNegative);
    return true;
}

/** Warns that a gather is needed, as lReplacePseudoGS() does. */
static void lGatherWarning(llvm::CallInst *gather) {
    SourcePos pos;
    if (g->opt.level > 0 && g->target->getVectorWidth() > 1 && LLVMGetSourcePosFromMetadata(gather, &pos)) {
        PerformanceWarning(pos, "Gather required to load value.");
    }
}

/** True if LLVM has an instruction for llvm.masked.gather of the type of
    this gather: the condition under which ScalarizeMaskedMemIntrin keeps
    the intrinsic instead of loading lane by lane (RISC-V V: vluxei). Not
    with --opt=disable-gathers. */
static bool lHasMaskedGather(llvm::CallInst *gather, const llvm::TargetTransformInfo &TTI) {
    if (g->opt.disableGathers) {
        return false;
    }
    llvm::FixedVectorType *vt = llvm::cast<llvm::FixedVectorType>(gather->getType());
    llvm::Align align = lLaneAlign(gather->getModule()->getDataLayout(), lMemoryOpOf(gather), vt->getElementType());
    return TTI.isLegalMaskedGather(vt, align) && !TTI.forceScalarizeMaskedGather(vt, align);
}

/** Lowers a gather that the target defines no builtin for to
    llvm.masked.gather, which loads nothing for the lanes that are off. The
    lanes load with the alignment of lLaneAlign(). */
static void lLowerToMaskedGather(llvm::CallInst *gather) {
    const MemoryOp *gop = lMemoryOpOf(gather);
    const MemoryOpLayout &L = gop->layout;
    llvm::FixedVectorType *vt = llvm::cast<llvm::FixedVectorType>(gather->getType());
    llvm::IRBuilder<> B(gather);
    llvm::Value *addresses = lOffsetAddress(B, gather, gop, gather->getArgOperand(L.offsets),
                                            L.delta < 0 ? nullptr : gather->getArgOperand(L.delta));
    llvm::Align align = lLaneAlign(gather->getModule()->getDataLayout(), gop, vt->getElementType());
    llvm::Value *loaded = B.CreateMaskedGather(vt, addresses, align, lLanesOn(B, gather->getArgOperand(L.mask)));
    gather->replaceAllUsesWith(loaded);
    gather->eraseFromParent();
}

/** Lowers the gathers that the target defines no builtin for: to
    llvm.masked.gather where LLVM has an instruction for it
    (lHasMaskedGather()), otherwise as emulated gathers. Every lane of an
    emulated gather that is on loads its address. A
    lane that is off loads an address that a lane that is on loads, or the
    base when it is known to be readable, or nothing; so the gather reads
    only memory that the lanes that are on read or that is known to be
    readable. True if it lowered a gather; splitBlocks is set if it split a
    block. */
static bool lLowerEmulatedGathers(llvm::Function &F, llvm::FunctionAnalysisManager &FAM, bool &splitBlocks) {
    const llvm::TargetTransformInfo &TTI = FAM.getResult<llvm::TargetIRAnalysis>(F);
    std::vector<llvm::CallInst *> masked;
    std::vector<llvm::CallInst *> gathers;
    for (llvm::BasicBlock &bb : F) {
        for (llvm::Instruction &inst : bb) {
            if (lIsEmulatedGather(F.getParent(), lMemoryOpOf(&inst))) {
                llvm::CallInst *gather = llvm::cast<llvm::CallInst>(&inst);
                if (lHasMaskedGather(gather, TTI)) {
                    masked.push_back(gather);
                } else {
                    gathers.push_back(gather);
                }
            }
        }
    }
    for (llvm::CallInst *gather : masked) {
        lGatherWarning(gather);
        lLowerToMaskedGather(gather);
    }
    if (gathers.empty()) {
        return !masked.empty();
    }
    // Find the stores before any gather is lowered: the fused form splits
    // the block, and the checks are about the code as written.
    const bool optimize = g->opt.level > 0;
    std::vector<llvm::CallInst *> stores(gathers.size(), nullptr);
    std::vector<bool> hasLaneOn(gathers.size(), false);
    // The base is known to be readable (an alloca, a global, a dereferenceable
    // argument): the lanes that are off may load it, as the builtins did.
    std::vector<bool> baseReadable(gathers.size(), false);
    if (optimize) {
        llvm::AAResults &AA = FAM.getResult<llvm::AAManager>(F);
        llvm::DominatorTree &DT = FAM.getResult<llvm::DominatorTreeAnalysis>(F);
        const llvm::DataLayout &DL = F.getDataLayout();
        for (size_t i = 0; i < gathers.size(); ++i) {
            llvm::CallInst *gather = gathers[i];
            const MemoryOp *gop = lMemoryOpOf(gather);
            const MemoryOpLayout &L = gop->layout;
            stores[i] = lFindStoreToFuse(gather, AA);
            hasLaneOn[i] = lHasLaneOn(gather->getArgOperand(L.mask), gather, DT);
            llvm::Type *elt = llvm::cast<llvm::FixedVectorType>(gather->getType())->getElementType();
            llvm::Align align = lLaneAlign(DL, gop, elt);
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
            llvm::SimplifyQuery Q(DL, &DT, nullptr, gather);
            baseReadable[i] = llvm::isDereferenceableAndAlignedPointer(gather->getArgOperand(L.base), elt, align, Q);
#else
            baseReadable[i] = llvm::isDereferenceableAndAlignedPointer(gather->getArgOperand(L.base), elt, align, DL,
                                                                       gather, nullptr, &DT);
#endif
        }
    }
    for (size_t i = 0; i < gathers.size(); ++i) {
        llvm::CallInst *gather = gathers[i];
        lGatherWarning(gather);
        if (stores[i] != nullptr) {
            lFuseGatherIntoStore(gather, stores[i]);
            splitBlocks = true;
        } else if (!lLowerConstantMaskGather(gather)) {
            splitBlocks |= lLowerGeneralGather(gather, hasLaneOn[i], baseReadable[i]);
        }
    }
    return true;
}

bool ReplacePseudoMemoryOpsPass::replacePseudoMemoryOps(llvm::BasicBlock &bb) {
    DEBUG_START_BB("ReplacePseudoMemoryOpsPass");

    bool modifiedAny = false;

    // Note: we do modify instruction list during the traversal, so the iterator
    // is moved forward before the instruction is processed.
    for (llvm::BasicBlock::iterator iter = bb.begin(), e = bb.end(); iter != e;) {
        llvm::CallInst *callInst = llvm::dyn_cast<llvm::CallInst>(&*(iter++));
        if (callInst == nullptr || callInst->getCalledFunction() == nullptr) {
            continue;
        }

        if (lReplacePseudoGS(callInst)) {
            modifiedAny = true;
        } else if (lReplacePseudoMaskedStore(callInst)) {
            modifiedAny = true;
        }
    }

    DEBUG_END_BB("ReplacePseudoMemoryOpsPass");

    return modifiedAny;
}

llvm::PreservedAnalyses ReplacePseudoMemoryOpsPass::run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM) {
    llvm::TimeTraceScope FuncScope("ReplacePseudoMemoryOpsPass::run", F.getName());
    bool splitBlocks = false;
    bool modifiedAny = lLowerEmulatedGathers(F, FAM, splitBlocks);
    for (llvm::BasicBlock &BB : F) {
        modifiedAny |= replacePseudoMemoryOps(BB);
    }
    if (splitBlocks) {
        return llvm::PreservedAnalyses::none();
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
