/*
  Copyright (c) 2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "AddressDecoder.h"
#include "ispc.h"

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Comdat.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Operator.h>
#include <llvm/Target/TargetMachine.h>

namespace ispc {

namespace {

/** Whether a cast between the address spaces from and to keeps the bits of
    the pointer and the offsets under it are computed at the same index
    width, so that they are offsets of the result. Equal widths are not
    enough: only the target knows whether the cast is a no-op. */
bool lIsNoopAddrSpaceCast(unsigned from, unsigned to, const llvm::DataLayout &DL) {
    if (from == to) {
        return true;
    }
    if (DL.getIndexSizeInBits(from) != DL.getIndexSizeInBits(to)) {
        return false;
    }
    const llvm::TargetMachine *tm = g->target != nullptr ? g->target->GetTargetMachine() : nullptr;
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
    return tm != nullptr && tm->isNoopAddrSpaceCast(DL, from, to);
#else
    return tm != nullptr && tm->isNoopAddrSpaceCast(from, to);
#endif
}

/** At most how many steps lStripConstantOffsets() and lLaneValue() take. */
constexpr unsigned STRIP_BUDGET = 64;

/** The scalar in lane `lane` of the fixed vector v, read through
    insertelement chains and shuffles as llvm::findScalarElement() reads
    them, but within a step budget (unreachable IR can have a cycle). Poison
    for a lane that the IR leaves poison: a poison mask lane, an insert past
    the end or at an undef or poison position, a lane never inserted into a
    poison vector. nullptr when the lane isn't known; then exhausted is set
    if the walk ran out of steps before it could tell. */
llvm::Value *lLaneValue(llvm::Value *v, unsigned lane, bool &exhausted) {
    for (unsigned step = 0; step < STRIP_BUDGET; ++step) {
        llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
        if (vt == nullptr) {
            return nullptr;
        }
        if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
            return c->getAggregateElement(lane);
        }
        if (llvm::InsertElementInst *insert = llvm::dyn_cast<llvm::InsertElementInst>(v)) {
            if (llvm::isa<llvm::UndefValue>(insert->getOperand(2))) {
                // Every lane: the position may be past the end.
                return llvm::PoisonValue::get(vt->getElementType());
            }
            llvm::ConstantInt *index = llvm::dyn_cast<llvm::ConstantInt>(insert->getOperand(2));
            if (index == nullptr) {
                return nullptr;
            }
            if (index->getValue().uge(vt->getNumElements())) {
                return llvm::PoisonValue::get(vt->getElementType());
            }
            if (index->getZExtValue() == lane) {
                return insert->getOperand(1);
            }
            v = insert->getOperand(0);
            continue;
        }
        if (llvm::ShuffleVectorInst *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(v)) {
            int from = shuffle->getMaskValue(lane);
            if (from < 0) {
                return llvm::PoisonValue::get(vt->getElementType());
            }
            llvm::FixedVectorType *in = llvm::dyn_cast<llvm::FixedVectorType>(shuffle->getOperand(0)->getType());
            if (in == nullptr) {
                return nullptr;
            }
            unsigned width = in->getNumElements();
            v = shuffle->getOperand(static_cast<unsigned>(from) < width ? 0 : 1);
            lane = static_cast<unsigned>(from) % width;
            continue;
        }
        return nullptr;
    }
    exhausted = true;
    return nullptr;
}

/** What the IR states about the lanes of a value the decoder reads. */
struct LaneRead {
    /** The value is not decoded: a lane is undef or poison (v is undef or
        poison, a constant with an undef or poison lane, or a lane that
        lLaneValue() reads as one), or a lane walk ran out of steps, so it
        can't tell whether a lane is. */
    bool undecodable = false;
    /** The scalar that every lane is, or nullptr; v itself for a scalar. */
    llvm::Value *uniform = nullptr;
};

LaneRead lReadLanes(llvm::Value *v) {
    LaneRead read;
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    if (vt == nullptr) {
        read.undecodable = llvm::isa<llvm::UndefValue>(v);
        read.uniform = v;
        return read;
    }
    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
        read.undecodable = llvm::isa<llvm::UndefValue>(c) || c->containsUndefOrPoisonElement();
        read.uniform = read.undecodable ? nullptr : c->getSplatValue();
        return read;
    }
    // Every lane is read: one that is undefined counts even when another
    // lane isn't known.
    llvm::Value *first = nullptr;
    bool same = true;
    for (unsigned i = 0; i < vt->getNumElements(); ++i) {
        bool exhausted = false;
        llvm::Value *lane = lLaneValue(v, i, exhausted);
        if (exhausted || (lane != nullptr && llvm::isa<llvm::UndefValue>(lane))) {
            read.undecodable = true;
            return read;
        }
        if (lane == nullptr || (first != nullptr && lane != first)) {
            same = false;
        } else if (first == nullptr) {
            first = lane;
        }
    }
    read.uniform = same ? first : nullptr;
    return read;
}

/** v as an integer of bits bits: the value modulo 2^bits, as the GEP
    arithmetic at that index width computes it. */
llvm::APInt lIndexInt(unsigned bits, uint64_t v) { return llvm::APInt(64, v).zextOrTrunc(bits); }

/** The offset of the scalar GEP gep at the index width bits, when all its
    indices are constants: each step taken modulo 2^bits, as the GEP
    computes. (GEPOperator::accumulateConstantOffset() asserts on LLVM 23 for
    a struct field at 2^bits or more.) */
std::optional<llvm::APInt> lConstantGEPOffset(const llvm::GEPOperator *gep, const llvm::DataLayout &DL, unsigned bits) {
    llvm::APInt offset(bits, 0);
    for (llvm::gep_type_iterator it = llvm::gep_type_begin(gep), end = llvm::gep_type_end(gep); it != end; ++it) {
        llvm::ConstantInt *index = llvm::dyn_cast<llvm::ConstantInt>(it.getOperand());
        if (index == nullptr) {
            return std::nullopt;
        }
        if (llvm::StructType *st = it.getStructTypeOrNull()) {
            offset += lIndexInt(bits, DL.getStructLayout(st)->getElementOffset(index->getZExtValue()).getFixedValue());
            continue;
        }
        llvm::TypeSize stride = it.getSequentialElementStride(DL);
        if (stride.isScalable()) {
            return std::nullopt;
        }
        offset += index->getValue().sextOrTrunc(bits) * lIndexInt(bits, stride.getFixedValue());
    }
    return offset;
}

/** The value under the constant offsets of the scalar pointer v, and in
    offset (of the index width of v's address space) the sum of those
    offsets. The walk takes only steps that are exact at that width: GEPs
    with constant indices, bitcasts and address space casts that keep the
    bits of the pointer (lIsNoopAddrSpaceCast()). It stops at anything else
    (another cast, a call, an alias, an inttoptr), which is then the value
    the offsets are from. viaGEP is set if a GEP was taken. nullptr when the
    walk doesn't end within its budget (an unreachable GEP cycle). */
const llvm::Value *lStripConstantOffsets(const llvm::Value *v, const llvm::DataLayout &DL, llvm::APInt &offset,
                                         bool *viaGEP = nullptr) {
    for (unsigned step = 0; step < STRIP_BUDGET; ++step) {
        if (const llvm::GEPOperator *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
            if (DL.getIndexSizeInBits(gep->getPointerAddressSpace()) != offset.getBitWidth()) {
                return v;
            }
            std::optional<llvm::APInt> gepOffset = lConstantGEPOffset(gep, DL, offset.getBitWidth());
            if (!gepOffset) {
                return v;
            }
            offset += *gepOffset;
            if (viaGEP != nullptr) {
                *viaGEP = true;
            }
            v = gep->getPointerOperand();
            continue;
        }
        if (const llvm::Operator *op = llvm::dyn_cast<llvm::Operator>(v)) {
            const llvm::Value *from = op->getNumOperands() > 0 ? op->getOperand(0) : nullptr;
            if (op->getOpcode() == llvm::Instruction::BitCast && from->getType()->isPointerTy()) {
                v = from;
                continue;
            }
            if (op->getOpcode() == llvm::Instruction::AddrSpaceCast &&
                lIsNoopAddrSpaceCast(from->getType()->getPointerAddressSpace(), op->getType()->getPointerAddressSpace(),
                                     DL)) {
                v = from;
                continue;
            }
        }
        return v;
    }
    return nullptr;
}

/** Whether the size of the global variable gv is the size of its value type
    in the linked program: a definition that no other definition can
    replace, also not one of a COMDAT that the linker may take from another
    module, unless the COMDAT keeps every member (nodeduplicate) or gv is
    the leader of a COMDAT that requires the same size. */
bool lHasExactSize(const llvm::GlobalVariable *gv) {
    if (gv->isDeclaration() || gv->isInterposable() || gv->hasAppendingLinkage() || !gv->getValueType()->isSized() ||
        gv->getValueType()->isScalableTy()) {
        return false;
    }
    if (const llvm::Comdat *comdat = gv->getComdat()) {
        // A nodeduplicate COMDAT keeps every member as it is. exactmatch and
        // samesize constrain only the leader, the member named as the
        // COMDAT; another member comes with whatever leader the linker takes.
        llvm::Comdat::SelectionKind kind = comdat->getSelectionKind();
        if (kind == llvm::Comdat::NoDeduplicate) {
            return true;
        }
        return (kind == llvm::Comdat::ExactMatch || kind == llvm::Comdat::SameSize) &&
               gv->getName() == comdat->getName();
    }
    return true;
}

/** How many values one decode visits at most. Real addresses are a few
    dozen values; beyond the budget the address is unknown. */
constexpr int kDecodeBudget = 256;

/** One decode of a vector of pointers. */
struct Decoder {
    const llvm::DataLayout *DL;
    unsigned lanes;
    unsigned indexBits;
    int budget = kDecodeBudget;
    AddressDecode result;

    Decoder(const llvm::DataLayout &DL, unsigned lanes, unsigned indexBits)
        : DL(&DL), lanes(lanes), indexBits(indexBits) {
        result.indexBits = indexBits;
        result.laneOffsets.assign(lanes, llvm::APInt(indexBits, 0));
    }

    bool visit() { return --budget >= 0; }

    /** Adds c * coefficient to every lane. */
    void addConstant(const llvm::APInt &c, const llvm::APInt &coefficient) {
        llvm::APInt bytes = c.sextOrTrunc(indexBits) * coefficient;
        for (llvm::APInt &lane : result.laneOffsets) {
            lane += bytes;
        }
    }

    /** The lanes of a constant index, sign extended or truncated to the index
        width like a GEP does; false for undef or poison lanes. */
    bool constantLanes(llvm::Constant *c, llvm::SmallVectorImpl<llvm::APInt> &out) {
        if (c->containsUndefOrPoisonElement()) {
            return false;
        }
        if (llvm::ConstantInt *ci = llvm::dyn_cast<llvm::ConstantInt>(c)) {
            out.assign(lanes, ci->getValue().sextOrTrunc(indexBits));
            return true;
        }
        llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(c->getType());
        if (vt == nullptr || vt->getNumElements() != lanes || !vt->getElementType()->isIntegerTy()) {
            return false;
        }
        for (unsigned i = 0; i < lanes; ++i) {
            llvm::ConstantInt *ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getAggregateElement(i));
            if (ci == nullptr) {
                return false;
            }
            out.push_back(ci->getValue().sextOrTrunc(indexBits));
        }
        return true;
    }

    /** Adds the lanes of a constant index times coefficient. */
    bool addConstantIndex(llvm::Constant *c, const llvm::APInt &coefficient) {
        llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> values;
        if (!constantLanes(c, values)) {
            return false;
        }
        for (unsigned i = 0; i < lanes; ++i) {
            result.laneOffsets[i] += values[i] * coefficient;
        }
        return true;
    }

    /** Records one GEP index v, at any width, with the given coefficient.
        Constants go to the lane offsets. At the index width, an add (or a
        disjoint or) is split into its operands and a mul or shl by a constant
        goes into the coefficient: both are exact, as the GEP computes at the
        index width too. Nothing is looked through an extension. */
    bool addIndex(llvm::Value *v, llvm::APInt coefficient) {
        if (!visit()) {
            return false;
        }
        // An undefined lane is undecodable, also where a zero stride makes
        // the index add nothing: the stride doesn't change what is read.
        LaneRead read = lReadLanes(v);
        if (read.undecodable) {
            return false;
        }
        if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
            if (llvm::Constant *splat = c->getType()->isVectorTy() ? c->getSplatValue() : nullptr) {
                c = splat;
            }
            if (addConstantIndex(c, coefficient)) {
                return true;
            }
            // A constant expression index; kept as a term below.
        }
        // A vector whose every lane is one scalar is a uniform index.
        bool uniform = !v->getType()->isVectorTy();
        if (!uniform && read.uniform != nullptr) {
            // A broadcast constant is a constant index, as the vector of it
            // would be.
            if (llvm::isa<llvm::Constant>(read.uniform)) {
                return addIndex(read.uniform, coefficient);
            }
            v = read.uniform;
            uniform = true;
        }
        unsigned bits = v->getType()->getScalarSizeInBits();
        if (bits == indexBits) {
            if (llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
                llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
                if (bop->getOpcode() == llvm::Instruction::Add || IsOrEquivalentToAdd(bop)) {
                    return addIndex(op0, coefficient) && addIndex(op1, coefficient);
                }
                if (bop->getOpcode() == llvm::Instruction::Sub) {
                    return addIndex(op0, coefficient) && addIndex(op1, -coefficient);
                }
                if (bop->getOpcode() == llvm::Instruction::Mul || bop->getOpcode() == llvm::Instruction::Shl) {
                    llvm::Value *other = op0;
                    llvm::ConstantInt *ci = lConstantSplat(op1);
                    if (ci == nullptr && bop->getOpcode() == llvm::Instruction::Mul) {
                        ci = lConstantSplat(op0);
                        other = op1;
                    }
                    if (ci != nullptr) {
                        llvm::APInt factor = ci->getValue().sextOrTrunc(indexBits);
                        if (bop->getOpcode() == llvm::Instruction::Shl) {
                            if (factor.uge(indexBits)) {
                                return false; // poison
                            }
                            factor = llvm::APInt::getOneBitSet(indexBits, factor.getZExtValue());
                        }
                        return addIndex(other, coefficient * factor);
                    }
                }
            }
        }
        // The index under an explicit extension is reported, so it is read
        // as the index itself is when the GEP extends it, at any width.
        if (llvm::CastInst *ext = llvm::dyn_cast<llvm::CastInst>(v);
            ext != nullptr &&
            (ext->getOpcode() == llvm::Instruction::SExt || ext->getOpcode() == llvm::Instruction::ZExt) &&
            lReadLanes(ext->getOperand(0)).undecodable) {
            return false;
        }
        AddressTerm term;
        term.index = v;
        term.uniform = uniform;
        term.coefficient = coefficient;
        term.narrowScale = llvm::APInt(indexBits, 1);
        if (bits < indexBits) {
            // The GEP sign extends a narrower index.
            term.extension = AddressTerm::Extension::Sign;
            term.narrow = v;
        } else if (bits > indexBits) {
            // The GEP truncates a wider index: not a form the decoder knows.
            return false;
        } else if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
            if (cast->getOpcode() == llvm::Instruction::SExt) {
                term.extension = AddressTerm::Extension::Sign;
                term.narrow = cast->getOperand(0);
            } else if (cast->getOpcode() == llvm::Instruction::ZExt) {
                term.extension = cast->hasNonNeg() ? AddressTerm::Extension::ZeroNonNeg : AddressTerm::Extension::Zero;
                term.narrow = cast->getOperand(0);
            }
        } else if (llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
            extensionByShifts(bop, term);
        }
        if (term.narrow != nullptr && term.narrowBits == 0) {
            term.narrowBits = term.narrow->getType()->getScalarSizeInBits();
        }
        // A term of a zero stride adds nothing; it is read, as any other,
        // but not kept.
        if (!coefficient.isZero()) {
            result.terms.push_back(term);
        }
        return true;
    }

    /** An extension that InstCombine spells at the index width: ashr or lshr
        (shl x, s1), s2 with s2 <= s1 is the sign or zero extension of the low
        indexBits - s1 bits of x, times 2^(s1 - s2); and x, 2^n - 1 is the
        zero extension of its low n bits. */
    void extensionByShifts(llvm::BinaryOperator *bop, AddressTerm &term) {
        llvm::ConstantInt *c = lConstantSplat(bop->getOperand(1));
        if (c == nullptr) {
            return;
        }
        if (bop->getOpcode() == llvm::Instruction::And) {
            const llvm::APInt &mask = c->getValue();
            if (mask.isMask() && mask.countr_one() < indexBits) {
                term.extension = AddressTerm::Extension::Zero;
                term.narrow = bop->getOperand(0);
                term.narrowBits = mask.countr_one();
            }
            return;
        }
        if (bop->getOpcode() != llvm::Instruction::AShr && bop->getOpcode() != llvm::Instruction::LShr) {
            return;
        }
        llvm::BinaryOperator *shl = llvm::dyn_cast<llvm::BinaryOperator>(bop->getOperand(0));
        llvm::ConstantInt *c1 = shl == nullptr ? nullptr : lConstantSplat(shl->getOperand(1));
        if (shl == nullptr || shl->getOpcode() != llvm::Instruction::Shl || c1 == nullptr) {
            return;
        }
        uint64_t s1 = c1->getZExtValue(), s2 = c->getZExtValue();
        if (s1 == 0 || s1 >= indexBits || s2 > s1) {
            return;
        }
        term.extension =
            bop->getOpcode() == llvm::Instruction::AShr ? AddressTerm::Extension::Sign : AddressTerm::Extension::Zero;
        term.narrow = shl->getOperand(0);
        term.narrowBits = indexBits - s1;
        term.narrowScale = llvm::APInt::getOneBitSet(indexBits, s1 - s2);
    }

    static llvm::ConstantInt *lConstantSplat(llvm::Value *v) {
        llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v);
        if (c == nullptr) {
            return nullptr;
        }
        if (c->getType()->isVectorTy()) {
            c = c->getSplatValue();
        }
        return llvm::dyn_cast_or_null<llvm::ConstantInt>(c);
    }

    /** Decodes the indices of a GEP, after its base. */
    bool gepIndices(llvm::GEPOperator *gep) {
        for (llvm::gep_type_iterator it = llvm::gep_type_begin(gep), end = llvm::gep_type_end(gep); it != end; ++it) {
            llvm::Value *index = it.getOperand();
            if (llvm::StructType *st = it.getStructTypeOrNull()) {
                // A struct index is a constant, or a splat of one in a vector GEP.
                llvm::ConstantInt *field = lConstantSplat(index);
                if (field == nullptr) {
                    return false;
                }
                uint64_t offset = DL->getStructLayout(st)->getElementOffset(field->getZExtValue()).getFixedValue();
                addConstant(lIndexInt(indexBits, offset), lIndexInt(indexBits, 1));
                continue;
            }
            llvm::TypeSize stride = it.getSequentialElementStride(*DL);
            if (stride.isScalable()) {
                return false;
            }
            if (!addIndex(index, lIndexInt(indexBits, stride.getFixedValue()))) {
                return false;
            }
        }
        return true;
    }

    /** Sets a uniform base: the scalar pointer p. */
    void uniformBase(llvm::Value *p) {
        result.base = AddressBase::Uniform;
        result.origin = AddressOrigin::Scalar;
        result.root = p;
    }

    /** For inttoptr(ptrtoint q) with q a vector of pointers of another
        address space, the pointers q; nullptr otherwise. Xe casts pointers
        to the space of the pseudo gathers through their integers
        (FunctionEmitContext::CastToPseudoAddresses()). Where the integer,
        the pointers of both spaces and their offsets have one width, the
        integers keep the bits, so the GEPs under q compute the addresses of
        the lanes. Off Xe, the base of the plan is brought to the space of
        the gather with an addrspacecast (lBuildDecodedBasedForm() in
        ImproveMemoryOps), which addresses what the integers do only if the
        cast is a no-op: an x86 FS-relative pointer (address space 257) and a
        flat one with the same bits address different memory. */
    llvm::Value *intToPtrOfPointers(llvm::CastInst *i2p) {
        llvm::PtrToIntOperator *p2i = llvm::dyn_cast<llvm::PtrToIntOperator>(i2p->getOperand(0));
        if (p2i == nullptr || !p2i->getPointerOperand()->getType()->isVectorTy()) {
            return nullptr;
        }
        llvm::Value *pointers = p2i->getPointerOperand();
        const unsigned bits = p2i->getType()->getScalarSizeInBits();
        const unsigned from = pointers->getType()->getPointerAddressSpace();
        const unsigned to = i2p->getType()->getPointerAddressSpace();
        for (unsigned space : {from, to}) {
            if (DL->getPointerSizeInBits(space) != bits || DL->getIndexSizeInBits(space) != bits) {
                return nullptr;
            }
        }
        if (!g->target->isXeTarget() && !lIsNoopAddrSpaceCast(from, to, *DL)) {
            return nullptr;
        }
        return pointers;
    }

    /** For inttoptr(splat(ptrtoint p) + c) with constant lanes c, like
        (uintptr)p + 4 * programIndex: the uniform base p with c added to the
        lane offsets. Constant offsets keep the lanes in p's object in a
        valid program, as for intToPtrOfGlobal(). */
    bool intToPtrOfPointer(llvm::CastInst *i2p) {
        llvm::Value *integer = i2p->getOperand(0);
        llvm::Constant *laneConstants = nullptr;
        llvm::BinaryOperator *sum = llvm::dyn_cast<llvm::BinaryOperator>(integer);
        if (sum != nullptr && (sum->getOpcode() == llvm::Instruction::Add || IsOrEquivalentToAdd(sum))) {
            for (int k = 0; k < 2; ++k) {
                if (llvm::isa<llvm::ConstantDataVector>(sum->getOperand(k)) ||
                    llvm::isa<llvm::ConstantVector>(sum->getOperand(k))) {
                    laneConstants = llvm::cast<llvm::Constant>(sum->getOperand(k));
                    integer = sum->getOperand(1 - k);
                    break;
                }
            }
            if (laneConstants == nullptr) {
                return false;
            }
        }
        LaneRead read = lReadLanes(integer);
        llvm::Value *scalar = read.undecodable ? nullptr : read.uniform;
        llvm::PtrToIntOperator *p2i = scalar != nullptr ? llvm::dyn_cast<llvm::PtrToIntOperator>(scalar) : nullptr;
        if (p2i == nullptr || p2i->getPointerOperand()->getType() != i2p->getType()->getScalarType() ||
            scalar->getType()->getScalarSizeInBits() !=
                DL->getPointerTypeSizeInBits(p2i->getPointerOperand()->getType())) {
            return false;
        }
        llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> offsets;
        for (unsigned i = 0; i < lanes; ++i) {
            llvm::ConstantInt *c =
                laneConstants != nullptr
                    ? llvm::dyn_cast_or_null<llvm::ConstantInt>(laneConstants->getAggregateElement(i))
                    : nullptr;
            if (laneConstants != nullptr && c == nullptr) {
                return false;
            }
            offsets.push_back(c != nullptr ? c->getValue().sextOrTrunc(indexBits) : llvm::APInt(indexBits, 0));
        }
        uniformBase(p2i->getPointerOperand());
        for (unsigned i = 0; i < lanes; ++i) {
            result.laneOffsets[i] += offsets[i];
        }
        return true;
    }

    /** Decodes a vector of pointers. */
    bool decode(llvm::Value *v) {
        if (!visit()) {
            return false;
        }
        LaneRead read = lReadLanes(v);
        if (read.undecodable) {
            return false;
        }
        // A scalar base, as the pointer operand of a vector GEP, or a
        // vector whose every lane is one scalar pointer.
        if (read.uniform != nullptr) {
            uniformBase(read.uniform);
            return true;
        }
        if (llvm::GEPOperator *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
            result.viaGEP = true;
            return decode(gep->getPointerOperand()) && gepIndices(gep);
        }
        if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
            return constantVector(c);
        }
        if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
            switch (cast->getOpcode()) {
            case llvm::Instruction::AddrSpaceCast: {
                // Only a cast that keeps the bits of the pointers: the GEPs
                // under it then compute the same addresses.
                if (!lIsNoopAddrSpaceCast(cast->getOperand(0)->getType()->getPointerAddressSpace(),
                                          cast->getType()->getPointerAddressSpace(), *DL)) {
                    break;
                }
                return decode(cast->getOperand(0));
            }
            case llvm::Instruction::BitCast:
                // Only from another vector of pointers: a bitcast of other
                // bits can hold a different pointer in every lane.
                if (!cast->getOperand(0)->getType()->isPtrOrPtrVectorTy()) {
                    break;
                }
                return decode(cast->getOperand(0));
            case llvm::Instruction::IntToPtr:
                if (llvm::Value *pointers = intToPtrOfPointers(cast)) {
                    return decode(pointers);
                }
                if (intToPtrOfPointer(cast)) {
                    return true;
                }
                result.base = AddressBase::Integer;
                result.origin = AddressOrigin::IntToPtr;
                result.root = v;
                return true;
            default:
                break;
            }
        }
        result.base = AddressBase::PerLane;
        result.root = v;
        if (llvm::isa<llvm::LoadInst>(v)) {
            result.origin = AddressOrigin::Load;
        } else if (llvm::isa<llvm::Argument>(v)) {
            result.origin = AddressOrigin::Argument;
        } else if (llvm::isa<llvm::PHINode>(v) || llvm::isa<llvm::SelectInst>(v)) {
            result.origin = AddressOrigin::PhiSelect;
        } else if (llvm::isa<llvm::CallBase>(v)) {
            result.origin = AddressOrigin::Call;
        } else {
            result.origin = AddressOrigin::Other;
        }
        return true;
    }

    /** For inttoptr(ptrtoint g + c) or inttoptr(ptrtoint g), a pointer
        made from the integer of a global and a constant, the global with c
        added to offset; v otherwise. Constant offsets don't take a lane to
        another object in a valid program, so the global is the base. */
    const llvm::Value *intToPtrOfGlobal(const llvm::Value *v, llvm::APInt &offset) {
        const llvm::ConstantExpr *i2p = llvm::dyn_cast<llvm::ConstantExpr>(v);
        if (i2p == nullptr || i2p->getOpcode() != llvm::Instruction::IntToPtr) {
            return v;
        }
        const llvm::Constant *integer = i2p->getOperand(0);
        llvm::APInt add(indexBits, 0);
        const llvm::ConstantExpr *sum = llvm::dyn_cast<llvm::ConstantExpr>(integer);
        if (sum != nullptr && sum->getOpcode() == llvm::Instruction::Add) {
            const llvm::ConstantInt *c = llvm::dyn_cast<llvm::ConstantInt>(sum->getOperand(1));
            if (c == nullptr) {
                return v;
            }
            add = c->getValue().sextOrTrunc(indexBits);
            integer = sum->getOperand(0);
        }
        const llvm::ConstantExpr *p2i = llvm::dyn_cast<llvm::ConstantExpr>(integer);
        if (p2i == nullptr || p2i->getOpcode() != llvm::Instruction::PtrToInt ||
            p2i->getOperand(0)->getType() != v->getType() ||
            integer->getType()->getScalarSizeInBits() != DL->getPointerTypeSizeInBits(v->getType())) {
            return v;
        }
        llvm::APInt inner(indexBits, 0);
        const llvm::Value *global = lStripConstantOffsets(p2i->getOperand(0), *DL, inner);
        if (global == nullptr || !llvm::isa<llvm::GlobalValue>(global)) {
            return v;
        }
        offset += inner + add;
        return global;
    }

    /** A constant vector whose lanes are pointers into one global, with
        constant offsets. */
    bool constantVector(llvm::Constant *c) {
        const llvm::Value *base = nullptr;
        bool viaGEP = false;
        for (unsigned i = 0; i < lanes; ++i) {
            llvm::Constant *lane = c->getAggregateElement(i);
            if (lane == nullptr) {
                return false;
            }
            llvm::APInt offset(indexBits, 0);
            const llvm::Value *laneBase = lStripConstantOffsets(lane, *DL, offset, &viaGEP);
            if (laneBase == nullptr) {
                return false;
            }
            laneBase = intToPtrOfGlobal(laneBase, offset);
            if (base == nullptr) {
                base = laneBase;
            } else if (laneBase != base) {
                // Different lanes point into different objects.
                result.base = AddressBase::PerLane;
                result.origin = AddressOrigin::Other;
                result.root = c;
                result.laneOffsets.assign(lanes, llvm::APInt(indexBits, 0));
                return true;
            }
            result.laneOffsets[i] += offset;
        }
        uniformBase(const_cast<llvm::Value *>(base));
        result.viaGEP |= viaGEP;
        return true;
    }

    /** The object facts of a uniform base. */
    void object() {
        if (result.base != AddressBase::Uniform) {
            return;
        }
        result.basedOnRoot = true;
        // The size is reported only with the offset of the root in the
        // object: the lanes are offsets from the root.
        unsigned bits = DL->getIndexSizeInBits(result.root->getType()->getPointerAddressSpace());
        llvm::APInt offset(bits, 0);
        const llvm::Value *object = lStripConstantOffsets(result.root, *DL, offset);
        if (object == nullptr) {
            return;
        }
        uint64_t bytes = 0;
        if (const llvm::AllocaInst *alloca = llvm::dyn_cast<llvm::AllocaInst>(object)) {
            if (!alloca->getAllocatedType()->isScalableTy()) {
                if (std::optional<llvm::TypeSize> size = alloca->getAllocationSize(*DL)) {
                    bytes = size->getFixedValue();
                }
            }
        } else if (const llvm::GlobalVariable *gv = llvm::dyn_cast<llvm::GlobalVariable>(object)) {
            // A declaration, or a definition that the linker may replace,
            // gives only a lower bound of the size.
            if (lHasExactSize(gv)) {
                bytes = DL->getTypeAllocSize(gv->getValueType()).getFixedValue();
            }
        }
        if (bytes != 0) {
            result.objectBytes = bytes;
            result.rootOffset = offset.getSExtValue();
        }
    }
};

const char *lBaseName(AddressBase base) {
    switch (base) {
    case AddressBase::Uniform:
        return "uniform";
    case AddressBase::PerLane:
        return "per-lane";
    case AddressBase::Integer:
        return "integer";
    }
    return "?";
}

const char *lOriginName(AddressOrigin origin) {
    switch (origin) {
    case AddressOrigin::Scalar:
        return "scalar";
    case AddressOrigin::IntToPtr:
        return "inttoptr";
    case AddressOrigin::Load:
        return "load";
    case AddressOrigin::Argument:
        return "argument";
    case AddressOrigin::PhiSelect:
        return "phi/select";
    case AddressOrigin::Call:
        return "call";
    case AddressOrigin::Other:
        return "other";
    }
    return "?";
}

const char *lExtensionName(AddressTerm::Extension extension) {
    switch (extension) {
    case AddressTerm::Extension::None:
        return "";
    case AddressTerm::Extension::Sign:
        return "sext ";
    case AddressTerm::Extension::Zero:
        return "zext ";
    case AddressTerm::Extension::ZeroNonNeg:
        return "zext nneg ";
    }
    return "?";
}

} // namespace

bool AddressDecode::onlyUniformTerms() const {
    return base == AddressBase::Uniform && llvm::all_of(terms, [](const AddressTerm &term) { return term.uniform; });
}

bool AddressDecode::laneOffsetsEqual() const {
    return llvm::all_of(laneOffsets, [&](const llvm::APInt &lane) { return lane == laneOffsets[0]; });
}

void AddressDecode::print(llvm::raw_ostream &os) const {
    os << "  address: " << lBaseName(base) << " base ";
    root->printAsOperand(os, /*PrintType=*/true);
    os << " (" << lOriginName(origin) << (viaGEP ? ", gep" : "") << ")";
    if (basedOnRoot) {
        os << ", based on root";
        if (objectBytes != 0) {
            os << ", object of " << objectBytes << " bytes";
            if (rootOffset != 0) {
                os << " at offset " << rootOffset;
            }
        }
    }
    os << "\n";
    for (const AddressTerm &term : terms) {
        os << "    term: " << (term.uniform ? "uniform " : "") << lExtensionName(term.extension);
        if (term.narrow != nullptr && term.narrowBits != term.narrow->getType()->getScalarSizeInBits()) {
            os << "trunc to i" << term.narrowBits << " ";
        }
        (term.narrow != nullptr ? term.narrow : term.index)->printAsOperand(os, /*PrintType=*/true);
        if (term.narrow != nullptr && !term.narrowScale.isOne()) {
            os << " * " << term.narrowScale.getSExtValue();
        }
        os << " * " << term.coefficient.getSExtValue() << "\n";
    }
    os << "    lanes:";
    for (const llvm::APInt &lane : laneOffsets) {
        os << " " << lane.getSExtValue();
    }
    os << " (i" << indexBits << ")\n";
}

std::optional<AddressDecode> DecodeVaryingAddress(llvm::Value *ptrs, const llvm::DataLayout &DL) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(ptrs->getType());
    if (vt == nullptr || !vt->getElementType()->isPointerTy()) {
        return std::nullopt;
    }
    unsigned indexBits = DL.getIndexSizeInBits(vt->getElementType()->getPointerAddressSpace());
    Decoder decoder(DL, vt->getNumElements(), indexBits);
    if (!decoder.decode(ptrs)) {
        return std::nullopt;
    }
    decoder.object();
    return std::move(decoder.result);
}

llvm::Value *GetPointerAddresses(llvm::Value *addresses, const llvm::DataLayout &DL) {
    // The general operations take the pointers in the default address
    // space. Pointers of another space that is the same memory (a no-op cast
    // to it) describe the access too: not, for example, the FS-relative
    // space 257 on x86.
    llvm::Type *t = addresses->getType();
    if (t->isVectorTy() && t->getScalarType()->isPointerTy() &&
        lIsNoopAddrSpaceCast(t->getPointerAddressSpace(), 0, DL)) {
        return addresses;
    }
    return nullptr;
}

} // namespace ispc
