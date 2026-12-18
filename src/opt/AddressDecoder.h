/*
  Copyright (c) 2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

/** @file AddressDecoder.h
    @brief Reads a varying address, a vector of pointers, as the IR states it:
    a base, the object the lanes point into, where the base comes from, one
    term per variable GEP index and the constant byte offset of each lane.

    The decoder only reads what the IR says exactly. Each GEP index is a term
    with its own scale, so a constant index or an add at the index width is
    split off exactly, whereas nothing is looked through an extension: the
    index under it is reported with the extension instead. A form the
    decoder doesn't know is reported as unknown, never guessed.

    The decode is the address of an unflagged GEP: the nsw, nuw and disjoint
    flags of the arithmetic it splits are dropped, as BasicAA's linear
    decomposition does. Dropping them refines the address: a lane that
    breaks a flag is poison in the IR, and the decode gives it the wrapped
    value, which is one of the values poison may take (LLVM folds an add nsw
    of constants that overflows to the same value). Undefined lanes that the
    IR states in the value the decoder reads are not refined: such an
    address is not decoded (see DecodeVaryingAddress()).

    The decoder inserts no instructions and changes nothing. It reads the
    element type spellings of every supported LLVM version (`float`, `%S` and
    `[N x i8]`), multi-index struct GEPs, constant-expression GEPs of globals,
    constant vectors of pointers into one global and broadcasts of a scalar
    pointer.
*/

#pragma once

#include "ISPCPass.h"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/SmallVector.h>

#include <optional>

namespace ispc {

/** How the lanes of a varying address relate to one base. */
enum class AddressBase : uint8_t {
    Uniform, ///< one scalar pointer for every lane
    PerLane, ///< a vector of pointers with no common scalar: loaded, an argument, a select, a call
    Integer, ///< built from an integer with inttoptr; the integer recovery reads it
};

/** Where the innermost pointer value, under the GEPs, comes from. */
enum class AddressOrigin : uint8_t {
    Scalar,    ///< a scalar pointer: the pointer operand of a vector GEP, a splat, or a constant vector of
               ///< pointers into one global
    IntToPtr,  ///< an inttoptr of an integer vector
    Load,      ///< a loaded vector of pointers
    Argument,  ///< a function argument
    PhiSelect, ///< a phi or a select of vectors of pointers
    Call,      ///< the result of a call
    Other,     ///< anything else, like an insertelement chain of different pointers
};

/** One variable GEP index: the address contains index * coefficient at the
    index width of the address space. */
struct AddressTerm {
    /** The index, at the index width: a vector, or a scalar for a uniform
        index (a scalar GEP index or a splat). */
    llvm::Value *index = nullptr;
    /** The index is the same value in every lane. */
    bool uniform = false;
    /** How the index was extended to the index width. index ==
        ext(narrow) when extension isn't None. A GEP index narrower than the
        index width is sign extended by the GEP itself; then index is that
        operand and narrow equals it. */
    enum class Extension : uint8_t { None, Sign, Zero, ZeroNonNeg } extension = Extension::None;
    llvm::Value *narrow = nullptr;
    /** The width of the extended value: index == ext(trunc(narrow, narrowBits))
        * narrowScale. It is the width of narrow, or less for an extension that
        InstCombine spelled with shifts or a mask at the index width, like
        ashr (shl %x, 32), 30, which is sext(trunc %x to i32) * 4. */
    unsigned narrowBits = 0;
    llvm::APInt narrowScale;
    /** Bytes per unit of the index, at the index width: the stride of the
        GEP's indexed type, times the constant of a mul or shl at the index
        width that the decoder looked through. */
    llvm::APInt coefficient;
};

/** A decoded varying address. Exact: every lane's address is
    base + sum over terms of (index * coefficient) + laneOffsets[lane],
    computed at the index width, which wraps at the pointer width like an
    unflagged GEP. */
struct AddressDecode {
    AddressBase base = AddressBase::PerLane;
    AddressOrigin origin = AddressOrigin::Other;
    /** Uniform: the scalar pointer. PerLane and Integer: the innermost
        vector, under the GEPs (for Integer, the inttoptr). */
    llvm::Value *root = nullptr;
    /** The address is computed from the root by at least one GEP. */
    bool viaGEP = false;
    /** Every lane was computed by GEPs from the uniform base: it is based on
        the root, as LLVM defines "based on", and has its provenance. That is
        all: the lanes may point out of bounds, and a root of unknown
        provenance (an inttoptr) may reach several objects. */
    bool basedOnRoot = false;
    /** The size in bytes of the object that the root points into when the
        root is a constant offset from it and the size is known exactly (an
        alloca of a constant size, or a global variable definition that the
        linker can't replace by another), together with the offset of the
        root in it; 0 otherwise. */
    uint64_t objectBytes = 0;
    /** With objectBytes: the byte offset of the root in the object. */
    int64_t rootOffset = 0;
    llvm::SmallVector<AddressTerm, 4> terms;
    /** The constant byte offset of each lane, at the index width. */
    llvm::SmallVector<llvm::APInt, ISPC_MAX_NVEC> laneOffsets;
    /** The index width of the address space, in bits. */
    unsigned indexBits = 0;

    unsigned laneCount() const { return laneOffsets.size(); }
    /** True when the base is uniform and every term is uniform: the lanes
        differ only by their constant offsets. */
    bool onlyUniformTerms() const;
    /** True when the constant offsets are the same in every lane. */
    bool laneOffsetsEqual() const;

    void print(llvm::raw_ostream &os) const;
};

/** Decodes a varying address, a fixed vector of pointers. The lanes of
    each base and index are read through insertelement chains and shuffles
    (as llvm::findScalarElement() reads them): a vector whose every lane is
    one scalar is that scalar, whatever lane it was broadcast from. Returns
    no value for another type, and when a base or an index that the decoder
    reads, or the index under an extension, has a lane that the IR states as
    undefined: undef or poison, a constant with an undef or poison lane, a
    poison mask lane, an insert at an undef or poison position or a lane
    never inserted into a poison vector. Reading a lane takes a bounded
    number of steps; a lane not read within them counts as undefined. A
    zero stride doesn't change this: such an index is read as any other and
    only then dropped. Also no value for an index that LLVM can't give a
    lane value for. A broadcast of a value
    that is not a constant is taken as equal lanes even if the value may be
    undef: an access through an undef address is undefined, so equal lanes
    are a valid refinement. */
std::optional<AddressDecode> DecodeVaryingAddress(llvm::Value *ptrs, const llvm::DataLayout &DL);

/** The addresses of a General access if they are a vector of pointers in an
    address space that is the same memory as the default one; nullptr
    otherwise. */
llvm::Value *GetPointerAddresses(llvm::Value *addresses, const llvm::DataLayout &DL);

} // namespace ispc
