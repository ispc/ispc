/*
  Copyright (c) 2010-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

/** @file llvmutil.cpp
    @brief Implementations of various LLVM utility types and classes.
*/

#include "llvmutil.h"
#include "type.h"

#include <climits>
#include <cstdlib>
#include <map>
#include <set>
#include <vector>

#include <llvm/ADT/DenseMap.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Analysis/VectorUtils.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/ConstantFold.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#ifdef ISPC_XE_ENABLED
#include <llvm/GenXIntrinsics/GenXIntrinsics.h>
#endif

namespace ispc {

llvm::Type *LLVMTypes::VoidType = nullptr;
llvm::PointerType *LLVMTypes::VoidPointerType = nullptr;
llvm::Type *LLVMTypes::PointerIntType = nullptr;
llvm::Type *LLVMTypes::BoolType = nullptr;
llvm::Type *LLVMTypes::BoolStorageType = nullptr;

llvm::Type *LLVMTypes::Int1Type = nullptr;
llvm::Type *LLVMTypes::Int8Type = nullptr;
llvm::Type *LLVMTypes::Int16Type = nullptr;
llvm::Type *LLVMTypes::Int32Type = nullptr;
llvm::Type *LLVMTypes::Int64Type = nullptr;
llvm::Type *LLVMTypes::Float16Type = nullptr;
llvm::Type *LLVMTypes::FloatType = nullptr;
llvm::Type *LLVMTypes::DoubleType = nullptr;
llvm::Type *LLVMTypes::PtrType = nullptr;

llvm::VectorType *LLVMTypes::MaskType = nullptr;
llvm::VectorType *LLVMTypes::BoolVectorType = nullptr;
llvm::VectorType *LLVMTypes::BoolVectorStorageType = nullptr;

llvm::VectorType *LLVMTypes::Int1VectorType = nullptr;
llvm::VectorType *LLVMTypes::Int8VectorType = nullptr;
llvm::VectorType *LLVMTypes::Int16VectorType = nullptr;
llvm::VectorType *LLVMTypes::Int32VectorType = nullptr;
llvm::VectorType *LLVMTypes::Int64VectorType = nullptr;
llvm::VectorType *LLVMTypes::Float16VectorType = nullptr;
llvm::VectorType *LLVMTypes::FloatVectorType = nullptr;
llvm::VectorType *LLVMTypes::DoubleVectorType = nullptr;
llvm::VectorType *LLVMTypes::PtrVectorType = nullptr;

llvm::Constant *LLVMTrue = nullptr;
llvm::Constant *LLVMFalse = nullptr;
llvm::Constant *LLVMTrueInStorage = nullptr;
llvm::Constant *LLVMFalseInStorage = nullptr;
llvm::Constant *LLVMMaskAllOn = nullptr;
llvm::Constant *LLVMMaskAllOff = nullptr;

void InitLLVMUtil(llvm::LLVMContext *ctx, Target &target) {
    LLVMTypes::VoidType = llvm::Type::getVoidTy(*ctx);
    LLVMTypes::VoidPointerType = llvm::PointerType::get(*ctx, 0);
    LLVMTypes::PointerIntType = target.is32Bit() ? llvm::Type::getInt32Ty(*ctx) : llvm::Type::getInt64Ty(*ctx);

    LLVMTypes::BoolType = llvm::Type::getInt1Ty(*ctx);
    LLVMTypes::Int1Type = llvm::Type::getInt1Ty(*ctx);
    LLVMTypes::Int8Type = LLVMTypes::BoolStorageType = llvm::Type::getInt8Ty(*ctx);
    LLVMTypes::Int16Type = llvm::Type::getInt16Ty(*ctx);
    LLVMTypes::Int32Type = llvm::Type::getInt32Ty(*ctx);
    LLVMTypes::Int64Type = llvm::Type::getInt64Ty(*ctx);
    LLVMTypes::Float16Type = llvm::Type::getHalfTy(*ctx);
    LLVMTypes::FloatType = llvm::Type::getFloatTy(*ctx);
    LLVMTypes::DoubleType = llvm::Type::getDoubleTy(*ctx);
    LLVMTypes::PtrType = llvm::PointerType::get(*ctx, 0);

    switch (target.getMaskBitCount()) {
    case 1:
        LLVMTypes::MaskType = LLVMTypes::BoolVectorType =
            LLVMVECTOR::get(llvm::Type::getInt1Ty(*ctx), target.getVectorWidth());
        break;
    case 8:
        LLVMTypes::MaskType = LLVMTypes::BoolVectorType =
            LLVMVECTOR::get(llvm::Type::getInt8Ty(*ctx), target.getVectorWidth());
        break;
    case 16:
        LLVMTypes::MaskType = LLVMTypes::BoolVectorType =
            LLVMVECTOR::get(llvm::Type::getInt16Ty(*ctx), target.getVectorWidth());
        break;
    case 32:
        LLVMTypes::MaskType = LLVMTypes::BoolVectorType =
            LLVMVECTOR::get(llvm::Type::getInt32Ty(*ctx), target.getVectorWidth());
        break;
    case 64:
        LLVMTypes::MaskType = LLVMTypes::BoolVectorType =
            LLVMVECTOR::get(llvm::Type::getInt64Ty(*ctx), target.getVectorWidth());
        break;
    default:
        FATAL("Unhandled mask width for initializing MaskType");
    }

    LLVMTypes::Int1VectorType = LLVMVECTOR::get(llvm::Type::getInt1Ty(*ctx), target.getVectorWidth());
    LLVMTypes::Int8VectorType = LLVMTypes::BoolVectorStorageType =
        LLVMVECTOR::get(LLVMTypes::Int8Type, target.getVectorWidth());
    LLVMTypes::Int16VectorType = LLVMVECTOR::get(LLVMTypes::Int16Type, target.getVectorWidth());
    LLVMTypes::Int32VectorType = LLVMVECTOR::get(LLVMTypes::Int32Type, target.getVectorWidth());
    LLVMTypes::Int64VectorType = LLVMVECTOR::get(LLVMTypes::Int64Type, target.getVectorWidth());
    LLVMTypes::Float16VectorType = LLVMVECTOR::get(LLVMTypes::Float16Type, target.getVectorWidth());
    LLVMTypes::FloatVectorType = LLVMVECTOR::get(LLVMTypes::FloatType, target.getVectorWidth());
    LLVMTypes::DoubleVectorType = LLVMVECTOR::get(LLVMTypes::DoubleType, target.getVectorWidth());
    LLVMTypes::PtrVectorType = LLVMVECTOR::get(LLVMTypes::PtrType, target.getVectorWidth());

    // A varying pointer is a vector of pointers, laid out in memory like the
    // vector of pointer-sized integers that it was before.
    if (const llvm::DataLayout *DL = target.getDataLayout()) {
        llvm::Type *intVectorType = DL->getIntPtrType(LLVMTypes::PtrVectorType);
        Assert(DL->getTypeAllocSize(LLVMTypes::PtrVectorType) == DL->getTypeAllocSize(intVectorType));
        Assert(DL->getABITypeAlign(LLVMTypes::PtrVectorType) == DL->getABITypeAlign(intVectorType));
    }

    LLVMTrue = llvm::ConstantInt::getTrue(*ctx);
    LLVMFalse = llvm::ConstantInt::getFalse(*ctx);
    LLVMTrueInStorage = llvm::ConstantInt::get(LLVMTypes::Int8Type, 0xff, false /*unsigned*/);
    LLVMFalseInStorage = llvm::ConstantInt::get(LLVMTypes::Int8Type, 0x00, false /*unsigned*/);

    std::vector<llvm::Constant *> maskOnes;
    llvm::Constant *onMask = nullptr;
    switch (target.getMaskBitCount()) {
    case 1:
        onMask = llvm::ConstantInt::get(llvm::Type::getInt1Ty(*ctx), 1, false /*unsigned*/); // 0x1
        break;
    case 8:
        onMask = llvm::ConstantInt::get(llvm::Type::getInt8Ty(*ctx), -1, true /*signed*/); // 0xff
        break;
    case 16:
        onMask = llvm::ConstantInt::get(llvm::Type::getInt16Ty(*ctx), -1, true /*signed*/); // 0xffff
        break;
    case 32:
        onMask = llvm::ConstantInt::get(llvm::Type::getInt32Ty(*ctx), -1, true /*signed*/); // 0xffffffff
        break;
    case 64:
        onMask = llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx), -1, true /*signed*/); // 0xffffffffffffffffull
        break;
    default:
        FATAL("Unhandled mask width for onMask");
    }

    for (int i = 0; i < target.getVectorWidth(); ++i) {
        maskOnes.push_back(onMask);
    }
    LLVMMaskAllOn = llvm::ConstantVector::get(maskOnes);

    std::vector<llvm::Constant *> maskZeros;
    llvm::Constant *offMask = nullptr;
    switch (target.getMaskBitCount()) {
    case 1:
        offMask = llvm::ConstantInt::get(llvm::Type::getInt1Ty(*ctx), 0, true /*signed*/);
        break;
    case 8:
        offMask = llvm::ConstantInt::get(llvm::Type::getInt8Ty(*ctx), 0, true /*signed*/);
        break;
    case 16:
        offMask = llvm::ConstantInt::get(llvm::Type::getInt16Ty(*ctx), 0, true /*signed*/);
        break;
    case 32:
        offMask = llvm::ConstantInt::get(llvm::Type::getInt32Ty(*ctx), 0, true /*signed*/);
        break;
    case 64:
        offMask = llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx), 0, true /*signed*/);
        break;
    default:
        FATAL("Unhandled mask width for offMask");
    }
    for (int i = 0; i < target.getVectorWidth(); ++i) {
        maskZeros.push_back(offMask);
    }
    LLVMMaskAllOff = llvm::ConstantVector::get(maskZeros);
}

llvm::ConstantInt *LLVMInt1(bool val) {
    int ival = val ? -1 : 0;
    return llvm::ConstantInt::get(llvm::Type::getInt1Ty(*g->ctx), ival, true /*signed*/);
}

llvm::ConstantInt *LLVMInt8(int8_t ival) {
    return llvm::ConstantInt::get(llvm::Type::getInt8Ty(*g->ctx), ival, true /*signed*/);
}

llvm::ConstantInt *LLVMUInt8(uint8_t ival) {
    return llvm::ConstantInt::get(llvm::Type::getInt8Ty(*g->ctx), ival, false /*unsigned*/);
}

llvm::ConstantInt *LLVMInt16(int16_t ival) {
    return llvm::ConstantInt::get(llvm::Type::getInt16Ty(*g->ctx), ival, true /*signed*/);
}

llvm::ConstantInt *LLVMUInt16(uint16_t ival) {
    return llvm::ConstantInt::get(llvm::Type::getInt16Ty(*g->ctx), ival, false /*unsigned*/);
}

llvm::ConstantInt *LLVMInt32(int32_t ival) {
    return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*g->ctx), ival, true /*signed*/);
}

llvm::ConstantInt *LLVMUInt32(uint32_t ival) {
    return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*g->ctx), ival, false /*unsigned*/);
}

llvm::ConstantInt *LLVMInt64(int64_t ival) {
    return llvm::ConstantInt::get(llvm::Type::getInt64Ty(*g->ctx), ival, true /*signed*/);
}

llvm::ConstantInt *LLVMUInt64(uint64_t ival) {
    return llvm::ConstantInt::get(llvm::Type::getInt64Ty(*g->ctx), ival, false /*unsigned*/);
}

llvm::Constant *LLVMFloat16(llvm::APFloat fv) { return llvm::ConstantFP::get(llvm::Type::getHalfTy(*g->ctx), fv); }

llvm::Constant *LLVMFloat(llvm::APFloat fval) { return llvm::ConstantFP::get(llvm::Type::getFloatTy(*g->ctx), fval); }

llvm::Constant *LLVMDouble(llvm::APFloat dval) { return llvm::ConstantFP::get(llvm::Type::getDoubleTy(*g->ctx), dval); }

llvm::Constant *LLVMInt1Vector(bool ival) {
    llvm::Constant *v = LLVMInt1(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt1Vector(const bool *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMInt1(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt8Vector(int8_t ival) {
    llvm::Constant *v = LLVMInt8(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt8Vector(const int8_t *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMInt8(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMUInt8Vector(uint8_t ival) {
    llvm::Constant *v = LLVMUInt8(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMUInt8Vector(const uint8_t *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMUInt8(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt16Vector(int16_t ival) {
    llvm::Constant *v = LLVMInt16(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt16Vector(const int16_t *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMInt16(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMUInt16Vector(uint16_t ival) {
    llvm::Constant *v = LLVMUInt16(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMUInt16Vector(const uint16_t *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMUInt16(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt32Vector(int32_t ival) {
    llvm::Constant *v = LLVMInt32(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt32Vector(const int32_t *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMInt32(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMUInt32Vector(uint32_t ival) {
    llvm::Constant *v = LLVMUInt32(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMUInt32Vector(const uint32_t *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMUInt32(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMFloat16Vector(llvm::APFloat fval) {
    llvm::Constant *v = LLVMFloat16(std::move(fval));
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMFloat16Vector(const std::vector<llvm::APFloat> &fvec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMFloat16(fvec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMFloatVector(llvm::APFloat fval) {
    llvm::Constant *v = LLVMFloat(std::move(fval));
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMFloatVector(const std::vector<llvm::APFloat> &fvec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMFloat(fvec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMDoubleVector(llvm::APFloat dval) {
    llvm::Constant *v = LLVMDouble(std::move(dval));
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMDoubleVector(const std::vector<llvm::APFloat> &dvec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMDouble(dvec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt64Vector(int64_t ival) {
    llvm::Constant *v = LLVMInt64(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMInt64Vector(const int64_t *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMInt64(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMUInt64Vector(uint64_t ival) {
    llvm::Constant *v = LLVMUInt64(ival);
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMUInt64Vector(const uint64_t *ivec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(LLVMUInt64(ivec[i]));
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMBoolVector(bool b) {
    llvm::Constant *v = nullptr;
    if (LLVMTypes::BoolVectorType == LLVMTypes::Int64VectorType) {
        v = llvm::ConstantInt::get(LLVMTypes::Int64Type, b ? 0xffffffffffffffffull : 0, false /*unsigned*/);
    } else if (LLVMTypes::BoolVectorType == LLVMTypes::Int32VectorType) {
        v = llvm::ConstantInt::get(LLVMTypes::Int32Type, b ? 0xffffffff : 0, false /*unsigned*/);
    } else if (LLVMTypes::BoolVectorType == LLVMTypes::Int16VectorType) {
        v = llvm::ConstantInt::get(LLVMTypes::Int16Type, b ? 0xffff : 0, false /*unsigned*/);
    } else if (LLVMTypes::BoolVectorType == LLVMTypes::Int8VectorType) {
        v = llvm::ConstantInt::get(LLVMTypes::Int8Type, b ? 0xff : 0, false /*unsigned*/);
    } else {
        Assert(LLVMTypes::BoolVectorType == LLVMTypes::Int1VectorType);
        v = b ? LLVMTrue : LLVMFalse;
    }

    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMBoolVector(const bool *bvec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        llvm::Constant *v = nullptr;
        if (LLVMTypes::BoolVectorType == LLVMTypes::Int64VectorType) {
            v = llvm::ConstantInt::get(LLVMTypes::Int64Type, bvec[i] ? 0xffffffffffffffffull : 0, false /*unsigned*/);
        } else if (LLVMTypes::BoolVectorType == LLVMTypes::Int32VectorType) {
            v = llvm::ConstantInt::get(LLVMTypes::Int32Type, bvec[i] ? 0xffffffff : 0, false /*unsigned*/);
        } else if (LLVMTypes::BoolVectorType == LLVMTypes::Int16VectorType) {
            v = llvm::ConstantInt::get(LLVMTypes::Int16Type, bvec[i] ? 0xffff : 0, false /*unsigned*/);
        } else if (LLVMTypes::BoolVectorType == LLVMTypes::Int8VectorType) {
            v = llvm::ConstantInt::get(LLVMTypes::Int8Type, bvec[i] ? 0xff : 0, false /*unsigned*/);
        } else {
            Assert(LLVMTypes::BoolVectorType == LLVMTypes::Int1VectorType);
            v = bvec[i] ? LLVMTrue : LLVMFalse;
        }

        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMBoolVectorInStorage(bool b) {
    llvm::Constant *v = b ? LLVMTrueInStorage : LLVMFalseInStorage;
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMBoolVectorInStorage(const bool *bvec) {
    std::vector<llvm::Constant *> vals;
    for (int i = 0; i < g->target->getVectorWidth(); ++i) {
        llvm::Constant *v = llvm::ConstantInt::get(LLVMTypes::Int8Type, bvec[i] ? 0xff : 0, false /*unsigned*/);
        vals.push_back(v);
    }
    return llvm::ConstantVector::get(vals);
}

llvm::Constant *LLVMIntAsType(int64_t val, llvm::Type *type) {
    llvm::FixedVectorType *vecType = llvm::dyn_cast<llvm::FixedVectorType>(type);

    if (vecType != nullptr) {
        llvm::Constant *v = llvm::ConstantInt::get(vecType->getElementType(), val, true /* signed */);
        std::vector<llvm::Constant *> vals;
        for (int i = 0; i < (int)vecType->getNumElements(); ++i) {
            vals.push_back(v);
        }
        return llvm::ConstantVector::get(vals);
    } else {
        return llvm::ConstantInt::get(type, val, true /* signed */);
    }
}

llvm::Constant *LLVMUIntAsType(uint64_t val, llvm::Type *type) {
    llvm::FixedVectorType *vecType = llvm::dyn_cast<llvm::FixedVectorType>(type);

    if (vecType != nullptr) {
        llvm::Constant *v = llvm::ConstantInt::get(vecType->getElementType(), val, false /* unsigned */);
        std::vector<llvm::Constant *> vals;
        for (int i = 0; i < (int)vecType->getNumElements(); ++i) {
            vals.push_back(v);
        }
        return llvm::ConstantVector::get(vals);
    } else {
        return llvm::ConstantInt::get(type, val, false /* unsigned */);
    }
}

llvm::Constant *LLVMFPZeroAsType(llvm::Type *type) {
    llvm::FixedVectorType *vecType = llvm::dyn_cast<llvm::FixedVectorType>(type);

    if (vecType != nullptr) {
        llvm::APFloat zf = llvm::APFloat::getZero(vecType->getElementType()->getFltSemantics());
        llvm::Constant *v = llvm::ConstantFP::get(vecType->getElementType(), zf);
        std::vector<llvm::Constant *> vals;
        for (int i = 0; i < (int)vecType->getNumElements(); ++i) {
            vals.push_back(v);
        }
        return llvm::ConstantVector::get(vals);
    } else {
        llvm::APFloat zf = llvm::APFloat::getZero(type->getFltSemantics());
        return llvm::ConstantFP::get(type, zf);
    }
}

/** Conservative test to see if two llvm::Values are equal.  There are
    (potentially many) cases where the two values actually are equal but
    this will return false.  However, if it does return true, the two
    vectors definitely are equal.
    A pair of operands is compared once for each path that reaches it, so an
    operand used twice, like x in x ^ (x << 13), doubles the work; budget is
    the number of pairs left to compare, and past it the values count as
    different.
*/
static bool lValuesAreEqual(llvm::Value *v0, llvm::Value *v1, std::vector<llvm::PHINode *> &seenPhi0,
                            std::vector<llvm::PHINode *> &seenPhi1, unsigned &budget) {
    // Thanks to the fact that LLVM hashes and returns the same pointer for
    // constants (of all sorts, even constant expressions), this first test
    // actually catches a lot of cases.  LLVM's SSA form also helps a lot
    // with this..
    if (v0 == v1) {
        return true;
    }

    Assert(seenPhi0.size() == seenPhi1.size());
    for (unsigned int i = 0; i < seenPhi0.size(); ++i) {
        if (v0 == seenPhi0[i] && v1 == seenPhi1[i]) {
            return true;
        }
    }

    if (budget == 0) {
        return false;
    }
    --budget;

    llvm::BinaryOperator *bo0 = llvm::dyn_cast<llvm::BinaryOperator>(v0);
    llvm::BinaryOperator *bo1 = llvm::dyn_cast<llvm::BinaryOperator>(v1);
    if (bo0 != nullptr && bo1 != nullptr) {
        if (bo0->getOpcode() != bo1->getOpcode()) {
            return false;
        }
        return (lValuesAreEqual(bo0->getOperand(0), bo1->getOperand(0), seenPhi0, seenPhi1, budget) &&
                lValuesAreEqual(bo0->getOperand(1), bo1->getOperand(1), seenPhi0, seenPhi1, budget));
    }

    llvm::CastInst *cast0 = llvm::dyn_cast<llvm::CastInst>(v0);
    llvm::CastInst *cast1 = llvm::dyn_cast<llvm::CastInst>(v1);
    if (cast0 != nullptr && cast1 != nullptr) {
        // Casts of one value to different types, like ptrtoint to i32 and to
        // i33, aren't equal.
        if (cast0->getOpcode() != cast1->getOpcode() || cast0->getType() != cast1->getType()) {
            return false;
        }
        return lValuesAreEqual(cast0->getOperand(0), cast1->getOperand(0), seenPhi0, seenPhi1, budget);
    }

    llvm::PHINode *phi0 = llvm::dyn_cast<llvm::PHINode>(v0);
    llvm::PHINode *phi1 = llvm::dyn_cast<llvm::PHINode>(v1);
    if (phi0 != nullptr && phi1 != nullptr) {
        // Two phis of one block take their values from the same predecessor
        // each time; phis of different blocks may not.
        if (phi0->getParent() != phi1->getParent()) {
            return false;
        }

        seenPhi0.push_back(phi0);
        seenPhi1.push_back(phi1);

        unsigned int numIncoming = phi0->getNumIncomingValues();
        // Check all of the incoming values: if all of them are all equal,
        // then we're good.
        bool anyFailure = false;
        for (unsigned int i = 0; i < numIncoming; ++i) {
            llvm::Value *in1 = phi1->getIncomingValueForBlock(phi0->getIncomingBlock(i));
            if (!lValuesAreEqual(phi0->getIncomingValue(i), in1, seenPhi0, seenPhi1, budget)) {
                anyFailure = true;
                break;
            }
        }

        seenPhi0.pop_back();
        seenPhi1.pop_back();

        return !anyFailure;
    }

    return false;
}

/**  Recognizes constant vector with poison/undef operands except the first one:
 *   <i64 4, i64 poison, i64 poison, i64 poison, i64 poison, i64 poison, i64 poison, i64 poison>
 */
static bool lIsFirstElementConstVector(llvm::Value *v) {
    llvm::ConstantVector *cv = llvm::dyn_cast<llvm::ConstantVector>(v);
    // FIXME: skipping instruction and using getOperand(1) without checking for instruction type is incorrect!
    // This yields failing tests/write-same-loc.ispc for 32 bit targets (x86).
    // Need to understand what initial intent was here (what instruction supposed to be handled).
    // TODO: after fixing FIXME above isXeTarget() needs to be removed.
    if (g->target->isXeTarget()) {
        if (cv == nullptr && llvm::isa<llvm::Instruction>(v)) {
            llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(v);
            Assert(inst);
            cv = llvm::dyn_cast<llvm::ConstantVector>(inst->getOperand(1));
        }
    }
    if (cv != nullptr) {
        llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(cv->getOperand(0));
        if (c == nullptr) {
            return false;
        }

        for (int i = 1; i < (int)cv->getNumOperands(); ++i) {
            if (!llvm::isa<llvm::UndefValue>(cv->getOperand(i))) {
                return false;
            }
        }
        return true;
    }
    return false;
}

llvm::Value *LLVMFlattenInsertChain(llvm::Value *inst, int vectorWidth, bool compare, bool undef,
                                    bool searchFirstUndef) {
    std::vector<llvm::Value *> elements(vectorWidth, nullptr);

    // Catch a pattern of InsertElement chain.
    if (llvm::InsertElementInst *ie = llvm::dyn_cast<llvm::InsertElementInst>(inst)) {
        // Gather elements of vector
        while (ie != nullptr) {
            // Check if the index is a constant
            llvm::ConstantInt *constIndex = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
            if (!constIndex) {
                // Non-constant index, cannot flatten this chain
                return nullptr;
            }
            int64_t iOffset = constIndex->getSExtValue();
            Assert(iOffset >= 0 && iOffset < vectorWidth);

            // Get the scalar value from this insert
            if (elements[iOffset] == nullptr) {
                elements[iOffset] = ie->getOperand(1);
            }

            // Do we have another insert?
            llvm::Value *insertBase = ie->getOperand(0);
            ie = llvm::dyn_cast<llvm::InsertElementInst>(insertBase);
            if (ie != nullptr) {
                continue;
            }

            if (llvm::isa<llvm::UndefValue>(insertBase)) {
                break;
            }

            if (llvm::isa<llvm::ConstantVector>(insertBase) || llvm::isa<llvm::ConstantAggregateZero>(insertBase)) {
                llvm::Constant *cv = llvm::dyn_cast<llvm::Constant>(insertBase);
                Assert(cv && vectorWidth == (int)(cv->getNumOperands()));
                for (int i = 0; i < vectorWidth; i++) {
                    if (elements[i] == nullptr) {
                        elements[i] = cv->getOperand(i);
                    }
                }
                break;
            } else {
                // Here chain ends in llvm::LoadInst or some other.
                // They are not equal to each other so we should return nullptr if compare
                // and first element if we have it.
                Assert(compare == true || elements[0] != nullptr);
                if (compare) {
                    return nullptr;
                } else {
                    return elements[0];
                }
            }
            // TODO: Also, should we handle some other values like
            // ConstantDataVectors.
        }
        if (compare == false) {
            // We simply want first element
            return elements[0];
        }

        int null_number = 0;
        int NonNull = 0;
        for (int i = 0; i < vectorWidth; i++) {
            if (elements[i] == nullptr) {
                null_number++;
            } else {
                NonNull = i;
            }
        }
        if (null_number == vectorWidth) {
            // All of elements are nullptrs
            return nullptr;
        }
        if ((undef == false) && (null_number != 0)) {
            // We don't want nullptrs in chain, but we have them
            return nullptr;
        }

        // Compare elements of vector, with one budget for all of them.
        unsigned budget = 512;
        for (int i = 0; i < vectorWidth; i++) {
            if (elements[i] == nullptr) {
                continue;
            }

            std::vector<llvm::PHINode *> seenPhi0;
            std::vector<llvm::PHINode *> seenPhi1;
            if (lValuesAreEqual(elements[NonNull], elements[i], seenPhi0, seenPhi1, budget) == false) {
                return nullptr;
            }
        }
        return elements[NonNull];
    }

    // Catch a pattern of broadcast implemented as InsertElement + Shuffle:
    //   %broadcast_init.0 = insertelement <4 x i32> undef, i32 %val, i32 0
    //   %broadcast.1 = shufflevector <4 x i32> %smear.0, <4 x i32> undef,
    //                                              <4 x i32> zeroinitializer
    // Or:
    //   %gep_ptr2int_broadcast_init = insertelement <8 x i64> undef, i64 %gep_ptr2int, i32 0
    //   %0 = add <8 x i64> %gep_ptr2int_broadcast_init,
    //              <i64 4, i64 undef, i64 undef, i64 undef, i64 undef, i64 undef, i64 undef, i64 undef>
    //   %gep_offset = shufflevector <8 x i64> %0, <8 x i64> undef, <8 x i32> zeroinitializer
    else if (llvm::ShuffleVectorInst *shuf = llvm::dyn_cast<llvm::ShuffleVectorInst>(inst)) {
        llvm::Value *indices = shuf->getShuffleMaskForBitcode();

        if (llvm::isa<llvm::ConstantAggregateZero>(indices)) {
            llvm::Value *op = shuf->getOperand(0);
            llvm::InsertElementInst *ie = llvm::dyn_cast<llvm::InsertElementInst>(op);
            if (ie == nullptr && searchFirstUndef) {
                // Trying to recognize 2nd pattern
                llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(op);
                if (bop != nullptr && ((bop->getOpcode() == llvm::Instruction::Add) || IsOrEquivalentToAdd(bop))) {
                    if (lIsFirstElementConstVector(bop->getOperand(1))) {
                        ie = llvm::dyn_cast<llvm::InsertElementInst>(bop->getOperand(0));
                    } else if (llvm::isa<llvm::InsertElementInst>(bop->getOperand(1))) {
                        // Or shuffle vector can accept insertelement itself
                        ie = llvm::cast<llvm::InsertElementInst>(bop->getOperand(1));
                    }
                }
            }
            if (ie != nullptr && llvm::isa<llvm::UndefValue>(ie->getOperand(0))) {
                llvm::ConstantInt *ci = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
                Assert(ci);
                if (ci->isZero()) {
                    return ie->getOperand(1);
                }
            }
        }
    }
    return nullptr;
}

bool LLVMExtractVectorInts(llvm::Value *v, int64_t ret[], int *nElts) {
    // Make sure we do in fact have a vector of integer values here
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    Assert(vt != nullptr);
    Assert(llvm::isa<llvm::IntegerType>(vt->getElementType()));

    *nElts = (int)vt->getNumElements();

    if (llvm::isa<llvm::ConstantAggregateZero>(v)) {
        for (int i = 0; i < (int)vt->getNumElements(); ++i) {
            ret[i] = 0;
        }
        return true;
    }

    llvm::ConstantDataVector *cv = llvm::dyn_cast<llvm::ConstantDataVector>(v);
    if (cv == nullptr) {
        return false;
    }

    for (int i = 0; i < (int)cv->getNumElements(); ++i) {
        ret[i] = cv->getElementAsInteger(i);
    }
    return true;
}

/** How lVectorIsLinear() reads the lanes of a value: as they are (None), or
    zero or sign extended, as the extension that it reached the value through
    does. Read as they are, the lanes are linear modulo 2^width: the lanes
    that are on are assumed not to wrap relative to each other, which holds
    for offsets of the width of the address (the lanes that are off are
    handled by lLaneZeroIsExact() in ImproveMemoryOps.cpp). Read extended, an
    add needs nuw or nsw to keep the stride: zext(i + <0, 1, ...>) of an
    unsigned i near 2^32 wraps back to 0.
 */
enum class LaneExt { None, Zero, Sign };

/** The questions that the lane analyses below answer about a vector. */
enum class LaneQuestion {
    Uniform,         ///< lVectorValuesAllEqual(): the lanes are equal
    Linear,          ///< lVectorIsLinear(): the lanes, read with ext, step by param
    QuotientsEqual,  ///< lAllDivBaseEqual(): the lanes divided by param are equal
    LaneZeroAligned, ///< lLaneZeroIsAligned(): lane 0 is a multiple of 2^param
};

/** A phi that a lane analysis assumes answers a question while it checks the
    values that flow into the phi. This is an induction over the iterations of
    the loop: if the values that flow in answer it, given that the phi did in
    the previous iteration, then the phi does. The assumption holds for this
    question only: a phi assumed linear with one stride isn't assumed linear
    with another, or uniform. The analyses call each other and share the
    assumptions, so that a cycle through several of them ends too.
 */
struct PhiAssumption {
    llvm::PHINode *phi;
    LaneQuestion question;
    int64_t param;
    LaneExt ext;
};

/** Returns true if the phi of a is assumed to answer its question. */
static bool lIsAssumed(const std::vector<PhiAssumption> &assumed, const PhiAssumption &a) {
    for (const PhiAssumption &b : assumed) {
        if (b.phi == a.phi && b.question == a.question && b.param == a.param && b.ext == a.ext) {
            return true;
        }
    }
    return false;
}

/** What the lane analyses of one query share: the phis they assume answer
    a question, the answers of lVectorValuesAllEqual() so far, and the number
    of values they may still visit. A value that several operands share, like
    x in x ^ (x << 13), is reached once for each, so a walk without memory
    takes time exponential in the depth of the expression.
    - A no is kept for the whole query: the assumptions only turn answers into
      yes, so a no given under them is a no without them. This holds as long
      as every rule is monotone: a yes of an operand never makes its user a
      no, as no rule answers yes because an operand is not uniform. A no
      because the budget ran out is kept as well, which only loses cases.
    - A yes given under an assumption holds only if the phi answers its
      question. assumedYes lists those, to forget when it doesn't.
    The other questions aren't kept; when the budget runs out, the analyses
    answer no. */
struct LaneWalk {
    std::vector<PhiAssumption> phis;
    llvm::DenseMap<llvm::Value *, bool> uniform;
    std::vector<llvm::Value *> assumedYes;
    unsigned budget = 512;
};

/** Assumes in walk that the phi of a answers its question. Returns the mark
    to pass to lEndAssumption(). */
static size_t lAssume(LaneWalk &walk, const PhiAssumption &a) {
    walk.phis.push_back(a);
    return walk.assumedYes.size();
}

/** Ends the last assumption of walk, given whether its phi answers its
    question. If it doesn't, the uniform answers given since mark may rest on
    it and are forgotten. Returns held. */
static bool lEndAssumption(LaneWalk &walk, size_t mark, bool held) {
    walk.phis.pop_back();
    if (!held) {
        for (size_t i = mark; i < walk.assumedYes.size(); ++i) {
            walk.uniform.erase(walk.assumedYes[i]);
        }
        walk.assumedYes.resize(mark);
    }
    return held;
}

/** Takes one visit from the budget of walk; false if none is left. */
static bool lTakeVisit(LaneWalk &walk) {
    if (walk.budget == 0) {
        return false;
    }
    --walk.budget;
    return true;
}

bool LLVMCastKeepsLanes(llvm::CastInst *cast) {
    llvm::FixedVectorType *from = llvm::dyn_cast<llvm::FixedVectorType>(cast->getOperand(0)->getType());
    llvm::FixedVectorType *to = llvm::dyn_cast<llvm::FixedVectorType>(cast->getType());
    return from != nullptr && to != nullptr && from->getNumElements() == to->getNumElements();
}

static bool lVectorValuesAllEqual(llvm::Value *v, int vectorLength, LaneWalk &walk, llvm::Value **splatValue = nullptr);

static bool lLaneZeroIsAligned(llvm::Value *v, unsigned bits, LaneWalk &walk);

/** Returns the next power of two greater than or equal to the given
    value. */
static int lRoundUpPow2(int v) {
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

/** Try to determine if all of the elements of the given vector value have
    the same value when divided by the given baseValue.  The function
    returns true if this can be determined to be the case, and false
    otherwise.  (This function may fail to identify some cases where it
    does in fact have this property, but should never report a given value
    as being a multiple if it isn't!) The elements are divided as unsigned,
    which gives the same answer for a right shift as signed (an arithmetic
    shift): an element and its unsigned value are 2^N apart, a multiple of
    baseValue, if it is negative, and a negative and a nonnegative element
    have different quotients either way.
 */
static bool lAllDivBaseEqual(llvm::Value *val, int64_t baseValue, int vectorLength, LaneWalk &walk, bool &canAdd) {
    Assert(llvm::isa<llvm::VectorType>(val->getType()));
    // Make sure the base value is a positive power of 2
    Assert(baseValue > 0 && (baseValue & (baseValue - 1)) == 0);
    if (!lTakeVisit(walk)) {
        return false;
    }

    // The easy case
    if (lVectorValuesAllEqual(val, vectorLength, walk)) {
        return true;
    }

    uint64_t base = (uint64_t)baseValue;
    int64_t vecVals[ISPC_MAX_NVEC];
    int nElts = 0;
    if (llvm::isa<llvm::VectorType>(val->getType()) && LLVMExtractVectorInts(val, vecVals, &nElts)) {
        // If we have a vector of compile-time constant integer values,
        // then go ahead and check them directly..
        uint64_t firstDiv = (uint64_t)vecVals[0] / base;
        for (int i = 1; i < nElts; ++i) {
            if (((uint64_t)vecVals[i] / base) != firstDiv) {
                return false;
            }
        }

        return true;
    }

    llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(val);
    if (phi != nullptr) {
        PhiAssumption assumption = {phi, LaneQuestion::QuotientsEqual, baseValue, LaneExt::None};
        if (lIsAssumed(walk.phis, assumption)) {
            return true;
        }

        size_t mark = lAssume(walk, assumption);
        unsigned int numIncoming = phi->getNumIncomingValues();

        // Check all of the incoming values: if all of them pass, then
        // we're good.
        for (unsigned int i = 0; i < numIncoming; ++i) {
            llvm::Value *incoming = phi->getIncomingValue(i);
            bool ca = canAdd;
            bool mult = lAllDivBaseEqual(incoming, baseValue, vectorLength, walk, ca);
            if (mult == false) {
                return lEndAssumption(walk, mark, false);
            }
        }
        return lEndAssumption(walk, mark, true);
    }

    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(val);
    if (bop != nullptr && ((bop->getOpcode() == llvm::Instruction::Add) || IsOrEquivalentToAdd(bop)) &&
        canAdd == true) {
        llvm::Value *op0 = bop->getOperand(0);
        llvm::Value *op1 = bop->getOperand(1);

        // Otherwise we're only going to worry about the following case,
        // which comes up often when looping over SOA data:
        // ashr %val, <constant shift>
        // where %val = add %smear, <0,1,2,3...>
        // and where the maximum of the <0,...> vector in the add is less than
        //   1<<(constant shift),
        // and where %smear is a smear of a value that is a multiple of
        //   baseValue.

        int64_t addConstants[ISPC_MAX_NVEC];
        if (LLVMExtractVectorInts(op1, addConstants, &nElts) == false) {
            return false;
        }
        Assert(nElts == vectorLength);

        // Do all of them give the same value when divided by baseValue?
        uint64_t firstConstDiv = (uint64_t)addConstants[0] / base;
        for (int i = 1; i < vectorLength; ++i) {
            if (((uint64_t)addConstants[i] / base) != firstConstDiv) {
                return false;
            }
        }

        if (lVectorValuesAllEqual(op0, vectorLength, walk) == false) {
            return false;
        }

        // Note that canAdd is a reference parameter; setting this ensures
        // that we don't allow multiple adds in other parts of the chain of
        // dependent values from here.
        canAdd = false;

        // Now we need to figure out the required alignment (in numbers of
        // elements of the underlying type being indexed) of the value to
        // which these integer addConstant[] values are being added to.  We
        // know that we have addConstant[] values that all give the same
        // value when divided by baseValue, but we may need a less-strict
        // alignment than baseValue depending on the actual values.
        //
        // As an example, consider a case where the baseValue alignment is
        // 16, but the addConstants here are <0,1,2,3>.  In that case, the
        // value to which addConstants is added to only needs to be a
        // multiple of 4.  Conversely, if addConstants are <4,5,6,7>, then
        // we need a multiple of 8 to ensure that the final added result
        // will still have the same value for all vector elements when
        // divided by baseValue.
        //
        // All that said, here we need to find the maximum value of any of
        // the addConstants[], mod baseValue.  The alignment must be greater
        // than it: a multiple of the alignment A is at most baseValue - A
        // past a multiple of baseValue, and adding less than A doesn't reach
        // the next one. So we take the next power of 2 above it, which is
        // no greater than baseValue and sometimes less. For baseValue 8 and
        // <0, 4>, a multiple of 4 isn't enough: 4 + 4 is 8, and 4 / 8 isn't
        // 8 / 8.
        //
        // The requiredAlignment computation below is done in int; if baseValue
        // is large enough that (addConstants[i] % baseValue) could overflow
        // int, the alignment could be corrupted and produce a false-positive
        // equality, so conservatively give up.
        if (baseValue > INT_MAX) {
            return false;
        }
        int maxMod = int((uint64_t)addConstants[0] % base);
        for (int i = 1; i < vectorLength; ++i) {
            maxMod = std::max(maxMod, int((uint64_t)addConstants[i] % base));
        }
        int requiredAlignment = lRoundUpPow2(maxMod + 1);

        // op0 is uniform, so all its lanes are multiples of the alignment if
        // lane 0 is.
        return lLaneZeroIsAligned(op0, llvm::Log2_32(requiredAlignment), walk);
    }
    // TODO: could handle mul by a vector of equal constant integer values
    // and the like here and adjust the 'baseValue' value when it evenly
    // divides, but unclear if it's worthwhile...

    return false;
}

/** Given a vector shift right of some value by some amount, try to
    determine if all of the elements of the final result have the same
    value (i.e. whether the high bits are all equal, disregarding the low
    bits that are shifted out.)  Returns true if so, and false otherwise.
 */
static bool lVectorShiftRightAllEqual(llvm::Value *val, llvm::Value *shift, int vectorLength, LaneWalk &walk) {
    // Are we shifting all elements by a compile-time constant amount?  If
    // not, give up.
    int64_t shiftAmount[ISPC_MAX_NVEC];
    int nElts = 0;
    if (LLVMExtractVectorInts(shift, shiftAmount, &nElts) == false) {
        return false;
    }
    Assert(nElts == vectorLength);

    // Is it the same amount for all elements?
    for (int i = 0; i < vectorLength; ++i) {
        if (shiftAmount[i] != shiftAmount[0]) {
            return false;
        }
    }

    // Now see if the value divided by (1 << shift) can be determined to
    // have the same value for all vector elements.  The shift amount must be
    // within the operand's bit width (a shift at or beyond it is undefined in
    // LLVM) and small enough that the power-of-two divisor fits in a positive
    // int64_t.  Otherwise we can't form a valid divisor, so conservatively
    // give up.
    unsigned int bitWidth = val->getType()->getScalarSizeInBits();
    if (shiftAmount[0] < 0 || (uint64_t)shiftAmount[0] >= bitWidth || shiftAmount[0] >= 63) {
        return false;
    }
    int64_t pow2 = (int64_t)1 << shiftAmount[0];
    bool canAdd = true;
    bool eq = lAllDivBaseEqual(val, pow2, vectorLength, walk, canAdd);
    return eq;
}

/** The answer of lVectorValuesAllEqual() for a value that walk hasn't
    answered yet. */
static bool lComputeVectorValuesAllEqual(llvm::Value *v, int vectorLength, LaneWalk &walk, llvm::Value **splatValue) {
    if (!lTakeVisit(walk)) {
        return false;
    }

    if (llvm::isa<llvm::ConstantAggregateZero>(v)) {
        if (splatValue) {
            llvm::ConstantAggregateZero *caz = llvm::dyn_cast<llvm::ConstantAggregateZero>(v);
            *splatValue = caz->getSequentialElement();
        }
        return true;
    }

    llvm::ConstantVector *cv = llvm::dyn_cast<llvm::ConstantVector>(v);
    if (cv != nullptr) {
        llvm::Value *splat = cv->getSplatValue();
        if (splat != nullptr && splatValue) {
            *splatValue = splat;
        }
        return (splat != nullptr);
    }

    llvm::ConstantDataVector *cdv = llvm::dyn_cast<llvm::ConstantDataVector>(v);
    if (cdv != nullptr) {
        llvm::Value *splat = cdv->getSplatValue();
        if (splat != nullptr && splatValue) {
            *splatValue = splat;
        }
        return (splat != nullptr);
    }

    // Handle ConstantFP with vector type (LLVM can represent FP vector splats this way)
    if (llvm::ConstantFP *cfp = llvm::dyn_cast<llvm::ConstantFP>(v)) {
        if (llvm::isa<llvm::FixedVectorType>(cfp->getType())) {
            // ConstantFP with vector type is always a splat by construction
            if (splatValue) {
                llvm::Type *elementType = llvm::cast<llvm::FixedVectorType>(cfp->getType())->getElementType();
                *splatValue = llvm::ConstantFP::get(elementType, cfp->getValueAPF());
            }
            return true;
        }
    }

    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (bop != nullptr) {
        // Easy case: both operands are all equal -> return true
        if (lVectorValuesAllEqual(bop->getOperand(0), vectorLength, walk) &&
            lVectorValuesAllEqual(bop->getOperand(1), vectorLength, walk)) {
            return true;
        }

        // If it's a shift, take a special path that tries to check if the
        // high (surviving) bits of the values are equal.
        if (bop->getOpcode() == llvm::Instruction::AShr || bop->getOpcode() == llvm::Instruction::LShr) {
            return lVectorShiftRightAllEqual(bop->getOperand(0), bop->getOperand(1), vectorLength, walk);
        }

        return false;
    }

    llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v);
    if (cast != nullptr) {
        return LLVMCastKeepsLanes(cast) && lVectorValuesAllEqual(cast->getOperand(0), vectorLength, walk);
    }

    llvm::InsertElementInst *ie = llvm::dyn_cast<llvm::InsertElementInst>(v);
    if (ie != nullptr) {
        return (LLVMFlattenInsertChain(ie, vectorLength) != nullptr);
    }

    llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(v);
    if (phi) {
        PhiAssumption assumption = {phi, LaneQuestion::Uniform, 0, LaneExt::None};
        if (lIsAssumed(walk.phis, assumption)) {
            return true;
        }

        size_t mark = lAssume(walk, assumption);

        unsigned int numIncoming = phi->getNumIncomingValues();
        // Check all of the incoming values: if all of them are all equal,
        // then we're good.
        for (unsigned int i = 0; i < numIncoming; ++i) {
            if (!lVectorValuesAllEqual(phi->getIncomingValue(i), vectorLength, walk)) {
                return lEndAssumption(walk, mark, false);
            }
        }

        return lEndAssumption(walk, mark, true);
    }

    if (llvm::isa<llvm::UndefValue>(v)) {
        // ?
        return false;
    }

    Assert(!llvm::isa<llvm::Constant>(v));

    if (llvm::isa<llvm::CallInst>(v) || llvm::isa<llvm::LoadInst>(v) || !llvm::isa<llvm::Instruction>(v)) {
        return false;
    }

    llvm::ShuffleVectorInst *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(v);
    if (shuffle != nullptr) {
        llvm::Value *indices = shuffle->getShuffleMaskForBitcode();

        if (lVectorValuesAllEqual(indices, vectorLength, walk)) {
            // The easy case--just a smear of the same element across the
            // whole vector.
            return true;
        }

        // TODO: handle more general cases?
        return false;
    }

    return false;
}

static bool lVectorValuesAllEqual(llvm::Value *v, int vectorLength, LaneWalk &walk, llvm::Value **splatValue) {
    if (vectorLength == 1) {
        return true;
    }
    // The splat value isn't kept: a query that asks for it computes it.
    if (splatValue == nullptr) {
        auto known = walk.uniform.find(v);
        if (known != walk.uniform.end()) {
            return known->second;
        }
    }
    bool equal = lComputeVectorValuesAllEqual(v, vectorLength, walk, splatValue);
    walk.uniform[v] = equal;
    if (equal && !walk.phis.empty()) {
        walk.assumedYes.push_back(v);
    }
    return equal;
}

/** Tests to see if all of the elements of the vector in the 'v' parameter
    are equal.  This is a conservative test and may return false for arrays
    where the values are actually all equal.
*/
bool LLVMVectorValuesAllEqual(llvm::Value *v, llvm::Value **splat) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    Assert(vt != nullptr);
    int vectorLength = vt->getNumElements();

    LaneWalk walk;
    bool equal = lVectorValuesAllEqual(v, vectorLength, walk, splat);

    Debug(SourcePos(), "LLVMVectorValuesAllEqual(%s) -> %s.", v->getName().str().c_str(), equal ? "true" : "false");
    if (g->debugPrint) {
        LLVMDumpValue(v);
    }

    return equal;
}

/** Tests to see if a binary operator has an OR which is equivalent to an ADD.*/
bool IsOrEquivalentToAdd(llvm::Value *op) {
    bool isEq = false;
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(op);
    if (bop != nullptr && bop->getOpcode() == llvm::Instruction::Or) {
        // Special case when A+B --> A|B transformation is triggered
        // We need to prove that A|B == A+B
        llvm::Module *module = bop->getParent()->getParent()->getParent();
        llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
        // First try bit analysis
        bool noCommonBits = haveNoCommonBitsSet(op0, op1, module->getDataLayout());

        // LLVM disjoint attribute was introduced in LLVM 18
        // If bit analysis fails, check if compiler marked this as disjoint
        if (!noCommonBits) {
            if (llvm::PossiblyDisjointInst *disjointInst = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bop)) {
                if (disjointInst->isDisjoint()) {
                    noCommonBits = true;
                }
            }
        }
        if (noCommonBits) {
            isEq = true;
        }
    }
    return isEq;
}

static bool lVectorIsLinear(llvm::Value *v, int vectorLength, int stride, LaneExt ext, LaneWalk &walk);

/** The value of the constant lane c read with ext. */
static int64_t lLaneValue(llvm::ConstantInt *c, LaneExt ext) {
    return ext == LaneExt::Zero ? (int64_t)c->getZExtValue() : c->getSExtValue();
}

/** Given a vector of compile-time constant integer values, test to see if
    they are a linear sequence of constant integers starting from an
    arbirary value but then having a step of value "stride" between
    elements. The elements are read with ext: <-4, -3, ..., 3> of i8 is
    linear sign extended, but zero extended it is 252..255, 0..3.
 */
static bool lVectorIsLinearConstantInts(llvm::ConstantDataVector *cv, int vectorLength, int stride, LaneExt ext) {
    // Flatten the vector out into the elements array
    llvm::SmallVector<llvm::Constant *, ISPC_MAX_NVEC> elements;
    for (int i = 0; i < (int)cv->getNumElements(); ++i) {
        elements.push_back(cv->getElementAsConstant(i));
    }
    Assert((int)elements.size() == vectorLength);

    llvm::ConstantInt *ci = llvm::dyn_cast<llvm::ConstantInt>(elements[0]);
    if (ci == nullptr) {
        // Not a vector of integers
        return false;
    }

    int64_t prevVal = lLaneValue(ci, ext);

    // For each element in the array, see if it is both a ConstantInt and
    // if the difference between it and the value of the previous element
    // is stride.  If not, fail.
    for (int i = 1; i < vectorLength; ++i) {
        ci = llvm::dyn_cast<llvm::ConstantInt>(elements[i]);
        if (ci == nullptr) {
            return false;
        }

        int64_t nextVal = lLaneValue(ci, ext);
        if (prevVal + stride != nextVal) {
            return false;
        }

        prevVal = nextVal;
    }
    return true;
}

/** Returns true if the lanes of the operand of a zext nneg may be read as
    they are: those that aren't poison are in [0, 2^(n - 1)), so lanes that
    are equal modulo 2^n to lanes with the stride are those lanes, if they
    differ by less than 2^(n - 1).
 */
static bool lNonNegLanesReadAsTheyAre(llvm::CastInst *zext, int vectorLength, int stride) {
    unsigned bits = zext->getSrcTy()->getScalarSizeInBits();
    uint64_t span = (uint64_t)std::abs((int64_t)stride) * (uint64_t)(vectorLength - 1);
    return bits > 63 || span < (uint64_t(1) << (bits - 1));
}

/** LLVMFoldToConstant() of v, with the values that it has folded, or failed
    to, so that a value that several operands share is folded once.
 */
static llvm::Constant *lFoldToConstant(llvm::Value *v, llvm::DenseMap<llvm::Value *, llvm::Constant *> &folded,
                                       int depth) {
    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
        return c;
    }
    llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (inst == nullptr || llvm::isa<llvm::PHINode>(inst) || inst->hasPoisonGeneratingAnnotations() || depth > 8) {
        return nullptr;
    }
    auto [it, inserted] = folded.try_emplace(inst, nullptr);
    if (!inserted) {
        return it->second;
    }
    llvm::SmallVector<llvm::Constant *, 4> ops;
    for (llvm::Value *op : inst->operands()) {
        llvm::Constant *c = lFoldToConstant(op, folded, depth + 1);
        if (c == nullptr) {
            return nullptr;
        }
        ops.push_back(c);
    }
    llvm::Constant *c = llvm::ConstantFoldInstOperands(inst, ops, inst->getModule()->getDataLayout());
    folded[inst] = c;
    return c;
}

llvm::Constant *LLVMFoldToConstant(llvm::Value *v) {
    llvm::DenseMap<llvm::Value *, llvm::Constant *> folded;
    return lFoldToConstant(v, folded, 0);
}

/** Returns true if lane 0 of v is a multiple of 2^bits, modulo the width of
    v. For a vector that lVectorIsLinear() reads as it is, this is lane 0 of
    the line that the lanes that aren't poison are on: the flags that make a
    lane poison don't change its value modulo 2^bits.
 */
static bool lLaneZeroIsAligned(llvm::Value *v, unsigned bits, LaneWalk &walk) {
    if (bits == 0) {
        return true;
    }
    if (bits > v->getType()->getScalarSizeInBits() || !lTakeVisit(walk)) {
        return false;
    }
    if (llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(v)) {
        llvm::Constant *first = c->getType()->isVectorTy() ? c->getAggregateElement(0u) : c;
        llvm::ConstantInt *lane0 = llvm::dyn_cast_or_null<llvm::ConstantInt>(first);
        return lane0 != nullptr && lane0->getValue().countr_zero() >= bits;
    }
    if (llvm::isa<llvm::InsertElementInst>(v) || llvm::isa<llvm::ShuffleVectorInst>(v)) {
        // The lanes hold one value where they are defined, but a lane may be
        // poison where the others aren't, like add nuw in lane 0 and add in
        // the others. Known bits hold only where a value is defined, so every
        // lane that isn't a poison constant is checked.
        unsigned lanes = llvm::cast<llvm::FixedVectorType>(v->getType())->getNumElements();
        llvm::Value *checked = nullptr;
        for (unsigned i = 0; i < lanes; ++i) {
            llvm::Value *lane = llvm::findScalarElement(v, i);
            if (lane == nullptr) {
                return false;
            }
            if (lane == checked || llvm::isa<llvm::UndefValue>(lane)) {
                continue;
            }
            if (llvm::computeKnownBits(lane, *g->target->getDataLayout()).countMinTrailingZeros() < bits) {
                return false;
            }
            checked = lane;
        }
        return checked != nullptr;
    }
    if (llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        PhiAssumption assumption = {phi, LaneQuestion::LaneZeroAligned, bits, LaneExt::None};
        if (lIsAssumed(walk.phis, assumption)) {
            return true;
        }
        size_t mark = lAssume(walk, assumption);
        bool aligned =
            llvm::all_of(phi->incoming_values(), [&](llvm::Value *in) { return lLaneZeroIsAligned(in, bits, walk); });
        return lEndAssumption(walk, mark, aligned);
    }
    if (llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
        bool extendsOrTruncates =
            llvm::isa<llvm::ZExtInst>(cast) || llvm::isa<llvm::SExtInst>(cast) || llvm::isa<llvm::TruncInst>(cast);
        return extendsOrTruncates && lLaneZeroIsAligned(cast->getOperand(0), bits, walk);
    }
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (bop == nullptr) {
        return false;
    }
    llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
    switch (bop->getOpcode()) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
        return lLaneZeroIsAligned(op0, bits, walk) && lLaneZeroIsAligned(op1, bits, walk);
    case llvm::Instruction::Or:
        return IsOrEquivalentToAdd(bop) && lLaneZeroIsAligned(op0, bits, walk) && lLaneZeroIsAligned(op1, bits, walk);
    case llvm::Instruction::Shl:
    case llvm::Instruction::Mul: {
        llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(op1);
        llvm::ConstantInt *splat =
            c != nullptr ? llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getSplatValue()) : nullptr;
        if (splat == nullptr) {
            return false;
        }
        uint64_t shift = bop->getOpcode() == llvm::Instruction::Shl ? splat->getZExtValue()
                                                                    : (uint64_t)splat->getValue().countr_zero();
        return shift >= bits || lLaneZeroIsAligned(op0, bits - (unsigned)shift, walk);
    }
    default:
        return false;
    }
}

/** Returns true if the lanes of src, the operand of a zext or a sext, may be
    read as they are because they can't wrap between lanes: they step by a
    positive stride from a lane 0 that is a multiple of 2^k, and span less
    than 2^k. The lanes then lie in one block of 2^k values, and a sext wraps
    only at multiples of 2^(n - 1), a zext only at multiples of 2^n. This is
    the case of a foreach index, which starts each full iteration at a
    multiple of the gang size.
 */
static bool lAlignedLanesReadAsTheyAre(llvm::CastInst *ext, int vectorLength, int stride, LaneWalk &walk) {
    if (stride <= 0) {
        return false;
    }
    llvm::Value *src = ext->getOperand(0);
    unsigned srcBits = src->getType()->getScalarSizeInBits();
    uint64_t span = (uint64_t)stride * (uint64_t)(vectorLength - 1);
    unsigned bits = llvm::Log2_64_Ceil(span + 1);
    unsigned limit = llvm::isa<llvm::SExtInst>(ext) ? srcBits - 1 : srcBits;
    return bits <= limit && lLaneZeroIsAligned(src, bits, walk) &&
           lVectorIsLinear(src, vectorLength, stride, LaneExt::None, walk);
}

/** Returns true if the lanes of bop, an add, sub, mul, shl or an or that is an
    add, read with ext are those of its operands read with ext and combined:
    zext(a + b) is zext(a) + zext(b) if the narrow add doesn't wrap, which nuw
    guarantees, and sext(a + b) is sext(a) + sext(b) with nsw. A disjoint or
    wraps neither way. The flags make the lanes that would wrap poison, which
    lanes that are on aren't. Values read as they are (None) need no flags.
 */
static bool lExtendsLaneByLane(llvm::BinaryOperator *bop, LaneExt ext) {
    if (ext == LaneExt::None) {
        return true;
    }
    return bop->getOpcode() == llvm::Instruction::Or ? IsOrEquivalentToAdd(bop)
           : ext == LaneExt::Zero                    ? bop->hasNoUnsignedWrap()
                                                     : bop->hasNoSignedWrap();
}

/** Checks to see if (op0 * op1) is a linear vector where the result is a
    vector with values that increase by stride.
 */
static bool lCheckMulForLinear(llvm::Value *op0, llvm::Value *op1, int vectorLength, int stride, LaneExt ext,
                               LaneWalk &walk) {
    // Is the first operand a constant integer value splatted across all of
    // the lanes? Handle both ConstantDataVector and ConstantVector.
    llvm::Constant *cv = llvm::dyn_cast<llvm::Constant>(op0);
    if (cv == nullptr) {
        return false;
    }

    llvm::Constant *csplat = cv->getSplatValue();
    if (csplat == nullptr) {
        return false;
    }

    llvm::ConstantInt *splat = llvm::dyn_cast<llvm::ConstantInt>(csplat);
    if (splat == nullptr) {
        return false;
    }

    // If the splat value doesn't evenly divide the stride we're looking
    // for, there's no way that we can get the linear sequence we're
    // looking for. Use absolute value to handle negative strides.
    int64_t splatVal = lLaneValue(splat, ext);
    int64_t absStride = std::abs(stride);
    if (splatVal == 0 || splatVal > absStride || (absStride % splatVal) != 0) {
        return false;
    }

    // Check to see if the other operand is a linear vector with stride
    // given by stride/splatVal (preserving the sign of stride).
    return lVectorIsLinear(op1, vectorLength, (int)(stride / splatVal), ext, walk);
}

/** Checks to see if (op0 << op1) is a linear vector where the result is a
    vector with values that increase by stride.
 */
static bool lCheckShlForLinear(llvm::Value *op0, llvm::Value *op1, int vectorLength, int stride, LaneExt ext,
                               LaneWalk &walk) {
    // Is the second operand a constant integer value splatted across all of
    // the lanes? Handle both ConstantDataVector and ConstantVector.
    llvm::Constant *cv = llvm::dyn_cast<llvm::Constant>(op1);
    if (cv == nullptr) {
        return false;
    }

    llvm::Constant *csplat = cv->getSplatValue();
    if (csplat == nullptr) {
        return false;
    }

    llvm::ConstantInt *splat = llvm::dyn_cast<llvm::ConstantInt>(csplat);
    if (splat == nullptr) {
        return false;
    }

    // If (1 << the splat value) doesn't evenly divide the stride we're
    // looking for, there's no way that we can get the linear sequence
    // we're looking for. Use absolute value to handle negative strides.
    // Guard against negative shifts (UB) and shifts >= 63 which would make
    // equivalentMul negative (1LL << 63 = INT64_MIN).
    int64_t shiftVal = splat->getSExtValue();
    if (shiftVal < 0 || shiftVal >= 63) {
        return false;
    }
    int64_t equivalentMul = (1LL << shiftVal);
    int64_t absStride = std::abs(stride);
    if (equivalentMul > absStride || (absStride % equivalentMul) != 0) {
        return false;
    }

    // Check to see if the first operand is a linear vector with stride
    // given by stride/equivalentMul (preserving the sign of stride).
    return lVectorIsLinear(op0, vectorLength, (int)(stride / equivalentMul), ext, walk);
}

/** Given (op0 AND op1), try and see if we can determine if the result is a
    linear sequence with a step of "stride" between values.  Returns true
    if so and false otherwise.  This pattern comes up when accessing SOA
    data.
 */
static bool lCheckAndForLinear(llvm::Value *op0, llvm::Value *op1, int vectorLength, int stride, LaneWalk &walk) {
    // Require op1 to be a compile-time constant
    int64_t maskValue[ISPC_MAX_NVEC];
    int nElts = 0;
    if (LLVMExtractVectorInts(op1, maskValue, &nElts) == false) {
        return false;
    }
    Assert(nElts == vectorLength);

    // Is op1 a smear of the same value across all lanes?  Give up if not.
    for (int i = 1; i < vectorLength; ++i) {
        if (maskValue[i] != maskValue[0]) {
            return false;
        }
    }

    // If the op1 value isn't power of 2 minus one, then also give up. A
    // negative mask or INT64_MAX has no such power of 2 as an int64_t.
    if (maskValue[0] < 0 || maskValue[0] == INT64_MAX) {
        return false;
    }
    int64_t maskPlusOne = maskValue[0] + 1;
    bool isPowTwo = (maskPlusOne & (maskPlusOne - 1)) == 0;
    if (isPowTwo == false) {
        return false;
    }

    // The case we'll covert here is op0 being a linear vector with desired
    // stride, and where all of the values of op0, when divided by
    // maskPlusOne, have the same value.
    if (lVectorIsLinear(op0, vectorLength, stride, LaneExt::None, walk) == false) {
        return false;
    }

    bool canAdd = true;
    bool isMult = lAllDivBaseEqual(op0, maskPlusOne, vectorLength, walk, canAdd);
    return isMult;
}

/** Tests whether the lanes of v, read with ext, are linear with the given
    stride. The lanes of a value reached through a zext or sext are read
    extended, and an operation on them must not wrap in the narrow type, so
    that its extension is the operation on the extended operands. For
    example, (uint8)(250 + programIndex) is 250..255, 0, 1, and its zext
    isn't linear. With nuw or nsw it is linear where it isn't poison
    (lExtendsLaneByLane()).
 */
static bool lVectorIsLinear(llvm::Value *v, int vectorLength, int stride, LaneExt ext, LaneWalk &walk) {
    if (!lTakeVisit(walk)) {
        return false;
    }
    // First try the easy case: if the values are all just constant
    // integers and have the expected stride between them, then we're done.
    llvm::ConstantDataVector *cv = llvm::dyn_cast<llvm::ConstantDataVector>(v);
    if (cv != nullptr) {
        return lVectorIsLinearConstantInts(cv, vectorLength, stride, ext);
    }

    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (bop != nullptr) {
        llvm::Value *op0 = bop->getOperand(0), *op1 = bop->getOperand(1);
        if (llvm::ConstantDataVector *folded =
                llvm::dyn_cast_or_null<llvm::ConstantDataVector>(LLVMFoldToConstant(bop))) {
            return lVectorIsLinearConstantInts(folded, vectorLength, stride, ext);
        }
        if ((bop->getOpcode() == llvm::Instruction::Add) || IsOrEquivalentToAdd(bop)) {
            if (!lExtendsLaneByLane(bop, ext)) {
                return false;
            }
            // There are two cases to check if we have an add:
            //
            // programIndex + unif -> ascending linear seqeuence
            // unif + programIndex -> ascending linear sequence
            if (lVectorIsLinear(op0, vectorLength, stride, ext, walk) &&
                lVectorValuesAllEqual(op1, vectorLength, walk)) {
                return true;
            }
            return lVectorValuesAllEqual(op0, vectorLength, walk) &&
                   lVectorIsLinear(op1, vectorLength, stride, ext, walk);
        } else if (bop->getOpcode() == llvm::Instruction::Sub) {
            if (!lExtendsLaneByLane(bop, ext)) {
                return false;
            }
            // For subtraction, we match two patterns:
            // programIndex - unif -> ascending linear sequence (positive stride)
            if (lVectorIsLinear(op0, vectorLength, stride, ext, walk) &&
                lVectorValuesAllEqual(op1, vectorLength, walk)) {
                return true;
            }
            // unif - programIndex -> descending linear sequence (negative stride)
            // This enables optimization of backward memory access patterns like dst[size-1-i]
            return lVectorValuesAllEqual(op0, vectorLength, walk) &&
                   lVectorIsLinear(op1, vectorLength, -stride, ext, walk);
        } else if (bop->getOpcode() == llvm::Instruction::Mul) {
            if (!lExtendsLaneByLane(bop, ext)) {
                return false;
            }
            // Multiplies are a bit trickier, so are handled in a separate
            // function.
            return lCheckMulForLinear(op0, op1, vectorLength, stride, ext, walk) ||
                   lCheckMulForLinear(op1, op0, vectorLength, stride, ext, walk);
        } else if (bop->getOpcode() == llvm::Instruction::Shl) {
            if (!lExtendsLaneByLane(bop, ext)) {
                return false;
            }
            // Sometimes multiplies come in as shift lefts (especially in
            // LLVM 3.4+).
            return lCheckShlForLinear(op0, op1, vectorLength, stride, ext, walk);
        } else if (bop->getOpcode() == llvm::Instruction::And && ext == LaneExt::None) {
            // Special case for some AND-related patterns that come up when
            // looping over SOA data
            return lCheckAndForLinear(op0, op1, vectorLength, stride, walk);
        } else {
            return false;
        }
    }

    llvm::CastInst *ci = llvm::dyn_cast<llvm::CastInst>(v);
    if (ci != nullptr) {
        // An integer cast keeps the sequence; a conversion through floating
        // point may round it, like (int)(float16)(b + programIndex).
        if (!LLVMCastKeepsLanes(ci) ||
            (ci->getOpcode() != llvm::Instruction::SExt && ci->getOpcode() != llvm::Instruction::ZExt &&
             ci->getOpcode() != llvm::Instruction::Trunc)) {
            return false;
        }
        llvm::Value *src = ci->getOperand(0);
        bool isZExt = ci->getOpcode() == llvm::Instruction::ZExt;
        bool isSExt = ci->getOpcode() == llvm::Instruction::SExt;
        if (isZExt || isSExt) {
            // The lanes of src are read extended from here on, whatever
            // their width: a signed 32-bit value may come from a trunc or
            // from unsigned arithmetic, so only nsw shows that it doesn't
            // wrap (the frontend sets it as --no-wrap-signed-int allows). A
            // sext of a zext is the zext, as its top bit is 0, but a zext of a
            // sext is neither. The lanes of a zext nneg that aren't poison
            // are non-negative, so it is both a zext and a sext of them, and
            // either reading gives the stride; so does reading them as they
            // are, if they differ by little.
            if (ext == LaneExt::Zero && isSExt) {
                return false;
            }
            if (isZExt && ci->hasNonNeg()) {
                if (lNonNegLanesReadAsTheyAre(ci, vectorLength, stride)) {
                    return lVectorIsLinear(src, vectorLength, stride, LaneExt::None, walk);
                }
                return lVectorIsLinear(src, vectorLength, stride, LaneExt::Sign, walk) ||
                       lVectorIsLinear(src, vectorLength, stride, LaneExt::Zero, walk);
            }
            LaneExt srcExt = isSExt ? LaneExt::Sign : LaneExt::Zero;
            return lVectorIsLinear(src, vectorLength, stride, srcExt, walk) ||
                   lAlignedLanesReadAsTheyAre(ci, vectorLength, stride, walk);
        }
        // A trunc of a value read extended wraps. Otherwise the lanes are
        // read as they are.
        if (ext != LaneExt::None) {
            return false;
        }
        return lVectorIsLinear(src, vectorLength, stride, ext, walk);
    }

    if (llvm::isa<llvm::CallInst>(v) || llvm::isa<llvm::LoadInst>(v)) {
        return false;
    }

    llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(v);
    if (phi != nullptr) {
        PhiAssumption assumption = {phi, LaneQuestion::Linear, stride, ext};
        if (lIsAssumed(walk.phis, assumption)) {
            return true;
        }

        size_t mark = lAssume(walk, assumption);

        unsigned int numIncoming = phi->getNumIncomingValues();
        // Check all of the incoming values: if all of them are linear with
        // this stride, then we're good.
        for (unsigned int i = 0; i < numIncoming; ++i) {
            if (!lVectorIsLinear(phi->getIncomingValue(i), vectorLength, stride, ext, walk)) {
                return lEndAssumption(walk, mark, false);
            }
        }

        return lEndAssumption(walk, mark, true);
    }

    // TODO: is any reason to worry about these?
    if (llvm::isa<llvm::InsertElementInst>(v)) {
        return false;
    }

    // TODO: we could also handle shuffles, but we haven't yet seen any
    // cases where doing so would detect cases where actually have a linear
    // vector.
    llvm::ShuffleVectorInst *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(v);
    if (shuffle != nullptr) {
        return false;
    }

    return false;
}

/** Given vector of integer-typed values, see if the elements of the array
    have a step of 'stride' between their values.  This function tries to
    handle as many possibilities as possible, including things like all
    elements equal to some non-constant value plus an integer offset, etc.
*/
bool LLVMVectorIsLinear(llvm::Value *v, int stride) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    Assert(vt != nullptr);
    int vectorLength = vt->getNumElements();

    LaneWalk walk;
    bool linear = lVectorIsLinear(v, vectorLength, stride, LaneExt::None, walk);
    Debug(SourcePos(), "LLVMVectorIsLinear(%s) -> %s.", v->getName().str().c_str(), linear ? "true" : "false");
    if (g->debugPrint) {
        LLVMDumpValue(v);
    }

    return linear;
}

static void lDumpValue(llvm::Value *v, std::set<llvm::Value *> &done) {
    if (done.find(v) != done.end()) {
        return;
    }

    llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (done.size() > 0 && inst == nullptr) {
        return;
    }

    fprintf(stderr, "  ");
    v->print(llvm::errs());
    done.insert(v);

    if (inst == nullptr) {
        return;
    }

    for (unsigned i = 0; i < inst->getNumOperands(); ++i) {
        lDumpValue(inst->getOperand(i), done);
    }
}

void LLVMDumpValue(llvm::Value *v) {
    std::set<llvm::Value *> done;
    lDumpValue(v, done);
    fprintf(stderr, "----\n");
}

static llvm::Value *lExtractFirstVectorElement(llvm::Value *v, llvm::DenseMap<llvm::Value *, llvm::Value *> &extracted);

/** Builds lane 0 of v as a scalar, from the lane 0 of its operands that
    lExtractFirstVectorElement() gives. */
static llvm::Value *lBuildFirstVectorElement(llvm::Value *v, llvm::DenseMap<llvm::Value *, llvm::Value *> &extracted) {
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType());
    Assert(vt != nullptr);

    // First, handle various constant types; do the extraction manually, as
    // appropriate.
    if (llvm::isa<llvm::ConstantAggregateZero>(v) == true) {
        return llvm::Constant::getNullValue(vt->getElementType());
    }
    if (llvm::ConstantVector *cv = llvm::dyn_cast<llvm::ConstantVector>(v)) {
        return cv->getOperand(0);
    }
    if (llvm::ConstantDataVector *cdv = llvm::dyn_cast<llvm::ConstantDataVector>(v)) {
        return cdv->getElementAsConstant(0);
    }
    // Handle ConstantFP with vector type (LLVM can represent FP vector splats this way)
    if (llvm::ConstantFP *cfp = llvm::dyn_cast<llvm::ConstantFP>(v)) {
        if (llvm::isa<llvm::FixedVectorType>(cfp->getType())) {
            llvm::Type *elementType = llvm::cast<llvm::FixedVectorType>(cfp->getType())->getElementType();
            return llvm::ConstantFP::get(elementType, cfp->getValueAPF());
        }
    }

    // Function argument value is neither constant nor instruction result, so generate
    // extractelement %value, 0 in the start of function.
    if (llvm::Argument *arg = llvm::dyn_cast<llvm::Argument>(v)) {
        llvm::Function *func = arg->getParent();
        Assert(func != nullptr);
        llvm::BasicBlock &bb = func->getEntryBlock();
        llvm::BasicBlock::iterator insertPoint = bb.getFirstInsertionPt();
        return llvm::ExtractElementInst::Create(v, LLVMInt32(0), "first_elt",
                                                ISPC_INSERTION_POINT_ITERATOR(insertPoint));
    }

    // Otherwise, all that we should have at this point is an instruction
    // of some sort
    Assert(llvm::isa<llvm::Constant>(v) == false);
    Assert(llvm::isa<llvm::Instruction>(v) == true);

    std::string newName = v->getName().str() + std::string(".elt0");

    // Rewrite regular binary operators and casts to the scalarized
    // equivalent.
    llvm::BinaryOperator *bop = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (bop != nullptr) {
        llvm::Value *v0 = lExtractFirstVectorElement(bop->getOperand(0), extracted);
        llvm::Value *v1 = lExtractFirstVectorElement(bop->getOperand(1), extracted);
        Assert(v0 != nullptr);
        Assert(v1 != nullptr);
        // Note that the new binary operator is inserted immediately before
        // the previous vector one
        // Overcaution measures: copy flags from the original instruction only
        // if --wrap-signed-int is disabled (this is the source of the nsw
        // flags we want to transfer to the new instruction)
        if (!g->wrapSignedInt) {
            return llvm::BinaryOperator::CreateWithCopiedFlags(bop->getOpcode(), v0, v1, bop, newName,
                                                               ISPC_INSERTION_POINT_INSTRUCTION(bop));
        } else {
            return llvm::BinaryOperator::Create(bop->getOpcode(), v0, v1, newName,
                                                ISPC_INSERTION_POINT_INSTRUCTION(bop));
        }
    }

    // A cast that changes the number of lanes is extracted from below.
    llvm::CastInst *cast = llvm::dyn_cast<llvm::CastInst>(v);
    if (cast != nullptr && LLVMCastKeepsLanes(cast)) {
        llvm::Value *v = lExtractFirstVectorElement(cast->getOperand(0), extracted);
        // Similarly, the equivalent scalar cast instruction goes right
        // before the vector cast
        return llvm::CastInst::Create(cast->getOpcode(), v, vt->getElementType(), newName,
                                      ISPC_INSERTION_POINT_INSTRUCTION(cast));
    }

    llvm::PHINode *phi = llvm::dyn_cast<llvm::PHINode>(v);
    if (phi != nullptr) {
        // For PHI notes, recursively scalarize them.
        // We need to create the new scalar PHI node immediately, though,
        // and put it in the map<>, so that if we come back to this node
        // via a recursive lExtractFirstVectorElement() call, then we can
        // return the pointer and not get stuck in an infinite loop.
        //
        // The insertion point for the new phi node also has to be the
        // start of the bblock of the original phi node.

        llvm::BasicBlock::iterator phiInsertPos = phi->getParent()->begin();
        llvm::PHINode *scalarPhi = llvm::PHINode::Create(vt->getElementType(), phi->getNumIncomingValues(), newName,
                                                         ISPC_INSERTION_POINT_ITERATOR(phiInsertPos));
        extracted[phi] = scalarPhi;

        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            llvm::Value *v = lExtractFirstVectorElement(phi->getIncomingValue(i), extracted);
            scalarPhi->addIncoming(v, phi->getIncomingBlock(i));
        }

        return scalarPhi;
    }

    // We should consider "shuffle" case and "insertElement" case separately.
    // For example we can have shuffle(mul, undef, zero) but function
    // "LLVMFlattenInsertChain" can handle only case shuffle(insertElement, undef, zero).
    // Also if we have insertElement under shuffle we will handle it the next call of
    // "lExtractFirstVectorElement" function.
    if (llvm::isa<llvm::ShuffleVectorInst>(v)) {
        llvm::ShuffleVectorInst *shuf = llvm::dyn_cast<llvm::ShuffleVectorInst>(v);
        Assert(shuf);
        llvm::Value *indices = shuf->getShuffleMaskForBitcode();
        if (llvm::isa<llvm::ConstantAggregateZero>(indices)) {
            return lExtractFirstVectorElement(shuf->getOperand(0), extracted);
        }
    }

    // If we have a chain of insertelement instructions, then we can just
    // grab the value inserted in lane 0, or that of the vector the chain
    // starts from. If it can't be found, lane 0 is extracted below.
    if (llvm::isa<llvm::InsertElementInst>(v)) {
        if (llvm::Value *first = llvm::findScalarElement(v, 0)) {
            return first;
        }
    }

    // Worst case, for everything else, just do a regular extract element
    // instruction, which we insert immediately after the instruction we
    // have here.
    llvm::Instruction *insertAfter = llvm::dyn_cast<llvm::Instruction>(v);
    Assert(insertAfter != nullptr);
    llvm::Instruction *ee = llvm::ExtractElementInst::Create(v, LLVMInt32(0), "first_elt");
    ee->insertAfter(insertAfter);
    return ee;
}

/** Lane 0 of v as a scalar. Each value is extracted once, so that values
    used more than once don't make the scalar code grow exponentially; a
    phi is recorded before its incoming values, which may lead back to it. */
static llvm::Value *lExtractFirstVectorElement(llvm::Value *v,
                                               llvm::DenseMap<llvm::Value *, llvm::Value *> &extracted) {
    auto found = extracted.find(v);
    if (found != extracted.end()) {
        return found->second;
    }
    llvm::Value *first = lBuildFirstVectorElement(v, extracted);
    extracted[v] = first;
    return first;
}

llvm::Value *LLVMExtractFirstVectorElement(llvm::Value *v) {
    llvm::DenseMap<llvm::Value *, llvm::Value *> extracted;
    llvm::Value *ret = lExtractFirstVectorElement(v, extracted);
    return ret;
}

/** Given two vectors of the same type, concatenate them into a vector that
    has twice as many elements, where the first half has the elements from
    the first vector and the second half has the elements from the second
    vector.
 */
llvm::Value *LLVMConcatVectors(llvm::Value *v1, llvm::Value *v2, llvm::Instruction *insertBefore) {
    Assert(v1->getType() == v2->getType());
    llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(v1->getType());
    Assert(vt != nullptr);

    int32_t identity[ISPC_MAX_NVEC];
    int resultSize = 2 * vt->getNumElements();
    Assert(resultSize <= ISPC_MAX_NVEC);
    for (int i = 0; i < resultSize; ++i) {
        identity[i] = i;
    }

    return LLVMShuffleVectors(v1, v2, identity, resultSize, insertBefore);
}

/** Shuffle two vectors together with a ShuffleVectorInst, returning a
    vector with shufSize elements, where the shuf[] array offsets are used
    to determine which element from the two given vectors is used for each
    result element. */
llvm::Value *LLVMShuffleVectors(llvm::Value *v1, llvm::Value *v2, int32_t shuf[], int shufSize,
                                llvm::Instruction *insertBefore) {
    llvm::Constant *shufVec[ISPC_MAX_NVEC];
    for (int i = 0; i < shufSize; ++i) {
        if (shuf[i] == -1) {
            shufVec[i] = llvm::PoisonValue::get(LLVMTypes::Int32Type);
        } else {
            shufVec[i] = LLVMInt32(shuf[i]);
        }
    }

    llvm::ArrayRef<llvm::Constant *> aref(&shufVec[0], &shufVec[shufSize]);
    llvm::Value *vec = llvm::ConstantVector::get(aref);

    return new llvm::ShuffleVectorInst(v1, v2, vec, "shuffle", ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
}

/** Copy the metadata (if any) attached to the 'from' instruction in the IR
    to the 'to' instruction. */
void LLVMCopyMetadata(llvm::Value *vto, const llvm::Instruction *from) {
    llvm::Instruction *to = llvm::dyn_cast<llvm::Instruction>(vto);
    if (!to) {
        return;
    }

    llvm::SmallVector<std::pair<unsigned int, llvm::MDNode *>, 8> metadata;

    from->getAllMetadata(metadata);

    // Check if destination instruction can accept !prof metadata with branch_weights
    // Only terminators (br, switch) and call/invoke instructions can have !prof metadata
    bool canHaveProf = to->isTerminator() || llvm::isa<llvm::CallBase>(to);

    unsigned profKindID = to->getContext().getMDKindID("prof");

    for (unsigned int i = 0; i < metadata.size(); ++i) {
        // Skip !prof metadata if the destination instruction cannot have it
        if (!canHaveProf && metadata[i].first == profKindID) {
            continue;
        }
        to->setMetadata(metadata[i].first, metadata[i].second);
    }
}

/** Find the SourcePos that the metadata in the instruction (if present) corresponds to */
bool LLVMGetSourcePosFromMetadata(const llvm::Instruction *inst, SourcePos *pos) {
    llvm::MDNode *filename = inst->getMetadata("filename");
    llvm::MDNode *first_line = inst->getMetadata("first_line");
    llvm::MDNode *first_column = inst->getMetadata("first_column");
    llvm::MDNode *last_line = inst->getMetadata("last_line");
    llvm::MDNode *last_column = inst->getMetadata("last_column");

    if (!filename || !first_line || !first_column || !last_line || !last_column) {
        return false;
    }

    // FunctionEmitContext::addGSMetadata() emits one operand of these kinds;
    // hand-written IR may not, so malformed metadata reports no position.
    auto node = [](llvm::MDNode *md) -> llvm::Metadata * {
        return md->getNumOperands() == 1 ? md->getOperand(0).get() : nullptr;
    };
    llvm::MDString *str = llvm::dyn_cast_or_null<llvm::MDString>(node(filename));
    llvm::ConstantInt *first_lnum = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node(first_line));
    llvm::ConstantInt *first_colnum = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node(first_column));
    llvm::ConstantInt *last_lnum = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node(last_line));
    llvm::ConstantInt *last_colnum = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node(last_column));
    if (!str || !first_lnum || !first_colnum || !last_lnum || !last_colnum) {
        return false;
    }

    *pos = SourcePos(str->getString().data(), (int)first_lnum->getZExtValue(), (int)first_colnum->getZExtValue(),
                     (int)last_lnum->getZExtValue(), (int)last_colnum->getZExtValue());
    return true;
}

/** Given an llvm::Value, return true if we can determine that it's an
    undefined or poison value.  This only makes a weak attempt at chasing this down,
    only detecting flat-out undef/poison values, and bitcasts of undef/poison values. */
bool LLVMIsValueUndef(llvm::Value *value) {
    if (llvm::isa<llvm::UndefValue>(value)) {
        return true;
    }

    llvm::BitCastInst *bci = llvm::dyn_cast<llvm::BitCastInst>(value);
    if (bci) {
        return LLVMIsValueUndef(bci->getOperand(0));
    }

    return false;
}

llvm::CallInst *LLVMCallInst(llvm::Function *func, llvm::Value *arg0, llvm::Value *arg1, const llvm::Twine &name,
                             llvm::Instruction *insertBefore) {
    llvm::Value *args[2] = {arg0, arg1};
    llvm::ArrayRef<llvm::Value *> newArgArray(&args[0], &args[2]);
    return llvm::CallInst::Create(func, newArgArray, name, ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
}

llvm::CallInst *LLVMCallInst(llvm::Function *func, llvm::Value *arg0, llvm::Value *arg1, llvm::Value *arg2,
                             const llvm::Twine &name, llvm::Instruction *insertBefore) {
    llvm::Value *args[3] = {arg0, arg1, arg2};
    llvm::ArrayRef<llvm::Value *> newArgArray(&args[0], &args[3]);
    return llvm::CallInst::Create(func, newArgArray, name, ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
}

llvm::CallInst *LLVMCallInst(llvm::Function *func, llvm::Value *arg0, llvm::Value *arg1, llvm::Value *arg2,
                             llvm::Value *arg3, const llvm::Twine &name, llvm::Instruction *insertBefore) {
    llvm::Value *args[4] = {arg0, arg1, arg2, arg3};
    llvm::ArrayRef<llvm::Value *> newArgArray(&args[0], &args[4]);
    return llvm::CallInst::Create(func, newArgArray, name, ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
}

llvm::CallInst *LLVMCallInst(llvm::Function *func, llvm::Value *arg0, llvm::Value *arg1, llvm::Value *arg2,
                             llvm::Value *arg3, llvm::Value *arg4, const llvm::Twine &name,
                             llvm::Instruction *insertBefore) {
    llvm::Value *args[5] = {arg0, arg1, arg2, arg3, arg4};
    llvm::ArrayRef<llvm::Value *> newArgArray(&args[0], &args[5]);
    return llvm::CallInst::Create(func, newArgArray, name, ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
}

llvm::CallInst *LLVMCallInst(llvm::Function *func, llvm::Value *arg0, llvm::Value *arg1, llvm::Value *arg2,
                             llvm::Value *arg3, llvm::Value *arg4, llvm::Value *arg5, const llvm::Twine &name,
                             llvm::Instruction *insertBefore) {
    llvm::Value *args[6] = {arg0, arg1, arg2, arg3, arg4, arg5};
    llvm::ArrayRef<llvm::Value *> newArgArray(&args[0], &args[6]);
    return llvm::CallInst::Create(func, newArgArray, name, ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
}

llvm::GetElementPtrInst *LLVMGEPInst(llvm::Value *ptr, llvm::Type *ptrElType, llvm::Value *offset, const char *name,
                                     llvm::Instruction *insertBefore) {
    llvm::Value *index[1] = {offset};
    llvm::ArrayRef<llvm::Value *> arrayRef(&index[0], &index[1]);
    return llvm::GetElementPtrInst::Create(ptrElType, ptr, arrayRef, name,
                                           ISPC_INSERTION_POINT_INSTRUCTION(insertBefore));
}

llvm::Constant *LLVMConstGEP(llvm::Type *ty, llvm::Constant *ptr, llvm::ArrayRef<llvm::Constant *> idx, bool inBounds) {
    llvm::GEPNoWrapFlags nw = inBounds ? llvm::GEPNoWrapFlags::inBounds() : llvm::GEPNoWrapFlags::none();
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
    const llvm::DataLayout *DL = g->target->getDataLayout();
    if (llvm::Constant *result = llvm::ConstantExpr::getGetElementPtr(*DL, ty, ptr, idx, nw)) {
        return result;
    }
    // Preserve constant forms that cannot be converted to a byte offset.
    LLVM_SUPPRESS_DEPRECATED_DECLARATIONS_PUSH
    llvm::Constant *result = llvm::ConstantExpr::getGetElementPtr(ty, ptr, idx, nw);
    LLVM_SUPPRESS_DEPRECATED_DECLARATIONS_POP
    return result;
#else
    return llvm::ConstantExpr::getGetElementPtr(ty, ptr, idx, nw);
#endif
}

/** Given a vector of constant values (int, float, or bool) representing an
    execution mask, convert it to a bitvector where the 0th bit corresponds
    to the first vector value and so forth.
*/
static uint64_t lConstElementsToMask(const llvm::SmallVector<llvm::Constant *, ISPC_MAX_NVEC> &elements) {
    Assert(elements.size() <= 64);

    uint64_t mask = 0;
    uint64_t undefSetMask = 0;
    llvm::APInt intMaskValue;
    for (unsigned int i = 0; i < elements.size(); ++i) {
        // SSE has the "interesting" approach of encoding blending
        // masks as <n x float>.
        if (llvm::ConstantFP *cf = llvm::dyn_cast<llvm::ConstantFP>(elements[i])) {
            llvm::APFloat apf = cf->getValueAPF();
            intMaskValue = apf.bitcastToAPInt();
        } else if (llvm::ConstantInt *ci = llvm::dyn_cast<llvm::ConstantInt>(elements[i])) {
            // Otherwise get it as an int
            intMaskValue = ci->getValue();
        } else {
            // We create a separate 'undef mask' with all undef/poison bits set.
            // This mask will have no bits set if there are no 'undef/poison' elements.
            Assert(llvm::isa<llvm::UndefValue>(elements[i]) && "unexpected constant kind in blend mask");
            undefSetMask |= (1ull << i);
            continue;
        }
        // Is the high-bit set?  If so, OR in the appropriate bit in
        // the result mask
        if (intMaskValue.countLeadingOnes() > 0) {
            mask |= (1ull << i);
        }
    }

    // if no bits are set in mask, do not need to consider undef/poison values. It's
    // always 'all_off'.
    // If any bits are set in mask, assume 'undef/poison' bits as '1'. This ensures
    // cases with only '1's and 'undef/poison's will be considered as 'all_on'
    if (mask != 0) {
        mask |= undefSetMask;
    }

    return mask;
}

/** Given an llvm::Value represinting a vector mask, see if the value is a
    constant.  If so, return true and set *bits to be the integer mask
    found by taking the high bits of the mask values in turn and
    concatenating them into a single integer.  In other words, given the
    4-wide mask: < 0xffffffff, 0, 0, 0xffffffff >, we have 0b1001 = 9.
 */
bool GetMaskFromValue(llvm::Value *factor, uint64_t *mask) {
    llvm::ConstantDataVector *cdv = llvm::dyn_cast<llvm::ConstantDataVector>(factor);
    if (cdv != nullptr) {
        llvm::SmallVector<llvm::Constant *, ISPC_MAX_NVEC> elements;
        for (int i = 0; i < (int)cdv->getNumElements(); ++i) {
            elements.push_back(cdv->getElementAsConstant(i));
        }
        *mask = lConstElementsToMask(elements);
        return true;
    }

    llvm::ConstantVector *cv = llvm::dyn_cast<llvm::ConstantVector>(factor);
    if (cv != nullptr) {
        llvm::SmallVector<llvm::Constant *, ISPC_MAX_NVEC> elements;
        for (int i = 0; i < (int)cv->getNumOperands(); ++i) {
            llvm::Constant *c = llvm::dyn_cast<llvm::Constant>(cv->getOperand(i));
            if (c == nullptr) {
                return false;
            }
            if (llvm::isa<llvm::ConstantExpr>(cv->getOperand(i))) {
                return false; // We can not handle constant expressions here
            }
            elements.push_back(c);
        }
        *mask = lConstElementsToMask(elements);
        return true;
    } else if (llvm::isa<llvm::ConstantAggregateZero>(factor)) {
        *mask = 0;
        return true;
    } else {
        return false;
    }
}

/** Determines if the given mask value is all on, all off, mixed, or
    unknown at compile time.
*/
MaskStatus GetMaskStatusFromValue(llvm::Value *mask, int vecWidth) {
    uint64_t bits = 0;
    if (GetMaskFromValue(mask, &bits) == false) {
        return MaskStatus::unknown;
    }

    if (bits == 0) {
        return MaskStatus::all_off;
    }

    if (vecWidth == -1) {
        vecWidth = g->target->getVectorWidth();
    }
    Assert(vecWidth <= 64);

    for (int i = 0; i < vecWidth; ++i) {
        if ((bits & (1ull << i)) == 0) {
            return MaskStatus::mixed;
        }
    }
    return MaskStatus::all_on;
}

void AddUWTableFuncAttr(llvm::Function *fn) {
    if (g->target_os == TargetOS::windows) {
        // Enable generation an unwind table during codegen.
        // It is needed to generate backtraces during debugging and to unwind callstack.
        fn->setUWTableKind(llvm::UWTableKind::Default);
    }
}

#ifdef ISPC_XE_ENABLED
static bool lIsSVMLoad(llvm::Instruction *inst) {
    Assert(inst);

    switch (llvm::GenXIntrinsic::getGenXIntrinsicID(inst)) {
    case llvm::GenXIntrinsic::genx_svm_block_ld:
    case llvm::GenXIntrinsic::genx_svm_block_ld_unaligned:
    case llvm::GenXIntrinsic::genx_svm_gather:
        return true;
    default:
        return false;
    }
}

static void lGetAddressSpace(llvm::Value *v, std::set<llvm::Value *> &done, std::set<AddressSpace> &addrSpaceVec) {
    if (done.find(v) != done.end()) {
        if (llvm::isa<llvm::PointerType>(v->getType()))
            addrSpaceVec.insert(AddressSpace::ispc_global);
        return;
    }
    // Found global value
    if (llvm::isa<llvm::GlobalValue>(v)) {
        addrSpaceVec.insert(AddressSpace::ispc_generic);
        return;
    }

    llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(v);
    bool isConstExpr = false;
    if (inst == nullptr) {
        // Case when GEP is constant expression
        if (llvm::ConstantExpr *constExpr = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
            // This instruction isn't inserted anywhere, so delete it when done
            inst = constExpr->getAsInstruction();
            isConstExpr = true;
        }
    }

    if (done.size() > 0 && inst == nullptr) {
        // Found external pointer like "float* %aFOO"
        if (llvm::isa<llvm::PointerType>(v->getType()))
            addrSpaceVec.insert(AddressSpace::ispc_global);
        return;
    }

    done.insert(v);

    // Found value allocated on stack like "%val = alloca [16 x float]"
    if (llvm::isa<llvm::AllocaInst>(v)) {
        addrSpaceVec.insert(AddressSpace::ispc_default);
        return;
    }

    if (inst == nullptr || llvm::isa<llvm::CallInst>(v)) {
        if (llvm::isa<llvm::PointerType>(v->getType()) || (inst && lIsSVMLoad(inst)))
            addrSpaceVec.insert(AddressSpace::ispc_global);
        return;
    }
    // For GEP we check only pointer operand, for the rest check all
    if (llvm::isa<llvm::GetElementPtrInst>(inst)) {
        lGetAddressSpace(inst->getOperand(0), done, addrSpaceVec);
    } else {
        for (unsigned i = 0; i < inst->getNumOperands(); ++i) {
            lGetAddressSpace(inst->getOperand(i), done, addrSpaceVec);
        }
    }

    if (isConstExpr) {
        // This is the only return point that constant expression instruction
        // can reach, drop all references here
        inst->dropAllReferences();
        inst->deleteValue();
    }
}

/** This routine attempts to determine if the given value is pointing to
    stack-allocated memory. The basic strategy is to traverse through the
    operands and see if the pointer originally comes from an AllocaInst.
*/
AddressSpace GetAddressSpace(llvm::Value *v) {
    std::set<llvm::Value *> done;
    std::set<AddressSpace> addrSpaceVec;
    lGetAddressSpace(v, done, addrSpaceVec);
    if (addrSpaceVec.find(AddressSpace::ispc_global) != addrSpaceVec.end()) {
        return AddressSpace::ispc_global;
    }
    if (addrSpaceVec.find(AddressSpace::ispc_generic) != addrSpaceVec.end()) {
        return AddressSpace::ispc_generic;
    }
    return AddressSpace::ispc_default;
}

/** Fix function attribute by removing input function attr and adding memory effect instead.
    https://reviews.llvm.org/D135780
*/
void FixFunctionAttribute(llvm::Function &Fn, llvm::Attribute::AttrKind attr, llvm::MemoryEffects memEf) {
    if (Fn.getFnAttribute(attr).isValid()) {
        for (auto &U : Fn.uses()) {
            if (auto *Call = llvm::dyn_cast<llvm::CallInst>(&*U)) {
                Call->setMemoryEffects(memEf);
            }
        }
        // Fix function declaration
        Fn.removeFnAttr(attr);
        switch (attr) {
        case llvm::Attribute::ReadNone:
            Fn.setDoesNotAccessMemory();
            break;
        case llvm::Attribute::ReadOnly:
            Fn.setOnlyReadsMemory();
            break;
        case llvm::Attribute::WriteOnly:
            Fn.setOnlyWritesMemory();
            break;
        default:
            break;
        }
    }
}

#endif
/** type with every vector of pointers replaced by the vector of
    pointer-sized integers, or type itself if it has none. */
static llvm::Type *lPointerVectorsAsIntegers(llvm::Type *type, const llvm::DataLayout &DL,
                                             llvm::DenseMap<llvm::Type *, llvm::Type *> &seen) {
    if (type->isVectorTy() && type->getScalarType()->isPointerTy()) {
        // Only where the integers have the layout of the pointers, as on
        // every ISPC target; a data layout whose vectors are aligned like
        // their elements may align the two differently.
        // Only pointers that are their integer: not a non-integral space,
        // whose pointers may carry state an integer doesn't (CHERI), and
        // not a space whose null pointer isn't zero.
        unsigned addrSpace = type->getScalarType()->getPointerAddressSpace();
        if (DL.isNonIntegralAddressSpace(addrSpace)) {
            return type;
        }
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
        if (!DL.getNullPtrValue(addrSpace).isZero()) {
            return type;
        }
#endif
        llvm::Type *ints = DL.getIntPtrType(type);
        bool sameLayout = DL.getTypeAllocSize(ints) == DL.getTypeAllocSize(type) &&
                          DL.getABITypeAlign(ints) == DL.getABITypeAlign(type) &&
                          DL.getPrefTypeAlign(ints) == DL.getPrefTypeAlign(type);
        return sameLayout ? ints : type;
    }
    if (llvm::ArrayType *at = llvm::dyn_cast<llvm::ArrayType>(type)) {
        llvm::Type *elt = lPointerVectorsAsIntegers(at->getElementType(), DL, seen);
        return elt == at->getElementType() ? type : llvm::ArrayType::get(elt, at->getNumElements());
    }
    if (llvm::StructType *st = llvm::dyn_cast<llvm::StructType>(type)) {
        if (st->isOpaque()) {
            return type;
        }
        // A struct type is visited once: the same member type may appear
        // many times in nested structs.
        auto known = seen.find(st);
        if (known != seen.end()) {
            return known->second;
        }
        bool changed = false;
        llvm::SmallVector<llvm::Type *, 8> elts;
        for (llvm::Type *elt : st->elements()) {
            elts.push_back(lPointerVectorsAsIntegers(elt, DL, seen));
            changed |= elts.back() != elt;
        }
        // A literal struct with the same layout: the element offsets don't
        // change, as each element keeps its size and alignment.
        llvm::Type *result = changed ? llvm::StructType::get(st->getContext(), elts, st->isPacked()) : type;
        seen[st] = result;
        return result;
    }
    return type;
}

static llvm::Constant *
lPointerVectorConstantAsIntegersOnce(llvm::Constant *c, llvm::Type *to, const llvm::DataLayout &DL,
                                     llvm::DenseMap<std::pair<llvm::Constant *, llvm::Type *>, llvm::Constant *> &seen);

/** The constant c, of type from, as a constant of type to that
    lPointerVectorsAsIntegers() gave. */
static llvm::Constant *
lPointerVectorConstantAsIntegers(llvm::Constant *c, llvm::Type *to, const llvm::DataLayout &DL,
                                 llvm::DenseMap<std::pair<llvm::Constant *, llvm::Type *>, llvm::Constant *> &seen) {
    llvm::Type *from = c->getType();
    if (from == to) {
        return c;
    }
    // A constant is converted once: nested initializers may share it.
    auto known = seen.find({c, to});
    if (known != seen.end()) {
        return known->second;
    }
    llvm::Constant *result = lPointerVectorConstantAsIntegersOnce(c, to, DL, seen);
    seen[{c, to}] = result;
    return result;
}

static llvm::Constant *lPointerVectorConstantAsIntegersOnce(
    llvm::Constant *c, llvm::Type *to, const llvm::DataLayout &DL,
    llvm::DenseMap<std::pair<llvm::Constant *, llvm::Type *>, llvm::Constant *> &seen) {
    if (c->isNullValue()) {
        return llvm::Constant::getNullValue(to);
    }
    if (llvm::isa<llvm::UndefValue>(c)) {
        return llvm::isa<llvm::PoisonValue>(c) ? llvm::PoisonValue::get(to) : llvm::UndefValue::get(to);
    }
    // The element i of c, also of a vector constant expression; nullptr if
    // it can't be folded.
    auto element = [c](unsigned i) -> llvm::Constant * {
        if (llvm::Constant *elt = c->getAggregateElement(i)) {
            return elt;
        }
        return c->getType()->isVectorTy() ? llvm::ConstantFoldExtractElementInstruction(c, LLVMInt32(i)) : nullptr;
    };
    llvm::SmallVector<llvm::Constant *, 16> elts;
    if (llvm::FixedVectorType *vt = llvm::dyn_cast<llvm::FixedVectorType>(to)) {
        for (unsigned i = 0; i < vt->getNumElements(); ++i) {
            llvm::Constant *elt = element(i);
            if (elt == nullptr) {
                return nullptr;
            }
            // The integer of the pointer as the data layout gives it: a null
            // pointer isn't zero in every address space.
            llvm::Constant *bits =
                llvm::ConstantFoldCastOperand(llvm::Instruction::PtrToInt, elt, vt->getElementType(), DL);
            elts.push_back(bits != nullptr ? bits : llvm::ConstantExpr::getPtrToInt(elt, vt->getElementType()));
        }
        return llvm::ConstantVector::get(elts);
    }
    llvm::ArrayType *at = llvm::dyn_cast<llvm::ArrayType>(to);
    llvm::StructType *st = llvm::dyn_cast<llvm::StructType>(to);
    unsigned count = at != nullptr ? at->getNumElements() : st->getNumElements();
    for (unsigned i = 0; i < count; ++i) {
        llvm::Constant *elt = element(i);
        llvm::Constant *converted =
            elt == nullptr ? nullptr
                           : lPointerVectorConstantAsIntegers(
                                 elt, at != nullptr ? at->getElementType() : st->getElementType(i), DL, seen);
        if (converted == nullptr) {
            return nullptr;
        }
        elts.push_back(converted);
    }
    return at != nullptr ? llvm::ConstantArray::get(at, elts) : llvm::ConstantStruct::get(st, elts);
}

bool LLVMCanAddrSpaceCast(unsigned fromAS, unsigned toAS) {
    if (fromAS == toAS || !g->target->isXeTarget()) {
        return true;
    }
    auto castsToGeneric = [](unsigned as) {
        return as == static_cast<unsigned>(AddressSpace::ispc_default) ||
               as == static_cast<unsigned>(AddressSpace::ispc_global) ||
               as == static_cast<unsigned>(AddressSpace::ispc_local);
    };
    unsigned generic = static_cast<unsigned>(AddressSpace::ispc_generic);
    return (fromAS == generic && castsToGeneric(toAS)) || (toAS == generic && castsToGeneric(fromAS));
}

uint64_t LLVMLargestHardwareScale(uint64_t n) {
    for (uint64_t h : {8, 4, 2}) {
        if (n % h == 0) {
            return h;
        }
    }
    return 1;
}

void LLVMStorePointerVectorGlobalsAsIntegers(llvm::Module *M) {
    // Without a data layout the width of the pointers isn't known; the
    // globals are kept as they are.
    if (M->getDataLayoutStr().empty()) {
        return;
    }
    const llvm::DataLayout &DL = M->getDataLayout();
    llvm::DenseMap<llvm::Type *, llvm::Type *> seen;
    llvm::DenseMap<std::pair<llvm::Constant *, llvm::Type *>, llvm::Constant *> constants;
    llvm::SmallVector<llvm::GlobalVariable *, 8> globals;
    for (llvm::GlobalVariable &gv : M->globals()) {
        if (lPointerVectorsAsIntegers(gv.getValueType(), DL, seen) != gv.getValueType()) {
            globals.push_back(&gv);
        }
    }
    for (llvm::GlobalVariable *gv : globals) {
        llvm::Type *type = lPointerVectorsAsIntegers(gv->getValueType(), DL, seen);
        llvm::Constant *init = nullptr;
        if (gv->hasInitializer()) {
            init = lPointerVectorConstantAsIntegers(gv->getInitializer(), type, DL, constants);
            if (init == nullptr) {
                // An initializer that can't be split into lanes is kept.
                continue;
            }
        }
        llvm::GlobalVariable *newGV =
            new llvm::GlobalVariable(*M, type, gv->isConstant(), gv->getLinkage(), init, "", gv,
                                     gv->getThreadLocalMode(), gv->getAddressSpace(), gv->isExternallyInitialized());
        newGV->copyAttributesFrom(gv);
        newGV->setComdat(gv->getComdat());
        // copyAttributesFrom() kept an explicit alignment. A strong
        // definition, which the linker keeps, gets the alignment the pointers
        // would get; a declaration, an available_externally or a weak or ODR
        // definition, which another module's copy may replace, promises only
        // the ABI alignment, the same for both types.
        if (!gv->getAlign() && gv->isStrongDefinitionForLinker()) {
            newGV->setAlignment(DL.getPreferredAlign(gv));
        }
        newGV->copyMetadata(gv, 0);
        newGV->takeName(gv);
        gv->replaceAllUsesWith(newGV);
        gv->eraseFromParent();
    }
}

} // namespace ispc
