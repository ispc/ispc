/*
  Copyright (c) 2010-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

/** @file builtins.cpp
    @brief Definitions of functions related to setting up the standard library
           and other builtins.
*/

#include "builtins.h"
#include "ctx.h"
#include "expr.h"
#include "llvmutil.h"
#include "module.h"
#include "opt/MemoryOpRegistry.h"
#include "sym.h"
#include "target_capabilities.h"
#include "type.h"
#include "util.h"

#include <math.h>
#include <stdlib.h>

#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/TargetParser/Triple.h>
#include <llvm/Transforms/IPO.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>

#ifdef ISPC_XE_ENABLED
#include <llvm/GenXIntrinsics/GenXIntrinsics.h>
#endif

using namespace ispc;
using namespace ispc::builtin;

/** In many of the builtins-*.ll files, we have declarations of various LLVM
    intrinsics that are then used in the implementation of various target-
    specific functions.  This function loops over all of the intrinsic
    declarations and makes sure that the signature we have in our .ll file
    matches the signature of the actual intrinsic.
*/
static void lCheckModuleIntrinsics(llvm::Module *module) {
    llvm::Module::iterator iter;
    for (iter = module->begin(); iter != module->end(); ++iter) {
        llvm::Function *func = &*iter;
        if (!func->isIntrinsic()) {
            continue;
        }

        const std::string funcName = func->getName().str();
        const std::string llvm_x86 = "llvm.x86.";
        // Work around http://llvm.org/bugs/show_bug.cgi?id=10438; only
        // check the llvm.x86.* intrinsics for now...
        if (funcName.length() >= llvm_x86.length() && !funcName.compare(0, llvm_x86.length(), llvm_x86)) {
            llvm::Intrinsic::ID id = (llvm::Intrinsic::ID)func->getIntrinsicID();
            if (id == 0) {
                std::string error_message = "Intrinsic is not found: ";
                error_message += funcName;
                FATAL(error_message.c_str());
            }
            Assert(func->getType() == LLVMTypes::VoidPointerType);
        }
    }
}

static void lUpdateIntrinsicsAttributes(llvm::Module *module) {
#ifdef ISPC_XE_ENABLED
    for (auto F = module->begin(), E = module->end(); F != E; ++F) {
        llvm::Function *Fn = &*F;
        // WA for isGenXIntrinsic(Fn) and getGenXIntrinsicID(Fn)
        // There are crashes if intrinsics is not supported on some platforms
        if (Fn && Fn->getName().contains("prefetch")) {
            continue;
        }
        if (Fn && llvm::GenXIntrinsic::isGenXIntrinsic(Fn)) {
            Fn->setAttributes(
                llvm::GenXIntrinsic::getAttributes(Fn->getContext(), llvm::GenXIntrinsic::getGenXIntrinsicID(Fn)));

            // ReadNone, ReadOnly and WriteOnly are not supported for intrinsics anymore:
            FixFunctionAttribute(*Fn, llvm::Attribute::ReadNone, llvm::MemoryEffects::none());
            FixFunctionAttribute(*Fn, llvm::Attribute::ReadOnly, llvm::MemoryEffects::readOnly());
            FixFunctionAttribute(*Fn, llvm::Attribute::WriteOnly, llvm::MemoryEffects::writeOnly());
        }
    }
#endif
}

static void lSetAsInternal(llvm::Module *module, llvm::StringSet<> &functions) {
    for (llvm::Function &F : module->functions()) {
        if (!F.isDeclaration() && functions.find(F.getName()) != functions.end()) {
            F.setLinkage(llvm::GlobalValue::InternalLinkage);
            // An internal function in a COMDAT would be discarded with the
            // COMDAT of another object.
            F.setComdat(nullptr);
        }
    }
}

void lSetInternalLinkageGlobal(llvm::Module *module, const char *name) {
    llvm::GlobalValue *GV = module->getNamedGlobal(name);
    if (GV) {
        GV->setLinkage(llvm::GlobalValue::InternalLinkage);
    }
}

void lSetInternalLinkageGlobals(llvm::Module *module) {
    // Set internal linkage for configuration globals using centralized list from target_capabilities.h
    // This corresponds to ISPC_CONFIG_CONSTANTS in stdlib/include/core.isph
    for (const char *name : g_configGlobalNames) {
        lSetInternalLinkageGlobal(module, name);
    }

    // Set internal linkage for capability-related globals using centralized metadata
    // This corresponds to ISPC_CAPABILITY_CONSTANTS in stdlib/include/core.isph
    for (const auto &cm : g_capabilityMetadata) {
        if (cm.globalVarName != nullptr) {
            lSetInternalLinkageGlobal(module, cm.globalVarName);
        }
    }
}

void lAddBitcodeToModule(llvm::Module *bcModule, llvm::Module *module) {
    if (!bcModule) {
        Error(SourcePos(), "Error library module is nullptr");
    } else {
        if (g->target->isXeTarget()) {
            // Maybe we will use it for other targets in future,
            // but now it is needed only by Xe. We need
            // to update attributes because Xe intrinsics are
            // separated from the others and it is not done by default
            lUpdateIntrinsicsAttributes(bcModule);
        }

        for (llvm::Function &f : *bcModule) {
            // Declarations with uses will be moved by Linker. Declarations with 0 uses are moved by hands. In a lazy
            // module, only the uses in the materialized bodies are known, and use_empty() asserts.
            if (!f.isDeclaration() || !f.materialized_use_empty() || module->getFunction(f.getName()) != nullptr) {
                continue;
            }
            // Copy the whole prototype. Not getOrInsertFunction(), which drops the attributes of every name reserved
            // for intrinsics, so an intrinsic that LLVM doesn't know, e.g. llvm.genx.barrier, would lose convergent.
            // An intrinsic that LLVM knows gets its attributes on creation.
            llvm::Function *decl =
                llvm::Function::Create(f.getFunctionType(), f.getLinkage(), f.getAddressSpace(), f.getName(), module);
            decl->setCallingConv(f.getCallingConv());
            if (decl->getIntrinsicID() == llvm::Intrinsic::not_intrinsic) {
                decl->setAttributes(f.getAttributes());
            }
        }

        // Remove clang ID metadata from the bitcode module, as we don't need it.
        llvm::NamedMDNode *identMD = bcModule->getNamedMetadata("llvm.ident");
        if (identMD) {
            identMD->eraseFromParent();
        }
        // Remove debug compile unit metadata if debug info is not enabled in ISPC compilation.
        // This prevents llvm.dbg.cu metadata from being added when linking builtins-c bitcode.
        if (!g->generateDebuggingSymbols) {
            llvm::NamedMDNode *cuMD = bcModule->getNamedMetadata("llvm.dbg.cu");
            if (cuMD) {
                cuMD->eraseFromParent();
            }
        }

        std::unique_ptr<llvm::Module> M(bcModule);
        if (llvm::Linker::linkModules(*module, std::move(M), llvm::Linker::Flags::LinkOnlyNeeded)) {
            Error(SourcePos(), "Error linking stdlib bitcode.");
        }
    }
}

void lAddDeclarationsToModule(llvm::Module *bcModule, llvm::Module *module) {
    if (!bcModule) {
        Error(SourcePos(), "Error library module is nullptr");
    } else {
        // FIXME: this feels like a bad idea, but the issue is that when we
        // set the llvm::Module's target triple in the ispc Module::Module
        // constructor, we start by calling llvm::sys::getHostTriple() (and
        // then change the arch if needed).  Somehow that ends up giving us
        // strings like 'x86_64-apple-darwin11.0.0', while the stuff we
        // compile to bitcode with clang has module triples like
        // 'i386-apple-macosx10.7.0'.  And then LLVM issues a warning about
        // linking together modules with incompatible target triples..
        llvm::Triple mTriple(m->module->getTargetTriple());
        llvm::Triple bcTriple(bcModule->getTargetTriple());
        Debug(SourcePos(), "module triple: %s\nbitcode triple: %s\n", mTriple.str().c_str(), bcTriple.str().c_str());
#if ISPC_LLVM_VERSION >= ISPC_LLVM_21_0
        bcModule->setTargetTriple(std::move(mTriple));
#else
        bcModule->setTargetTriple(mTriple.str());
#endif
        bcModule->setDataLayout(module->getDataLayout());

        if (g->target->isXeTarget()) {
            // Maybe we will use it for other targets in future,
            // but now it is needed only by Xe. We need
            // to update attributes because Xe intrinsics are
            // separated from the others and it is not done by default
            lUpdateIntrinsicsAttributes(bcModule);
        }

        for (llvm::Function &f : *bcModule) {
            // TODO! do we really try to define already included symbol?
            if (!module->getFunction(f.getName())) {
                module->getOrInsertFunction(f.getName(), f.getFunctionType(), f.getAttributes());
            }
        }
    }
}

llvm::Constant *lFuncAsConstInt8Ptr(llvm::Module &M, const char *name) {
    llvm::LLVMContext &Context = M.getContext();
    llvm::Function *F = M.getFunction(name);
    llvm::Type *type = llvm::PointerType::getUnqual(Context);
    if (F) {
        return llvm::ConstantExpr::getBitCast(F, type);
    }
    return nullptr;
}

void lRemoveUnused(llvm::Module *M) {
    llvm::FunctionAnalysisManager FAM;
    llvm::ModuleAnalysisManager MAM;
    llvm::ModulePassManager PM;
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
    // LLVM 24's PassBuilder reads its options from the context.
    llvm::PassBuilder PB(M->getContext());
#else
    llvm::PassBuilder PB;
#endif
    PB.registerModuleAnalyses(MAM);
    PM.addPass(llvm::GlobalDCEPass());
    PM.run(*M, MAM);
}

void lCreateLLVMUsed(llvm::Module &M, std::vector<llvm::Constant *> &ConstPtrs, const std::string &VarName) {
    llvm::LLVMContext &Context = M.getContext();

    // Create the array of i8* that llvm.compiler.used or llvm.used will hold
    llvm::Type *type = llvm::PointerType::getUnqual(Context);
    llvm::ArrayType *ATy = llvm::ArrayType::get(type, ConstPtrs.size());
    llvm::Constant *ArrayInit = llvm::ConstantArray::get(ATy, ConstPtrs);

    // If we already have llvm.compiler.used or llvm.used then something is wrong.
    llvm::GlobalVariable *GV = M.getGlobalVariable(VarName);
    Assert(GV == nullptr);

    // Create llvm.compiler.used or llvm.used and initialize it with the functions
    llvm::GlobalVariable *llvmUsed = new llvm::GlobalVariable(M, ArrayInit->getType(), false,
                                                              llvm::GlobalValue::AppendingLinkage, ArrayInit, VarName);
    llvmUsed->setSection("llvm.metadata");
}

void lKeepFloat16Conversions(llvm::Module &M) {
    std::vector<llvm::Constant *> ConstPtrs;

    // Add float16 conversion functions if they exist
    for (auto const &[name, val] : builtin::float16ConversionFuncs) {
        if (llvm::Constant *C = lFuncAsConstInt8Ptr(M, name.c_str())) {
            ConstPtrs.push_back(C);
        }
    }

    if (ConstPtrs.empty()) {
        return;
    }

    // Create llvm.used and initialize it with the float16 conversion
    // functions. We use llvm.used instead of llvm.compiler.used to distinguish
    // these functions from persistent functions. Calls to float16 conversion
    // functions can be generated for some targets during ISEL. We never delete
    // llvm.used because it should be done in the backend in machine
    // optimization passes but we don't control them currently.
    lCreateLLVMUsed(M, ConstPtrs, "llvm.used");
}

void ispc::debugDumpModule(llvm::Module *module, std::string name, int stage) {
    if (!(g->off_stages.find(stage) == g->off_stages.end() && g->debug_stages.find(stage) != g->debug_stages.end())) {
        return;
    }

    SourcePos noPos;
    name = std::string("pre_") + std::to_string(stage) + "_" + name + ".ll";
    if (g->dumpFile && !g->dumpFilePath.empty()) {
        std::error_code EC;
        llvm::SmallString<128> path(g->dumpFilePath);

        if (!llvm::sys::fs::exists(path)) {
            EC = llvm::sys::fs::create_directories(g->dumpFilePath);
            if (EC) {
                Error(noPos, "Error creating directory '%s': %s", g->dumpFilePath.c_str(), EC.message().c_str());
                return;
            }
        }

        if (g->isMultiTargetCompilation) {
            name += std::string("_") + g->target->GetISAString();
        }
        llvm::sys::path::append(path, name);
        llvm::raw_fd_ostream OS(path, EC);

        if (EC) {
            Error(noPos, "Error opening file '%s': %s", path.c_str(), EC.message().c_str());
            return;
        }

        module->print(OS, nullptr);
        OS.flush();
    } else {
        // dump to stdout
        module->print(llvm::outs(), nullptr);
    }
}

void ispc::LinkDispatcher(llvm::Module *module) {
    const BitcodeLib *dispatch = g->target_registry->getDispatchLib(g->target_os);
    Assert(dispatch);
    llvm::Module *dispatchBCModule = dispatch->getLLVMModule();
    lAddDeclarationsToModule(dispatchBCModule, module);
    lAddBitcodeToModule(dispatchBCModule, module);
    llvm::StringSet<> dispatchFunctions = {builtin::__get_system_best_isa, builtin::__cpu_has_amx,
                                           builtin::__terminate_now};
    lSetAsInternal(module, dispatchFunctions);
}

void lLinkCommonBuiltins(llvm::Module *module) {
    const BitcodeLib *builtins = g->target_registry->getBuiltinsCLib(g->target_os, g->target->getArch());
    Assert(builtins);
    llvm::Module *builtinsBCModule = builtins->getLLVMModule();

    // Suppress LLVM warnings about incompatible target triples and data layout when linking.
    // It is OK until we have different platform agnostic bc libraries.
    builtinsBCModule->setDataLayout(g->target->getDataLayout()->getStringRepresentation());
    builtinsBCModule->setTargetTriple(module->getTargetTriple());

    // Unlike regular builtins and dispatch module, which don't care about mangling of external functions,
    // so they only differentiate Windows/Unix and 32/64 bit, builtins-c need to take care about mangling.
    // Hence, different version for all potentially supported OSes.
    lAddBitcodeToModule(builtinsBCModule, module);

    llvm::StringSet<> commonBuiltins = {builtin::__do_print, builtin::__num_cores};
    lSetAsInternal(module, commonBuiltins);
}

/** Add the function to the live functions and to the worklist if it is not live yet. */
static void lMarkLive(llvm::Function *F, std::unordered_set<llvm::Function *> &live,
                      std::vector<llvm::Function *> &worklist) {
    if (F != nullptr && live.insert(F).second) {
        worklist.push_back(F);
    }
}

/** Mark the functions that the constant refers to, directly or through constant expressions, aggregates, aliases
    and initializers of global variables. The walk uses a stack instead of recursion, because a chain of global
    variables (e.g. a statically initialized linked list) can be long. */
static void lMarkReferencedFunctions(llvm::Constant *root, std::unordered_set<llvm::Constant *> &visited,
                                     std::unordered_set<llvm::Function *> &live,
                                     std::vector<llvm::Function *> &worklist) {
    llvm::SmallVector<llvm::Constant *, 8> stack = {root};
    while (!stack.empty()) {
        llvm::Constant *C = stack.back();
        stack.pop_back();
        if (!visited.insert(C).second) {
            continue;
        }
        if (auto *F = llvm::dyn_cast<llvm::Function>(C)) {
            lMarkLive(F, live, worklist);
        } else if (auto *GV = llvm::dyn_cast<llvm::GlobalVariable>(C)) {
            if (GV->hasInitializer()) {
                stack.push_back(GV->getInitializer());
            }
        } else if (auto *GA = llvm::dyn_cast<llvm::GlobalAlias>(C)) {
            stack.push_back(GA->getAliasee());
        } else {
            for (llvm::Value *op : C->operands()) {
                if (auto *opC = llvm::dyn_cast<llvm::Constant>(op)) {
                    stack.push_back(opC);
                }
            }
        }
    }
}

/** Collect the functions that the module keeps without llvm.compiler.used: the definitions that GlobalDCE can't
    remove when unused (not local, linkonce or available_externally), the functions that such global variables and
    aliases refer to (llvm.used among them), the persistent functions and everything they reach. A live function of a
    persistent group makes the whole group live, because the passes may replace a call to it with a call to another
    function of the group. Calls from builtins that nothing live reaches don't count, so the builtins linked for the
    declarations in core.isph don't keep each other alive. */
static void lCollectLiveFunctions(llvm::Module &M, std::unordered_set<llvm::Function *> &live) {
    std::unordered_map<llvm::Function *, const std::vector<const char *> *> groupOf;
    for (auto const &[group, functions] : persistentGroups) {
        for (const char *name : functions) {
            if (llvm::Function *F = M.getFunction(name)) {
                groupOf[F] = &functions;
            }
        }
    }

    std::vector<llvm::Function *> worklist;
    std::unordered_set<llvm::Constant *> visited;
    for (llvm::Function &F : M.functions()) {
        if (!F.isDeclaration() && !F.isDiscardableIfUnused()) {
            lMarkLive(&F, live, worklist);
        }
    }
    for (llvm::GlobalVariable &GV : M.globals()) {
        if (!GV.isDiscardableIfUnused() && GV.getName() != "llvm.compiler.used") {
            lMarkReferencedFunctions(&GV, visited, live, worklist);
        }
    }
    for (llvm::GlobalAlias &GA : M.aliases()) {
        if (!GA.isDiscardableIfUnused()) {
            lMarkReferencedFunctions(&GA, visited, live, worklist);
        }
    }
    for (llvm::GlobalIFunc &GI : M.ifuncs()) {
        if (!GI.isDiscardableIfUnused()) {
            lMarkReferencedFunctions(&GI, visited, live, worklist);
        }
    }
    for (auto const &[name, val] : persistentFuncs) {
        lMarkLive(M.getFunction(name), live, worklist);
    }

    while (!worklist.empty()) {
        llvm::Function *F = worklist.back();
        worklist.pop_back();
        auto group = groupOf.find(F);
        if (group != groupOf.end()) {
            for (const char *name : *group->second) {
                lMarkLive(M.getFunction(name), live, worklist);
            }
        }
        for (llvm::BasicBlock &BB : *F) {
            for (llvm::Instruction &I : BB) {
                for (llvm::Value *op : I.operands()) {
                    if (auto *C = llvm::dyn_cast<llvm::Constant>(op)) {
                        lMarkReferencedFunctions(C, visited, live, worklist);
                    }
                }
            }
        }
    }
}

void lAddPersistentToLLVMUsed(llvm::Module &M) {
    std::unordered_set<llvm::Function *> live;
    lCollectLiveFunctions(M, live);

    std::vector<llvm::Constant *> ConstPtrs;
    for (auto const &[group, functions] : persistentGroups) {
        for (const char *name : functions) {
            llvm::Function *F = M.getFunction(name);
            if (live.count(F)) {
                ConstPtrs.push_back(F);
            }
        }
    }
    for (auto const &[name, val] : persistentFuncs) {
        llvm::Function *F = M.getFunction(name);
        if (live.count(F)) {
            ConstPtrs.push_back(F);
        }
    }

    if (ConstPtrs.empty()) {
        return;
    }

    // We store references to persistent functions in llvm.compiler.used. It is
    // removed later by RemovePersistentFuncsPass to let unused persistent
    // functions to be removed. We do so because calls to persistent functions
    // can be generated by ISPC specific passes ReplacePseudoMemoryOps,
    // ReplaceMaskedMemOps or ImproveMemoryOps later in the middle-end
    // optimization pipeline.
    lCreateLLVMUsed(M, ConstPtrs, "llvm.compiler.used");
}

bool lStartsWithLLVM(llvm::StringRef name) { return name.starts_with("llvm."); }

// Mapping from each target to its parent target
// clang-format off
std::unordered_map<ISPCTarget, ISPCTarget> targetParentMap = {
    {ISPCTarget::neon_i8x16, ISPCTarget::generic_i8x16},
    {ISPCTarget::neon_i8x32, ISPCTarget::generic_i8x32},
    {ISPCTarget::neon_i16x8, ISPCTarget::generic_i16x8},
    {ISPCTarget::neon_i16x16, ISPCTarget::generic_i16x16},
    {ISPCTarget::neon_i32x4, ISPCTarget::generic_i32x4},
    {ISPCTarget::neon_i32x8, ISPCTarget::generic_i32x8},

    {ISPCTarget::vsx_i8x16, ISPCTarget::generic_i8x16},
    {ISPCTarget::vsx_i8x32, ISPCTarget::generic_i8x32},
    {ISPCTarget::vsx_i16x8, ISPCTarget::generic_i16x8},
    {ISPCTarget::vsx_i16x16, ISPCTarget::generic_i16x16},
    {ISPCTarget::vsx_i32x4, ISPCTarget::generic_i32x4},
    {ISPCTarget::vsx_i32x8, ISPCTarget::generic_i32x8},

    {ISPCTarget::rvv_x4, ISPCTarget::generic_i1x4},

    {ISPCTarget::avx10_2dmr_x4, ISPCTarget::avx512gnr_x4},
    {ISPCTarget::avx10_2dmr_x8, ISPCTarget::avx512gnr_x8},
    {ISPCTarget::avx10_2dmr_x16, ISPCTarget::avx512gnr_x16},
    {ISPCTarget::avx10_2dmr_x32, ISPCTarget::avx512gnr_x32},
    {ISPCTarget::avx10_2dmr_x64, ISPCTarget::avx512gnr_x64},

#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    {ISPCTarget::avx10_2nvl_x4, ISPCTarget::avx512icl_x4},
    {ISPCTarget::avx10_2nvl_x8, ISPCTarget::avx512icl_x8},
    {ISPCTarget::avx10_2nvl_x16, ISPCTarget::avx512icl_x16},
    {ISPCTarget::avx10_2nvl_x32, ISPCTarget::avx512icl_x32},
    {ISPCTarget::avx10_2nvl_x64, ISPCTarget::avx512icl_x64},
#endif

    {ISPCTarget::avx512gnr_x4, ISPCTarget::avx512spr_x4},
    {ISPCTarget::avx512spr_x4, ISPCTarget::avx512icl_x4},
    {ISPCTarget::avx512icl_x4, ISPCTarget::avx512skx_x4},
    {ISPCTarget::avx512skx_x4, ISPCTarget::generic_i1x4},

    {ISPCTarget::avx512gnr_x8, ISPCTarget::avx512spr_x8},
    {ISPCTarget::avx512spr_x8, ISPCTarget::avx512icl_x8},
    {ISPCTarget::avx512icl_x8, ISPCTarget::avx512skx_x8},
    {ISPCTarget::avx512skx_x8, ISPCTarget::avx512skx_x8_nozmm},
    {ISPCTarget::avx512skx_x8_nozmm, ISPCTarget::generic_i1x8},

    {ISPCTarget::avx512gnr_x16, ISPCTarget::avx512spr_x16},
    {ISPCTarget::avx512spr_x16, ISPCTarget::avx512icl_x16},
    {ISPCTarget::avx512icl_x16, ISPCTarget::avx512skx_x16},
    {ISPCTarget::avx512skx_x16, ISPCTarget::generic_i1x16},

    {ISPCTarget::avx512icl_x16_nozmm, ISPCTarget::avx512skx_x16_nozmm},
    {ISPCTarget::avx512skx_x16_nozmm, ISPCTarget::generic_i1x16},

    {ISPCTarget::avx512gnr_x32, ISPCTarget::avx512spr_x32},
    {ISPCTarget::avx512spr_x32, ISPCTarget::avx512icl_x32},
    {ISPCTarget::avx512icl_x32, ISPCTarget::avx512skx_x32},
    {ISPCTarget::avx512skx_x32, ISPCTarget::generic_i1x32},

    {ISPCTarget::avx512gnr_x64, ISPCTarget::avx512spr_x64},
    {ISPCTarget::avx512spr_x64, ISPCTarget::avx512icl_x64},
    {ISPCTarget::avx512icl_x64, ISPCTarget::avx512skx_x64},
    {ISPCTarget::avx512skx_x64, ISPCTarget::generic_i1x64},

    // Several notes here.
    // Even though sse41* targets are aliases for sse4 and avx1_i32x4 is alias for sse4_i32x4,
    // they should be present in this map.
    // Also a reminder that "sse4" in ISPC targets means "sse42".
    {ISPCTarget::avx2vnni_i32x4, ISPCTarget::avx2_i32x4},
    {ISPCTarget::avx2_i32x4, ISPCTarget::avx1_i32x4},
    {ISPCTarget::avx1_i32x4, ISPCTarget::sse4_i32x4},
    {ISPCTarget::sse4_i32x4, ISPCTarget::sse41_i32x4},
    {ISPCTarget::sse41_i32x4, ISPCTarget::sse2_i32x4},
    {ISPCTarget::sse2_i32x4, ISPCTarget::generic_i32x4},

    {ISPCTarget::avx2vnni_i32x8, ISPCTarget::avx2_i32x8},
    {ISPCTarget::avx2_i32x8, ISPCTarget::avx1_i32x8},
    {ISPCTarget::avx1_i32x8, ISPCTarget::sse4_i32x8},
    {ISPCTarget::sse4_i32x8, ISPCTarget::sse41_i32x8},
    {ISPCTarget::sse41_i32x8, ISPCTarget::sse2_i32x8},
    {ISPCTarget::sse2_i32x8, ISPCTarget::generic_i32x8},

    {ISPCTarget::avx2vnni_i32x16, ISPCTarget::avx2_i32x16},
    {ISPCTarget::avx2_i32x16, ISPCTarget::avx1_i32x16},
    {ISPCTarget::avx1_i32x16, ISPCTarget::generic_i32x16},

    {ISPCTarget::avx2_i64x4, ISPCTarget::avx1_i64x4},
    {ISPCTarget::avx1_i64x4, ISPCTarget::generic_i64x4},

    {ISPCTarget::avx2_i16x16, ISPCTarget::generic_i16x16},

    {ISPCTarget::avx2_i8x32, ISPCTarget::generic_i8x32},

    {ISPCTarget::sse4_i8x16, ISPCTarget::sse41_i8x16},
    {ISPCTarget::sse41_i8x16, ISPCTarget::generic_i8x16},

    {ISPCTarget::sse4_i16x8, ISPCTarget::sse41_i16x8},
    {ISPCTarget::sse41_i16x8, ISPCTarget::generic_i16x8},

    {ISPCTarget::wasm_i32x4, ISPCTarget::generic_i32x4}

    /*{ISPCTarget::xelp_x8, ISPCTarget::generic_i1x8},
    {ISPCTarget::xelp_x16, ISPCTarget::generic_i1x16},
    {ISPCTarget::xehpg_x8, ISPCTarget::generic_i1x8},
    {ISPCTarget::xehpg_x16, ISPCTarget::generic_i1x16},
    {ISPCTarget::xehpc_x16, ISPCTarget::generic_i1x16},
    {ISPCTarget::xehpc_x32, ISPCTarget::generic_i1x32},
    {ISPCTarget::xelpg_x8, ISPCTarget::generic_i1x8},
    {ISPCTarget::xelpg_x16, ISPCTarget::generic_i1x16},
    {ISPCTarget::xe2hpg_x16, ISPCTarget::generic_i1x16},
    {ISPCTarget::xe2hpg_x32, ISPCTarget::generic_i1x32},
    {ISPCTarget::xe2lpg_x16, ISPCTarget::generic_i1x16},
    {ISPCTarget::xe2lpg_x32, ISPCTarget::generic_i1x32}*/
};
// clang-format on

// Traverse the target hierarchy to find the parent target.
ISPCTarget GetParentTarget(ISPCTarget target) {
    auto it = targetParentMap.find(target);
    if (it != targetParentMap.end()) {
        return it->second;
    }
    return ISPCTarget::none;
}

// Check if the module declares a symbol from the given set of symbols without defining it. The use count doesn't
// matter: the passes create calls to the builtins that core.isph declares after linking, e.g. to __masked_store_i32
// for __pseudo_masked_store_i32, so a declared builtin must be defined even if nothing calls it yet.
bool lHasUnresolvedSymbols(llvm::Module *module, const llvm::StringSet<> &symbols, std::string &unresolvedSymbol) {
    for (llvm::Function &F : module->functions()) {
        auto name = F.getName().str();
        if (F.isDeclaration() && symbols.count(name)) {
            unresolvedSymbol = name;
            return true;
        }
    }
    return false;
}

// Collect the functions whose definitions the bitcode brings into the module, which become internal after linking.
// A function that the bitcode only declares (e.g. cosf or ISPCSync), or that the module already defines with external
// linkage (e.g. an exported function with the name of a helper of the bitcode), belongs to the user or to a library
// and keeps its linkage. A local definition of the module doesn't own the name: the linker renames it and links the
// definition of the bitcode under the name.
void lCollectLinkedDefinitions(llvm::Module *bcModule, llvm::Module *module, llvm::StringSet<> &linkedFunctions) {
    for (llvm::Function &F : bcModule->functions()) {
        auto name = F.getName();
        if (lStartsWithLLVM(name) || F.isDeclaration()) {
            continue;
        }
        llvm::Function *defined = module->getFunction(name);
        if (defined == nullptr || defined->isDeclaration() || defined->hasLocalLinkage()) {
            linkedFunctions.insert(name);
        }
    }
}

llvm::Module *lGetTargetBCModule(ISPCTarget target, ISPCTarget *loadedTarget = nullptr) {
    const BitcodeLib *lib =
        g->target_registry->getISPCTargetLib(target, g->target_os, g->target->getArch(), loadedTarget);
    if (!lib) {
        Error(SourcePos(), "Failed to get target bitcode library for target %s.", ISPCTargetToString(target).c_str());
        return nullptr;
    }
    // The target bitcode is loaded lazily, so linking reads only the bodies of the builtins that the module needs,
    // and linking the parent targets is cheap.
    return lib->getLLVMModule(true);
}

/** Return the first target up the hierarchy whose builtins are not those of the target. The alias targets
    (avx1-i32x4, sse41-*) use the sse4 bitcode, and linking the same bitcode again adds nothing. */
static ISPCTarget lGetParentWithOtherBuiltins(ISPCTarget target) {
    const BitcodeLib *lib = g->target_registry->getISPCTargetLib(target, g->target_os, g->target->getArch());
    ISPCTarget parent = GetParentTarget(target);
    while (parent != ISPCTarget::none &&
           g->target_registry->getISPCTargetLib(parent, g->target_os, g->target->getArch()) == lib) {
        parent = GetParentTarget(parent);
    }
    return parent;
}

/** Collect the functions with external linkage that the builtins of the target and of its parents define: a
    builtin that the module declares must be defined. The most generic target defines most of them, and a parent can
    define others, e.g. the gathers that avx512icl-x16 takes from avx512skx-x16. */
void lCollectAllDefinedFunctions(ISPCTarget target, llvm::StringSet<> &definedFunctions) {
    for (ISPCTarget t = target; t != ISPCTarget::none; t = lGetParentWithOtherBuiltins(t)) {
        // Only the names are needed: free the module, and with it the bitcode buffer of the lazy reader. t becomes
        // the target whose builtins are loaded, as in lLinkBuitinsForTarget().
        std::unique_ptr<llvm::Module> m(lGetTargetBCModule(t, &t));
        for (llvm::Function &F : m->functions()) {
            auto name = F.getName();
            // A local definition can't resolve a declaration of the module, e.g. extern "C" convertmask_i1_i8_16().
            if (!lStartsWithLLVM(name) && !F.isDeclaration() && !F.hasLocalLinkage()) {
                definedFunctions.insert(name);
            }
        }
    }
}

// Link the builtins of the target into the module, and set target to the target whose builtins were loaded, e.g.
// avx512skx-x8-nozmm for avx512skx-x8 when ZMM registers are not used, so that the next parent is looked up from it
// and the same builtins are not loaded again.
void lLinkBuitinsForTarget(llvm::Module *m, ISPCTarget &target, llvm::StringSet<> &functions) {
    llvm::Module *bc = lGetTargetBCModule(target, &target);
    lCollectLinkedDefinitions(bc, m, functions);

    bc->setDataLayout(g->target->getDataLayout()->getStringRepresentation());
    bc->setTargetTriple(m->getTargetTriple());

    lAddBitcodeToModule(bc, m);
}

/** True for a use of a function that is not the callee of a call. */
static bool lIsNotCallee(llvm::Use &use) {
    llvm::CallBase *call = llvm::dyn_cast<llvm::CallBase>(use.getUser());
    return call == nullptr || !call->isCallee(&use);
}

/** Give the base+offsets and factored gathers that the target defines no builtin for a function to take the address
    of. ReplacePseudoMemoryOps expands the calls of these gathers in place, so the symbol has no definition. The uses
    other than calls take an internal function whose body is a call of the gather, which the pass expands like any
    other call. */
static void lDefineAddressTakenGathers(llvm::Module *module) {
    std::vector<llvm::Function *> gathers;
    for (llvm::Function &F : module->functions()) {
        const MemoryOp *op = LookupMemoryOp(F.getName());
        if (F.isDeclaration() && op != nullptr && op->kind() == MemoryOpKind::Gather &&
            op->flavor() == MemoryOpFlavor::Lowered &&
            (op->form() == MemoryOpForm::BaseOffsets || op->form() == MemoryOpForm::Factored) &&
            llvm::any_of(F.uses(), lIsNotCallee)) {
            gathers.push_back(&F);
        }
    }
    for (llvm::Function *F : gathers) {
        llvm::Function *body = llvm::Function::Create(F->getFunctionType(), llvm::GlobalValue::InternalLinkage,
                                                      F->getName() + ".address", module);
        body->copyAttributesFrom(F);
        body->setLinkage(llvm::GlobalValue::InternalLinkage);
        llvm::BasicBlock *entry = llvm::BasicBlock::Create(module->getContext(), "entry", body);
        llvm::SmallVector<llvm::Value *, 8> args;
        for (llvm::Argument &arg : body->args()) {
            args.push_back(&arg);
        }
        llvm::CallInst *call = llvm::CallInst::Create(F, args, "", entry);
        llvm::ReturnInst::Create(module->getContext(), call, entry);
        F->replaceUsesWithIf(body, lIsNotCallee);
    }
}

void lLinkTargetBuiltins(llvm::Module *module, int &debug_num) {
    llvm::StringSet<> targetBuiltins;
    ISPCTarget target = g->target->getISPCTarget();

    // Collect the functions that the target and its parents define. We need
    // this list to check for unresolved symbols: it distinguishes unresolved
    // builtin symbols from unresolved user symbols.
    // If the target is not found in the targetParentMap then symbolsToResolve
    // is just the list of defined builtins functions, i.e., all of them
    // resolved in the target module, so lHasUnresolvedSymbols() will return
    // false later.
    llvm::StringSet<> symbolsToResolve;
    lCollectAllDefinedFunctions(target, symbolsToResolve);

    // Add the target's custom implementations of the various needed builtin
    // functions (e.g. __masked_store_32(), etc) from builtins module for the
    // current target we are compiling for.
    lLinkBuitinsForTarget(module, target, targetBuiltins);

    // Check for unresolved symbols and hierarchically link with the parent
    // (more generic) target's bitcode if needed.
    std::string unresolvedSymbol;
    while (lHasUnresolvedSymbols(module, symbolsToResolve, unresolvedSymbol)) {
        target = lGetParentWithOtherBuiltins(target);
        if (target == ISPCTarget::none) {
            Error(SourcePos(), "Unresolved symbol %s in target bitcode.", unresolvedSymbol.c_str());
            break;
        }

        lLinkBuitinsForTarget(module, target, targetBuiltins);
        debugDumpModule(module, "Parent", debug_num++);
    }

    lSetAsInternal(module, targetBuiltins);
    lDefineAddressTakenGathers(module);
}

void lLinkStdlib(llvm::Module *module) {
    const BitcodeLib *stdlib =
        g->target_registry->getISPCStdLib(g->target->getISPCTarget(), g->target_os, g->target->getArch());
    Assert(stdlib);
    llvm::Module *stdlibBCModule = stdlib->getLLVMModule();

    if (g->isMultiTargetCompilation) {
        for (llvm::Function &F : stdlibBCModule->functions()) {
            if (!F.isDeclaration() && !lStartsWithLLVM(F.getName())) {
                F.setName(F.getName() + g->target->GetTargetSuffix());
            }
        }
    }

    llvm::StringSet<> stdlibFunctions;
    for (llvm::Function &F : stdlibBCModule->functions()) {
        // If compiling with --vectorcall then set calling convention of all
        // functions defined in stdlib and their calls to vectorcall to avoid misoptimization due to
        // calling conventions for the call site and the function
        // declaration/definition.
        if (g->calling_conv == CallingConv::x86_vectorcall) {
            if (!F.isDeclaration()) {
                F.setCallingConv(llvm::CallingConv::X86_VectorCall);
                // Set calling convention for all calls to this function
                for (auto &use : F.uses()) {
                    if (auto *callInst = llvm::dyn_cast<llvm::CallInst>(use.getUser())) {
                        callInst->setCallingConv(llvm::CallingConv::X86_VectorCall);
                    }
                }
            }
        }
    }
    lCollectLinkedDefinitions(stdlibBCModule, module, stdlibFunctions);

    stdlibBCModule->setDataLayout(g->target->getDataLayout()->getStringRepresentation());
    stdlibBCModule->setTargetTriple(module->getTargetTriple());

    lAddBitcodeToModule(stdlibBCModule, module);
    lSetAsInternal(module, stdlibFunctions);
}

void ispc::LinkStandardLibraries(llvm::Module *module, int &debug_num) {
    if (g->includeStdlib) {
        lLinkStdlib(module);
        debugDumpModule(module, "LinkStdlib", debug_num++);
    }

    lLinkCommonBuiltins(module);
    debugDumpModule(module, "LinkCommonBuiltins", debug_num++);

    lLinkTargetBuiltins(module, debug_num);

    // Add float16 conversion functions to llvm.used if the command line option is enabled
    if (g->includeFloat16Conversions) {
        lKeepFloat16Conversions(*module);
    }

    // generic target implementation itself uses some of the pseudo functions
    // and their dependencies that we need to preserve.
    lAddPersistentToLLVMUsed(*module);
    lRemoveUnused(module);
    debugDumpModule(module, "LinkTargetBuiltins", debug_num++);

    lSetInternalLinkageGlobals(module);
    lCheckModuleIntrinsics(module);
    VerifyMemoryOpDeclarations(module);
}
