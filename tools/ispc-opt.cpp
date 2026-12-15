/*
  Copyright (c) 2024-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

#include "ispc.h"
#include "llvmutil.h"
#include "opt.h"
#include "opt/ISPCPasses.h"
#include "target_enums.h"
#include "util.h"

#include "llvm/Support/CommandLine.h"
#include <llvm/Support/Signals.h>
#if ISPC_LLVM_VERSION >= ISPC_LLVM_14_0
#include <llvm/MC/TargetRegistry.h>
#else
#include <llvm/Support/TargetRegistry.h>
#endif
#if ISPC_LLVM_VERSION >= ISPC_LLVM_16_0
#include <llvm/IRPrinter/IRPrintingPasses.h>
#else
#include <llvm/IR/IRPrintingPasses.h>
#endif
#include "llvm/IR/LLVMContext.h"
#include "llvm/IRReader/IRReader.h"
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/ToolOutputFile.h>
#include <llvm/TargetParser/Triple.h>
#if ISPC_LLVM_VERSION < ISPC_LLVM_22_0
#include <llvm/Target/TargetMachine.h>
#endif

using namespace llvm;

static cl::opt<int> Addressing("addressing", cl::desc("Select 32- or 64-bit addressing."), cl::init(32),
                               cl::value_desc("model"));
static cl::opt<std::string> Passes("passes", cl::desc("Passes to run"));
static cl::opt<bool> PrintPasses("print-passes", cl::desc("Print passes"));
static cl::opt<std::string> InputFilename(cl::Positional, cl::desc("<input bitcode file>"), cl::init("-"),
                                          cl::value_desc("filename"));
static cl::opt<std::string> OutputFilename("o", cl::desc("Override output filename"), cl::value_desc("filename"));
static cl::opt<std::string> TargetTarget("target", cl::desc("ISPC target"), cl::value_desc("target"));
static cl::opt<std::string> TargetArch("arch", cl::desc("ISPC target architecture"), cl::value_desc("arch"));
static cl::opt<std::string> TargetCPU("cpu", cl::desc("ISPC target CPU"), cl::value_desc("cpu"));
// TODO: target-os

static void lSignal(void *) {
    using namespace ispc;
    FATAL("Unhandled signal sent to process; terminating.");
}

/** Returns the ISPC architecture of an LLVM target triple, or Arch::none for
    an empty triple or an architecture that ISPC doesn't target. */
static ispc::Arch lArchFromTriple(StringRef tripleStr) {
    switch (llvm::Triple(tripleStr).getArch()) {
    case llvm::Triple::x86:
        return ispc::Arch::x86;
    case llvm::Triple::x86_64:
        return ispc::Arch::x86_64;
    case llvm::Triple::arm:
    case llvm::Triple::thumb:
        return ispc::Arch::arm;
    case llvm::Triple::aarch64:
        return ispc::Arch::aarch64;
    case llvm::Triple::riscv64:
        return ispc::Arch::riscv64;
    case llvm::Triple::ppc64le:
        return ispc::Arch::ppc64le;
    case llvm::Triple::wasm32:
        return ispc::Arch::wasm32;
    case llvm::Triple::wasm64:
        return ispc::Arch::wasm64;
    case llvm::Triple::spir64:
        return ispc::Arch::xe64;
    default:
        return ispc::Arch::none;
    }
}

/** Returns the data layout of an LLVM target triple, which holds the OS and ABI
    too, or an empty string if LLVM doesn't know the architecture. */
static std::string lTripleDataLayout(StringRef tripleStr) {
    llvm::Triple triple(tripleStr);
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    return triple.computeDataLayout();
#else
    std::string error;
    const llvm::Target *target = llvm::TargetRegistry::lookupTarget(triple.str(), error);
    if (!target) {
        return "";
    }
#if ISPC_LLVM_VERSION >= ISPC_LLVM_21_0
    std::unique_ptr<llvm::TargetMachine> tm(
        target->createTargetMachine(triple, "", "", llvm::TargetOptions(), std::nullopt));
#else
    std::unique_ptr<llvm::TargetMachine> tm(
        target->createTargetMachine(triple.str(), "", "", llvm::TargetOptions(), std::nullopt));
#endif
    return tm ? tm->createDataLayout().getStringRepresentation() : "";
#endif
}

/** Creates the ISPC target of --target, --arch and --cpu once the parser has
    read the target triple of the module, as llc creates its target machine.
    Without --arch, the architecture is the one of the triple, and without a
    triple, the one of the ISPC target. A module without a data layout gets the
    layout of its triple, as opt does, or without a triple the layout of the
    ISPC target, so that the alignments the IR omits are resolved with it. */
static std::optional<std::string> lCreateTarget(StringRef tripleStr, StringRef layoutStr) {
    ispc::Arch arch = TargetArch.empty() ? lArchFromTriple(tripleStr) : ispc::ParseArch(TargetArch.getValue());
    const char *cpu = TargetCPU.empty() ? nullptr : TargetCPU.getValue().c_str();
    // As in ispc, --cpu without --target selects the target from the CPU.
    ispc::ISPCTarget target = !TargetTarget.empty() ? ispc::ParseISPCTarget(TargetTarget.getValue())
                                                    : (cpu ? ispc::ISPCTarget::none : ispc::ISPCTarget::host);
#ifdef ISPC_WASM_ENABLED
    // As in ispc, wasm-i32x4 defaults to wasm32, and WebAssembly targets the
    // web, with wasm-i32x4 by default.
    if (target == ispc::ISPCTarget::wasm_i32x4 && arch == ispc::Arch::none) {
        arch = ispc::Arch::wasm32;
    }
    if (arch == ispc::Arch::wasm32 || arch == ispc::Arch::wasm64) {
        ispc::g->target_os = ispc::TargetOS::web;
        if (TargetTarget.empty()) {
            target = ispc::ISPCTarget::wasm_i32x4;
        }
    }
#endif
    ispc::g->target = new ispc::Target(arch, cpu, target, ispc::PICLevel::NotPIC, ispc::MCModel::Default, false);
    if (!ispc::g->target->isValid() || !layoutStr.empty()) {
        return std::nullopt;
    }
    std::string layout = tripleStr.empty() ? "" : lTripleDataLayout(tripleStr);
    return layout.empty() ? ispc::g->target->getDataLayout()->getStringRepresentation() : layout;
}

static void lPrintPassName(StringRef PassName, raw_ostream &OS) { OS << "  " << PassName << "\n"; }

static void lPrintPasses(raw_ostream &OS) {
    OS << "Module passes:\n";
#define MODULE_PASS(NAME, CREATE_PASS) lPrintPassName(NAME, OS);
#include "opt/ISPCPassRegistry.def"

    OS << "Function passes:\n";
#define FUNCTION_PASS(NAME, CREATE_PASS) lPrintPassName(NAME, OS);
#include "opt/ISPCPassRegistry.def"
}

static bool lAddPass(ispc::DebugModulePassManager &PM, const std::string &PassName) {
    using namespace ispc;
#define MODULE_PASS(NAME, CREATE_PASS)                                                                                 \
    if (PassName == (NAME)) {                                                                                          \
        PM.addModulePass(CREATE_PASS);                                                                                 \
        return true;                                                                                                   \
    }
#define FUNCTION_PASS(NAME, CREATE_PASS)                                                                               \
    if (PassName == (NAME)) {                                                                                          \
        PM.initFunctionPassManager();                                                                                  \
        PM.addFunctionPass(CREATE_PASS);                                                                               \
        PM.commitFunctionToModulePassManager();                                                                        \
        return true;                                                                                                   \
    }
#include "opt/ISPCPassRegistry.def"

    ispc::Error(ispc::SourcePos(), "Unknown pass: %s", PassName.c_str());
    return false;
}

int main(int argc, char **argv) {
    llvm::sys::AddSignalHandler(lSignal, nullptr);
    // initialize available LLVM targets
#ifdef ISPC_X86_ENABLED
    LLVMInitializeX86TargetInfo();
    LLVMInitializeX86Target();
    LLVMInitializeX86AsmPrinter();
    LLVMInitializeX86AsmParser();
    LLVMInitializeX86Disassembler();
    LLVMInitializeX86TargetMC();
#endif

#ifdef ISPC_ARM_ENABLED
    LLVMInitializeARMTargetInfo();
    LLVMInitializeARMTarget();
    LLVMInitializeARMAsmPrinter();
    LLVMInitializeARMAsmParser();
    LLVMInitializeARMDisassembler();
    LLVMInitializeARMTargetMC();

    LLVMInitializeAArch64TargetInfo();
    LLVMInitializeAArch64Target();
    LLVMInitializeAArch64AsmPrinter();
    LLVMInitializeAArch64AsmParser();
    LLVMInitializeAArch64Disassembler();
    LLVMInitializeAArch64TargetMC();
#endif

#ifdef ISPC_RISCV_ENABLED
    LLVMInitializeRISCVTargetInfo();
    LLVMInitializeRISCVTarget();
    LLVMInitializeRISCVAsmPrinter();
    LLVMInitializeRISCVAsmParser();
    LLVMInitializeRISCVDisassembler();
    LLVMInitializeRISCVTargetMC();
#endif

#ifdef ISPC_PPC64_ENABLED
    LLVMInitializePowerPCTargetInfo();
    LLVMInitializePowerPCTarget();
    LLVMInitializePowerPCAsmPrinter();
    LLVMInitializePowerPCAsmParser();
    LLVMInitializePowerPCDisassembler();
    LLVMInitializePowerPCTargetMC();
#endif

#ifdef ISPC_WASM_ENABLED
    LLVMInitializeWebAssemblyAsmParser();
    LLVMInitializeWebAssemblyAsmPrinter();
    LLVMInitializeWebAssemblyDisassembler();
    LLVMInitializeWebAssemblyTarget();
    LLVMInitializeWebAssemblyTargetInfo();
    LLVMInitializeWebAssemblyTargetMC();
#endif

    cl::ParseCommandLineOptions(argc, argv);

    if (PrintPasses) {
        lPrintPasses(outs());
        return 0;
    }

    ispc::g = new ispc::Globals;
    ispc::g->disableTargetValidation = true;
    LLVMContext *ctx = ispc::g->ctx;

    if (Addressing == 64) {
        ispc::g->opt.force32BitAddressing = false;
    } else if (Addressing == 32) {
        ispc::g->opt.force32BitAddressing = true;
    } else {
        ispc::Error(ispc::SourcePos(), "Invalid addressing model");
        return 1;
    }

    if (!TargetArch.empty() && ispc::ParseArch(TargetArch.getValue()) == ispc::Arch::error) {
        ispc::Error(ispc::SourcePos(), "Unsupported architecture: %s", TargetArch.getValue().c_str());
        return 1;
    }

    if (Passes.empty()) {
        ispc::Error(ispc::SourcePos(), "No pass specified");
        return 1;
    }

    // If it is true then LLVM Assembly won't be read.
    ctx->setDiscardValueNames(false);

    SMDiagnostic err;
    std::error_code EC;

    auto M = parseIRFile(InputFilename, err, *ctx, ParserCallbacks(lCreateTarget));
    if (!M) {
        err.print(argv[0], errs());
        return 1;
    }
    if (!ispc::g->target || !ispc::g->target->isValid()) {
        ispc::Error(ispc::SourcePos(), "Unsupported target\n");
        return 1;
    }

    ispc::InitLLVMUtil(ctx, *ispc::g->target);

    ToolOutputFile Out(OutputFilename, EC, sys::fs::OF_None);
    if (EC) {
        ispc::Error(ispc::SourcePos(), "Error opening output file: %s: %s", OutputFilename.c_str(),
                    EC.message().c_str());
        return 1;
    }

    ispc::DebugModulePassManager PM(*M, 0);

    // TODO: support multiple passes separated by comma.
    if (!lAddPass(PM, Passes)) {
        return 1;
    }
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
    // Metadata nodes keep persistent IDs, so renumber them for canonical output as opt does.
    PM.addModulePass(PrintModulePass(Out.os(), "", /*ShouldPreserveUseListOrder=*/false, /*EmitSummaryIndex=*/false,
                                     /*ShouldRenumberMetadata=*/true));
#else
    PM.addModulePass(PrintModulePass(Out.os(), ""));
#endif

    PM.run();
    Out.keep();

    return 0;
}
