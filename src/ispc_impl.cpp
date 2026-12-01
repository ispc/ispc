/*
  Copyright (c) 2025-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

// Platform-specific headers must come first on Windows
#if defined(_WIN32) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <intrin.h>
#include <windows.h>
#endif

// ISPC headers
#include "args.h"
#include "binary_type.h"
#include "ispc.h"
#include "ispc/ispc.h"
#include "target_registry.h"
#include "type.h"
#include "util.h"

// LLVM core headers
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/DynamicLibrary.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/ToolOutputFile.h>
#include <llvm/TargetParser/Host.h>

#ifdef ISPC_JIT_ON
// LLVM JIT headers
#include <llvm/ExecutionEngine/ExecutionEngine.h>
#include <llvm/ExecutionEngine/JITSymbol.h>
#include <llvm/ExecutionEngine/Orc/CompileUtils.h>
#include <llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h>
#include <llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
#include <llvm/Support/LibraryOptionsContext.h>
#endif
#include <llvm/Target/TargetMachine.h>
#endif

// Standard C++ headers
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>

// Platform-specific headers
#ifdef ISPC_HOST_IS_WINDOWS
#include <malloc.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#ifdef __linux__
#include <alloca.h>
#endif
#endif
#include <stdlib.h>

#ifdef ISPC_IS_LIBRARY
// Get the path of the current shared library
static std::string getISPCLibraryPath() {
#ifdef ISPC_HOST_IS_WINDOWS
    HMODULE hModule = NULL;
    if (GetModuleHandleEx(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          (LPCTSTR)getISPCLibraryPath, &hModule)) {
        char path[MAX_PATH];
        DWORD result = GetModuleFileName(hModule, path, MAX_PATH);
        if (result > 0 && result < MAX_PATH) {
            std::string libPath(path);
            if (llvm::sys::fs::exists(libPath) &&
                (libPath.find("ispc") != std::string::npos && libPath.find(".dll") != std::string::npos)) {
                return libPath;
            }
        }
    }
#else
    Dl_info dl_info;
    // Use the address of this function to find the current library
    if (dladdr((void *)getISPCLibraryPath, &dl_info) && dl_info.dli_fname && strlen(dl_info.dli_fname) > 0) {
        std::string libPath(dl_info.dli_fname);
        // Sanity check: ensure path is not empty and exists
        if (!libPath.empty() && llvm::sys::fs::exists(libPath)) {
            // Additional check: make sure this looks like a library file
            if (libPath.find("libispc") != std::string::npos &&
                (libPath.find(".so") != std::string::npos || libPath.find(".dylib") != std::string::npos)) {
                return libPath;
            }
        }
    }
#endif
    return "";
}

static void initializePaths(const char *ISPCLibraryPath) {
    llvm::SmallString<128> includeDir(ISPCLibraryPath);
    llvm::sys::path::remove_filename(includeDir); // Remove libispc.so -> /path/to/lib
    llvm::sys::path::remove_filename(includeDir); // Remove lib -> /path/to
    llvm::sys::path::append(includeDir, "include", "stdlib");
    ispc::g->includePath.push_back(std::string(includeDir.c_str()));
}
#endif

namespace ispc {

#ifdef ISPC_IS_LIBRARY
// Cache the library path
static std::string g_libPath;
#endif

// Class for managing global state during compilation
class GlobalStateGuard {
  public:
    GlobalStateGuard() : savedModule(m), savedTarget(g->target) {}

    ~GlobalStateGuard() {
        // Restore global state
        m = savedModule;
        g->target = savedTarget;
    }

  private:
    Module *savedModule;
    Target *savedTarget;
};

// Makes an engine's Globals the current ones (g) for the duration of an
// engine call, so that the options and target of one engine are not changed by
// creating or using another one. Engines without their own Globals (outside
// the library build) use the current ones.
class EngineGlobalsScope {
  public:
    explicit EngineGlobalsScope(Globals *engineGlobals) : savedGlobals(g) {
        if (engineGlobals != nullptr) {
            g = engineGlobals;
        }
    }

    ~EngineGlobalsScope() { g = savedGlobals; }

    EngineGlobalsScope(const EngineGlobalsScope &) = delete;
    EngineGlobalsScope &operator=(const EngineGlobalsScope &) = delete;

  private:
    Globals *savedGlobals;
};

/**
 * @brief Implementation class for ISPCEngine
 *
 * This class handles both traditional ISPC compilation and JIT compilation.
 * It manages LLVM JIT state, user-provided runtime functions, and compilation
 * configuration. The class is designed to be used through the ISPCEngine
 * public interface.
 *
 * For JIT compilation, users must provide runtime functions via SetJitRuntimeFunctions()
 * before calling CompileFromFileToJit(). The JIT engine will resolve ISPC runtime
 * calls (ISPCLaunch, ISPCSync, ISPCAlloc) to these user-provided implementations.
 */
class ISPCEngine::Impl {
  public:
    Impl() {
        m_output.type = Module::OutputType::Object; // Default output type
    }

    // The engine's own options, target and LLVM context in the library build.
    // Declared first, so that it outlives everything that refers to it.
    std::unique_ptr<Globals> m_globals;

    // Fields populated by ParseCommandLineArgs
    std::string m_file;
    Arch m_arch{Arch::none};
    std::string m_cpu;
    std::vector<ISPCTarget> m_targets;
    Module::Output m_output;
    std::vector<std::string> m_linkFileNames;
    bool m_isHelpMode{false};
    bool m_isLinkMode{false};

#ifdef ISPC_JIT_ON
    // JIT-related fields
    bool m_isJitMode{false};
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
    // The library options (e.g. -x86-asm-syntax) of m_jit's TargetMachine,
    // which reads them during code generation. Declared before m_jit so that
    // they outlive it.
    std::unique_ptr<llvm::cl::LibraryOptionsContext> m_jitLibraryOptions;
#endif
    std::unique_ptr<llvm::orc::LLJIT> m_jit;
    // How m_jit runs code in this process, which the target for it takes.
    JitHost m_jitHost;

    // User-provided runtime functions storage
    // Maps function name to function pointer for runtime functions
    std::map<std::string, void *> m_runtimeFunctions;
#endif

    bool IsLinkMode() const { return m_isLinkMode; }

    int Compile() {
        // Validate input file
        if (!ValidateInput(m_file)) {
            return 1;
        }
        // Validate output files
        ValidateOutput(m_output);

        if (g->enableTimeTrace) {
            llvm::timeTraceProfilerInitialize(g->timeTraceGranularity, "ispc");
        }

        int ret = 0;
        {
            llvm::TimeTraceScope TimeScope("ExecuteISPCEngine");
            ret = Module::CompileAndOutput(m_file.c_str(), m_arch, m_cpu.empty() ? nullptr : m_cpu.c_str(), m_targets,
                                           m_output);
        }

        if (g->enableTimeTrace) {
            // Write to file only if compilation is successful.
            if ((ret == 0) && (!m_output.out.empty())) {
                writeCompileTimeFile(m_output.out.c_str());
            }
            llvm::timeTraceProfilerCleanup();
        }
        return ret;
    }

    int Link() {
        std::string filename = !m_output.out.empty() ? m_output.out : "";
        return Module::LinkAndOutput(m_linkFileNames, m_output.type, std::move(filename));
    }

    int Execute() {
        // TODO!: remove the global state.
        GlobalStateGuard guard; // The guard to protect global state

        if (m_isLinkMode) {
            return Link();
        } else if (m_isHelpMode) {
            return 0;
        } else {
            return Compile();
        }
    }

#ifdef ISPC_JIT_ON
    int CompileFromFileToJit(const std::string &filename) {
        if (!ValidateInput(filename, false)) { // Don't allow stdin for JIT
            return 1;
        }

        // JIT compilation only supports single target compilation
        if (m_targets.size() > 1) {
            Error(SourcePos(), "JIT compilation only supports single target compilation.");
            return 1;
        }

        // Prepare the JIT if needed: ORC chooses how it runs code in this
        // process, which the target needs before it is created.
        llvm::orc::LLJITBuilder jitBuilder;
        if (!m_isJitMode && !PrepareJit(jitBuilder)) {
            return 1;
        }

        // Compile ISPC file to LLVM module. This also creates the target.
        auto llvmModule = Module::CompileToLLVMModule(filename.c_str(), m_arch, m_cpu.empty() ? nullptr : m_cpu.c_str(),
                                                      m_targets, m_jitHost);
        if (!llvmModule) {
            return 1;
        }

        // Initialize JIT if needed
        if (!m_isJitMode && !InitializeJit(jitBuilder)) {
            return 1;
        }
        Module::PrepareForCodegen(llvmModule.get());

        // Create a fresh context for this module
        auto context = std::make_unique<llvm::LLVMContext>();
        auto tsm = llvm::orc::ThreadSafeModule(std::move(llvmModule), llvm::orc::ThreadSafeContext(std::move(context)));

        auto addResult = m_jit->addIRModule(std::move(tsm));
        if (addResult) {
            Error(SourcePos(), "Failed to add module to JIT: %s", llvm::toString(std::move(addResult)).c_str());
            return 1;
        }

        return 0;
    }
#else
    int CompileFromFileToJit(const std::string &filename) {
        Error(SourcePos(), "JIT compilation is not supported in this build");
        return 1;
    }
#endif

#ifdef ISPC_JIT_ON
    void *GetJitFunction(const std::string &functionName) {
        if (!m_isJitMode) {
            Error(SourcePos(), "JIT mode is not active.");
            return nullptr;
        }

        if (functionName.empty()) {
            Error(SourcePos(), "Function name cannot be empty.");
            return nullptr;
        }

        // Look up the function symbol in the JIT
        auto symbolOrError = m_jit->lookup(functionName);
        if (!symbolOrError) {
            Error(SourcePos(), "Function '%s' not found in JIT: %s", functionName.c_str(),
                  llvm::toString(symbolOrError.takeError()).c_str());
            return nullptr;
        }

        // Get the function address - ExecutorAddr can be converted to uintptr_t
        auto address = symbolOrError->getValue();
        // Use union for safe type conversion
        union {
            uintptr_t addr;
            void *ptr;
        } converter;
        converter.addr = static_cast<uintptr_t>(address);
        return converter.ptr;
    }
#else
    void *GetJitFunction(const std::string &functionName) {
        Error(SourcePos(), "JIT compilation is not supported in this build");
        return nullptr;
    }
#endif

#ifdef ISPC_JIT_ON
    void ClearJitCode() {
        if (m_isJitMode && m_jit) {
            // Clear JIT code by resetting the JIT engine
            // Set mode to false first to prevent re-entry
            m_isJitMode = false;

            // Clear all dylibs first to clean up modules properly
            // LLVM's clear() method returns an Error, but for cleanup we ignore failures
            auto &MainJD = m_jit->getMainJITDylib();
            if (auto err = MainJD.clear()) {
                // Log the error but continue with cleanup - this is a best-effort operation
                // During shutdown, some cleanup operations may fail due to destruction order
                llvm::consumeError(std::move(err));
            }

            // Reset the JIT engine - this should not throw in normal circumstances
            m_jit.reset();
        }
    }
#else
    void ClearJitCode() {
        Warning(SourcePos(), "JIT compilation is not supported in this build - ignoring ClearJitCode call");
    }
#endif

#ifdef ISPC_JIT_ON
    bool IsJitMode() const { return m_isJitMode; }
#else
    bool IsJitMode() const { return false; }
#endif

#ifdef ISPC_JIT_ON
    bool SetJitRuntimeFunction(const std::string &functionName, void *functionPtr) {
        if (functionName.empty()) {
            Error(SourcePos(), "Runtime function name cannot be empty");
            return false;
        }

        if (!functionPtr) {
            Error(SourcePos(), "Runtime function pointer cannot be null");
            return false;
        }

        m_runtimeFunctions[functionName] = functionPtr;
        return true;
    }
#else
    bool SetJitRuntimeFunction(const std::string &functionName, void *functionPtr) {
        Error(SourcePos(), "JIT compilation is not supported in this build");
        return false;
    }
#endif

#ifdef ISPC_JIT_ON
    void ClearJitRuntimeFunction(const std::string &functionName) {
        // Clear specific function
        m_runtimeFunctions.erase(functionName);
    }
#else
    void ClearJitRuntimeFunction(const std::string &functionName) {
        Warning(SourcePos(), "JIT compilation is not supported in this build - ignoring ClearJitRuntimeFunction call");
    }
#endif

#ifdef ISPC_JIT_ON
    void ClearJitRuntimeFunctions() {
        // Clear all functions
        m_runtimeFunctions.clear();
    }
#else
    void ClearJitRuntimeFunctions() {
        Warning(SourcePos(), "JIT compilation is not supported in this build - ignoring ClearJitRuntimeFunctions call");
    }
#endif

#ifdef ISPC_JIT_ON
    void ReleaseJitForShutdown() {
        // Release JIT pointer to avoid destruction order issues during shutdown
        // This prevents LLVM from trying to clean up contexts/modules that may
        // have already been destroyed, which can cause segmentation faults
        if (m_jit) {
            // Store the released pointer to acknowledge we're intentionally leaking it
            // during shutdown to avoid LLVM destruction order issues
            [[maybe_unused]] auto *leaked_jit = m_jit.release();
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
            // The leaked JIT keeps pointing to its library options.
            [[maybe_unused]] auto *leaked_options = m_jitLibraryOptions.release();
#endif
        }
    }
#else
    void ReleaseJitForShutdown() {
        // No-op when JIT is not supported
    }
#endif

#ifdef ISPC_JIT_ON
    // Prepares the builder of the JIT, which configures the triple,
    // TargetOptions and relocation and code models of the code it runs (e.g.
    // PIC and the small code model with JITLink), and keeps them in m_jitHost.
    bool PrepareJit(llvm::orc::LLJITBuilder &jitBuilder) {
        auto jtmbOrError = llvm::orc::JITTargetMachineBuilder::detectHost();
        if (!jtmbOrError) {
            Error(SourcePos(), "Failed to detect the JIT host: %s", llvm::toString(jtmbOrError.takeError()).c_str());
            return false;
        }
        jitBuilder.setJITTargetMachineBuilder(std::move(*jtmbOrError));
        if (auto err = jitBuilder.prepareForConstruction()) {
            Error(SourcePos(), "Failed to prepare JIT engine: %s", llvm::toString(std::move(err)).c_str());
            return false;
        }
        const llvm::orc::JITTargetMachineBuilder &jtmb = *jitBuilder.getJITTargetMachineBuilder();
        m_jitHost = {jtmb.getTargetTriple(),    jtmb.getCPU(),      jtmb.getFeatures().getString(), jtmb.getOptions(),
                     jtmb.getRelocationModel(), jtmb.getCodeModel()};
        return true;
    }

    // Creates the JIT from the builder that PrepareJit() prepared.
    bool InitializeJit(llvm::orc::LLJITBuilder &jitBuilder) {
        Target *target = g->target;
        if (!target || !target->IsForJit() || !target->GetTargetMachine()) {
            Error(SourcePos(), "No target machine for JIT compilation.");
            return false;
        }

#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
        // The target's TargetOptions point to the library options in g->ctx,
        // which is deleted when another engine is created. Give the JIT its own
        // copy.
        auto libraryOptions = std::make_unique<llvm::cl::LibraryOptionsContext>();
        libraryOptions->assign(g->ctx->getLibraryOptions());
        const llvm::cl::LibraryOptionsContext *jitLibraryOptions = libraryOptions.get();
#endif

        // Compile with a TargetMachine that the target creates like its own,
        // which it made from m_jitHost: the module was optimized for it and
        // has its triple and data layout.
        jitBuilder.setDataLayout(*target->getDataLayout());
        jitBuilder.setCompileFunctionCreator(
            [=](llvm::orc::JITTargetMachineBuilder)
                -> llvm::Expected<std::unique_ptr<llvm::orc::IRCompileLayer::IRCompiler>> {
                std::unique_ptr<llvm::TargetMachine> tm = target->CreateTargetMachine();
                if (!tm) {
                    return llvm::make_error<llvm::StringError>("Failed to create the target machine",
                                                               llvm::inconvertibleErrorCode());
                }
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
                tm->Options.MCOptions.LibraryOptions = jitLibraryOptions;
#endif
                return std::make_unique<llvm::orc::TMOwningSimpleCompiler>(std::move(tm));
            });
        auto jitOrError = jitBuilder.create();

        if (!jitOrError) {
            Error(SourcePos(), "Failed to create JIT engine: %s", llvm::toString(jitOrError.takeError()).c_str());
            return false;
        }

        m_jit = std::move(*jitOrError);
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
        // Replaced after m_jit, as a JIT left by a failed initialization may
        // still use the previous options.
        m_jitLibraryOptions = std::move(libraryOptions);
#endif

        // Add process symbols generator to find runtime functions from the current process
        auto processSymbolsGenerator =
            llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(m_jit->getDataLayout().getGlobalPrefix());

        if (!processSymbolsGenerator) {
            Error(SourcePos(), "Failed to create process symbols generator: %s",
                  llvm::toString(processSymbolsGenerator.takeError()).c_str());
            return false;
        }

        m_jit->getMainJITDylib().addGenerator(std::move(*processSymbolsGenerator));

        // Define user-provided runtime symbols if they are available
        if (!m_runtimeFunctions.empty()) {
            auto &JD = m_jit->getMainJITDylib();
            llvm::orc::SymbolMap symbols;

            for (const auto &[name, ptr] : m_runtimeFunctions) {
                symbols[m_jit->mangleAndIntern(name)] = {llvm::orc::ExecutorAddr::fromPtr(ptr),
                                                         llvm::JITSymbolFlags::Exported};
            }

            auto materializer = llvm::orc::absoluteSymbols(symbols);
            if (auto err = JD.define(materializer)) {
                Error(SourcePos(), "Failed to define runtime symbols: %s", llvm::toString(std::move(err)).c_str());
                return false;
            }
        }

        m_isJitMode = true;
        return true;
    }
#else
    bool InitializeJit() {
        Error(SourcePos(), "JIT compilation is not supported in this build");
        return false;
    }
#endif

  private:
    static void writeCompileTimeFile(const char *outFileName) {
        llvm::SmallString<128> jsonFileName(outFileName);
        jsonFileName.append(".json");
        llvm::sys::fs::OpenFlags flags = llvm::sys::fs::OF_Text;
        std::error_code error;
        std::unique_ptr<llvm::ToolOutputFile> of(new llvm::ToolOutputFile(jsonFileName.c_str(), error, flags));

        if (error) {
            Error(SourcePos(), "Cannot open json file \"%s\".\n", jsonFileName.c_str());
            return;
        }

        llvm::raw_fd_ostream &fos(of->os());
        llvm::timeTraceProfilerWrite(fos);
        of->keep();
    }
};

bool Initialize() {
    // Check if already initialized
    if (g != nullptr) {
        return true;
    }

    // Initialize available LLVM targets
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

    // Initialize globals
    g = new Globals;

#ifdef ISPC_IS_LIBRARY
    g_libPath = getISPCLibraryPath();
#endif

    return true;
}

std::unique_ptr<ISPCEngine> ISPCEngine::CreateFromCArgs(int argc, char *argv[]) {
    // Check if library is initialized
    if (g == nullptr) {
        return nullptr;
    }

    auto instance = std::unique_ptr<ISPCEngine>(new ISPCEngine());

#ifdef ISPC_IS_LIBRARY
    // When used as a library, each engine has its own Globals instance to
    // ensure complete state isolation. It is made current for each call.
    instance->pImpl->m_globals = std::make_unique<Globals>();
#endif
    EngineGlobalsScope scope(instance->pImpl->m_globals.get());
#ifdef ISPC_IS_LIBRARY
    // Initialize library-specific paths for the fresh globals instance
    initializePaths(g_libPath.c_str());
#endif

    // Create argv array with dummy program name as first argument
    std::vector<char *> argvWithProgName(argc + 1);
    const char dummyProgName[] = "ispc";
    argvWithProgName[0] = const_cast<char *>(dummyProgName);
    for (int i = 0; i < argc; ++i) {
        argvWithProgName[i + 1] = argv[i];
    }

    // Parse command line options
    ArgsParseResult parseResult =
        ParseCommandLineArgs(argc + 1, argvWithProgName.data(), instance->pImpl->m_file, instance->pImpl->m_arch,
                             instance->pImpl->m_cpu, instance->pImpl->m_targets, instance->pImpl->m_output,
                             instance->pImpl->m_linkFileNames, instance->pImpl->m_isLinkMode);

    if (parseResult == ArgsParseResult::failure) {
        return nullptr;
    }

    instance->pImpl->m_isHelpMode = (parseResult == ArgsParseResult::help_requested);

    return instance;
}

std::unique_ptr<ISPCEngine> ISPCEngine::CreateFromArgs(const std::vector<std::string> &args) {
    // Convert vector to argc/argv format
    int argc = args.size();
    std::vector<std::string> argsCopy(args); // Keep a copy to ensure lifetime
    std::vector<char *> argv(argc);

    for (int i = 0; i < argc; ++i) {
        argv[i] = const_cast<char *>(argsCopy[i].c_str());
    }

    return ISPCEngine::CreateFromCArgs(argc, argv.data());
}

ISPCEngine::ISPCEngine() : pImpl(std::make_unique<Impl>()) {}

ISPCEngine::~ISPCEngine() {
    if (pImpl) {
        pImpl->ReleaseJitForShutdown();
    }
}

void Shutdown() {
    // Free all bookkept objects.
    BookKeeper::in().freeAll();

    // Clean up global state
    if (g != nullptr) {
        delete g;
        g = nullptr;
    }
}

int ISPCEngine::Execute() {
    EngineGlobalsScope scope(pImpl->m_globals.get());
    return pImpl->Execute();
}

int ISPCEngine::CompileFromFileToJit(const std::string &filename) {
    EngineGlobalsScope scope(pImpl->m_globals.get());
    return pImpl->CompileFromFileToJit(filename);
}

void *ISPCEngine::GetJitFunction(const std::string &functionName) {
    EngineGlobalsScope scope(pImpl->m_globals.get());
    return pImpl->GetJitFunction(functionName);
}

bool ISPCEngine::IsJitMode() const { return pImpl->IsJitMode(); }

void ISPCEngine::ClearJitCode() {
    EngineGlobalsScope scope(pImpl->m_globals.get());
    pImpl->ClearJitCode();
}

bool ISPCEngine::SetJitRuntimeFunction(const std::string &functionName, void *functionPtr) {
    EngineGlobalsScope scope(pImpl->m_globals.get());
    return pImpl->SetJitRuntimeFunction(functionName, functionPtr);
}

void ISPCEngine::ClearJitRuntimeFunction(const std::string &functionName) {
    EngineGlobalsScope scope(pImpl->m_globals.get());
    pImpl->ClearJitRuntimeFunction(functionName);
}

void ISPCEngine::ClearJitRuntimeFunctions() {
    EngineGlobalsScope scope(pImpl->m_globals.get());
    pImpl->ClearJitRuntimeFunctions();
}

// Function that uses C-style argc/argv interface
int CompileFromCArgs(int argc, char *argv[]) {
    // Check if library is initialized
    if (g == nullptr) {
        return 1;
    }

    auto instance = ISPCEngine::CreateFromCArgs(argc, argv);
    if (!instance) {
        return 1;
    }

    return instance->Execute();
}

int CompileFromArgs(const std::vector<std::string> &args) {
    // Convert vector to argc/argv format
    int argc = args.size();
    std::vector<std::string> argsCopy(args); // Keep a copy to ensure lifetime
    std::vector<char *> argv(argc);

    for (int i = 0; i < argc; ++i) {
        argv[i] = const_cast<char *>(argsCopy[i].c_str());
    }

    return CompileFromCArgs(argc, argv.data());
}

} // namespace ispc
