========================
Intel® ISPC User's Guide
========================

The Intel® Implicit SPMD Program Compiler (Intel® ISPC) is a compiler for
writing SPMD (single program multiple data) programs to run on the CPU and GPU.
The SPMD
programming approach is widely known to graphics and GPGPU programmers; it
is used for GPU shaders and CUDA\* and OpenCL\* kernels, for example.  The
main idea behind SPMD is that one writes programs as if they were operating
on a single data element (a pixel for a pixel shader, for example), but
then the underlying hardware and runtime system executes multiple
invocations of the program in parallel with different inputs (the values
for different pixels, for example).

The main goals behind ``ispc`` are to:

* Build a variant of the C programming language that delivers good
  performance to performance-oriented programmers who want to run SPMD
  programs on CPUs and GPUs.
* Provide a thin abstraction layer between the programmer and the
  hardware--in particular, to follow the lesson from C for serial programs
  of having an execution and data model where the programmer can cleanly
  reason about the mapping of their source program to compiled assembly
  language and the underlying hardware.
* Harness the computational power of Single Program, Multiple Data (SIMD) vector
  units without the extremely low-productivity task of directly writing
  intrinsics.
* Explore opportunities enabled by tight coupling between C/C++ application code
  and SPMD ``ispc`` code running on the same processor—lightweight function
  calls between the two languages, direct data sharing via pointers without
  copying or reformatting, etc.

**We are very interested in your feedback and comments about ispc and
in hearing your experiences using the system.  We are especially interested
in hearing if you try using ispc but see results that are not as you
were expecting or hoping for.** We encourage you to send a note with your
experiences or comments to the `GitHub Discussions`_ forum or to file bug or
feature requests with the ``ispc`` `bug tracker`_. (Thanks!)

.. _GitHub Discussions: https://github.com/ispc/ispc/discussions
.. _bug tracker: https://github.com/ispc/ispc/issues?state=open


Contents:

* `Recent Changes to ISPC`_

  + `Updating ISPC Programs For Changes In ISPC 1.33.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.32.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.31.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.30.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.29.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.28.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.27.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.26.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.25.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.24.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.23.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.22.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.21.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.20.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.19.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.18.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.17.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.16.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.15.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.14.1`_
  + `Updating ISPC Programs For Changes In ISPC 1.14.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.13.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.12.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.11.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.10.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.9.2`_
  + `Updating ISPC Programs For Changes In ISPC 1.9.1`_
  + `Updating ISPC Programs For Changes In ISPC 1.9.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.8.2`_
  + `Updating ISPC Programs For Changes In ISPC 1.7.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.6.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.5.0`_
  + `Updating ISPC Programs For Changes In ISPC 1.3`_
  + `Updating ISPC Programs For Changes In ISPC 1.2`_
  + `Updating ISPC Programs For Changes In ISPC 1.1`_

* `Getting Started with ISPC`_

  + `Installing ISPC`_
  + `Compiling and Running a Simple ISPC Program`_

* `Using The ISPC Compiler`_

  + `Basic Command-line Options`_
  + `Selecting The Compilation Target`_
  + `Selecting 32 or 64 Bit Addressing`_
  + `Stack smash protection (SSP)`_
  + `The Preprocessor`_
  + `Pragma Directives`_
  + `Debugging`_
  + `Optimization Settings`_
  + `Other ways of passing arguments to ISPC`_
  + `Sample-Based Profile-Guided Optimization`_

* `Using ISPC as a Library`_

  + `Library Initialization`_
  + `Simple Compilation Interface`_
  + `Advanced Interface with ISPCEngine`_
  + `Just-In-Time (JIT) Compilation Interface`_

    * `Basic JIT Usage`_
    * `Runtime Function Registration`_
    * `JIT Management Functions`_
    * `JIT Limitations and Considerations`_

  + `Compatibility`_
  + `CMake Integration`_

    * `Basic Usage`_
    * `CMake Variables`_
    * `CMake Example`_

* `The ISPC Parallel Execution Model`_

  + `Basic Concepts: Program Instances and Gangs of Program Instances`_
  + `Control Flow Within A Gang`_

    * `Control Flow Example: If Statements`_
    * `Control Flow Example: Loops`_
    * `Gang Convergence Guarantees`_

  + `Uniform Data`_

    * `Uniform Control Flow`_
    * `Uniform Variables and Varying Control Flow`_

  + `Data Races Within a Gang`_
  + `Tasking Model`_

* `The ISPC Language`_

  + `Relationship To The C Programming Language`_
  + `Lexical Structure`_

    * `Integer Literals`_
    * `Floating Point Literals`_
    * `String Literals`_

  + `Types`_

    * `Basic Types and Type Qualifiers`_
    * `Signed and Unsigned Integer Types`_
    * `"uniform" and "varying" Qualifiers`_
    * `Defining New Names For Types`_
    * `Pointer Types`_
    * `Function Pointer Types`_
    * `Reference Types`_
    * `Enumeration Types`_
    * `Short Vector Types`_
    * `Array Types`_
    * `Struct Types`_

      + `Operators Overloading`_

        * `Binary Operators`_
        * `Unary Operators`_
        * `Assignment Operators`_

    * `Structure of Array Types`_

  + `Declarations and Initializers`_
  + `Attributes`_

    * `noescape`_
    * `address_space`_
    * `unmangled`_
    * `external_only`_
    * `deprecated`_
    * `aligned`_

  + `Expressions`_

    * `Dynamic Memory Allocation`_
    * `Type Casting`_

  + `Control Flow`_

    * `Conditional Statements: "if"`_
    * `Conditional Statements: "switch"`_
    * `Iteration Statements`_

      + `Basic Iteration Statements: "for", "while", and "do"`_
      + `Iteration over active program instances: "foreach_active"`_
      + `Iteration over unique elements: "foreach_unique"`_
      + `Parallel Iteration Statements: "foreach" and "foreach_tiled"`_
      + `Parallel Iteration with "programIndex" and "programCount"`_

    * `Unstructured Control Flow: "goto"`_
    * `"Coherent" Control Flow Statements: "cif" and Friends`_
    * `Functions and Function Calls`_

      + `Function Overloading`_

    * `Re-establishing The Execution Mask`_
    * `Task Parallel Execution`_

      + `Task Parallelism: "launch" and "sync" Statements`_
      + `Task Parallelism: Runtime Requirements`_

  + `LLVM Intrinsic Functions`_
  + `Function Templates`_

* `The ISPC Standard Library`_

  + `Basic Operations On Data`_

    * `Logical and Selection Operations`_
    * `Bit Operations`_

  + `Math Functions`_

    * `Basic Math Functions`_
    * `Transcendental Functions`_
    * `Saturating Arithmetic`_
    * `Dot product`_
    * `Intel AMX (Advanced Matrix Extensions)`_
    * `Pseudo-Random Numbers`_
    * `Random Numbers`_


  + `Output Functions`_
  + `Assertions`_
  + `Compiler Optimization Hints`_
  + `Cross-Program Instance Operations`_

    * `Reductions`_

  + `Stack Memory Allocation`_
  + `Data Movement`_

    * `Setting and Copying Values In Memory`_
    * `Packed Load and Store Operations`_
    * `Streaming Load and Store Operations`_

  + `Data Conversions`_

    * `Converting Between Array-of-Structures and Structure-of-Arrays Layout`_
    * `Conversions To and From Half-Precision Floats`_
    * `Converting from/to sRGB8`_

  + `Systems Programming Support`_

    * `Atomic Operations and Memory Fences`_
    * `Prefetches`_
    * `System Information`_

* `Interoperability with the Application`_

  + `Interoperability Overview`_
  + `Data Layout`_
  + `Exporting Types to the Header File`_
  + `Data Alignment and Aliasing`_
  + `Restructuring Existing Programs to Use ISPC`_

* `Notices & Disclaimers`_

Recent Changes to ISPC
======================

See the file `ReleaseNotes.txt`_ in the ``ispc`` distribution for a list
of recent changes to the compiler.

.. _ReleaseNotes.txt: https://raw.github.com/ispc/ispc/main/docs/ReleaseNotes.txt


Updating ISPC Programs For Changes In ISPC 1.33.0
-------------------------------------------------

Predefined Macros:

* Generic targets now define ``ISPC_TARGET_GENERIC`` instead of
  ``ISPC_TARGET_SSE2``.

Language Changes:

* A forward-declared struct can now be used through pointers, references and
  typedefs declared before its definition, once the definition is provided;
  for example, ``b->foo->x`` after ``struct Foo; struct Bar { Foo *foo; };
  struct Foo { int x; };``. Member access, ``sizeof``, indexing and pointer
  arithmetic still require the definition first. Exported functions are now
  checked against the definition as well, so a pointer to a struct with
  varying pointer members is rejected even when the struct is defined after
  the function; pass such handles to the application as ``void *`` and cast
  them back inside ISPC.

* Structs follow the C scoping rules. Structs with the same name in
  different scopes, for example a struct in a function body and a global
  struct, are now different types; previously they shared one layout, which
  led to wrong member offsets. ``struct Foo;`` or ``struct Foo { ... };`` in a
  function body now declares a new ``Foo`` that hides an outer struct or
  typedef named ``Foo``. Code that relied on ``struct Foo;`` referring to the
  outer type now fails with "incomplete struct type" or "declared but not
  defined struct type" errors; remove the declaration to use the outer type.
  Likewise, a struct or an enum in a function body can now reuse the name of
  any outer type, but not of a template parameter, and an enum can be referred
  to as ``enum Foo``.

* Anonymous structs can no longer be defined in function parameter or return
  types, for example ``void f(uniform struct { int x; } *uniform p)``, as in
  C++: such a function can't be declared or called anywhere else with the
  same type. Name the struct or use a typedef instead.

* A typedef's ``uniform`` or ``varying`` qualifier is now kept when other
  declaration specifiers follow the typedef name: after ``typedef varying int
  VI;``, ``VI const *uniform p`` points to a varying ``int`` instead of a
  uniform one. This can change data layouts and mangled names.

Linkage Changes:

* Template instantiations over structs or enums declared in function bodies,
  or over anonymous structs not named by a typedef, now have internal linkage,
  so the linker no longer merges instantiations for different types from
  different translation units, and their function-local static variables are
  separate in each translation unit. Mangled names of anonymous enums at
  global scope, such as ``typedef enum { A } E;``, have changed; rebuild ISPC
  objects that call each other's non-exported functions with these types
  together. Implicit and explicit template instantiations are now in COMDATs
  on all targets except macOS and Xe, so a template instantiated in several
  translation units no longer causes duplicate symbol errors when linking on
  Windows.

Standard Library Changes:

* On x86 targets, ``rcp()`` and ``rsqrt()`` now handle zero and infinite
  inputs correctly for ``float``, ``double`` and ``float16``. Results for
  ``float`` denormals and tiny ``double`` inputs also have corrected signs.
  The ``float`` changes do not apply with ``--math-lib=fast`` and are not
  guaranteed with ``--opt=fast-math:aggressive``. ``rcp_fast()`` and
  ``rsqrt_fast()`` for ``float`` are unchanged.

* Known limitation: ``rsqrt()`` of a negative ``float`` denormal returns
  ``-inf`` instead of NaN on SSE and AVX2 targets. On targets without a native
  ``double`` ``rcp()``, ``rcp()`` of a ``double`` whose reciprocal is a
  ``double`` denormal (magnitude above about ``4.5e307``) returns ``+-0``
  instead of NaN.

* Generic targets on ARM no longer define ``ISPC_TARGET_HAS_ARM_DOT_PRODUCT``
  and ``ISPC_TARGET_HAS_ARM_I8MM``, even when ``--cpu`` selects a CPU with
  these features, and they always use the emulated dot product operations.
  Before, programs that called the dot product functions on these targets
  failed to link.

LLVM Intrinsics:

* Calling LLVM intrinsics from ``ispc`` source code is now a supported feature
  and is always enabled. ``--enable-llvm-intrinsics`` is accepted for
  compatibility but has no effect, and ``ISPC_LLVM_INTRINSICS_ENABLED`` is
  always defined. See `LLVM Intrinsic Functions`_ for details.

Target Changes:

* The new ``--opt=enable-zmm`` option makes the 8-wide AVX-512 targets
  (``avx512skx-x8``, ``avx512icl-x8``, ``avx512spr-x8``, ``avx512gnr-x8``,
  ``avx10.2dmr-x8`` and ``avx10.2nvl-x8``) use ZMM registers, like the 16-wide
  targets do by default. An 8-wide vector of 64-bit values (``double``,
  ``int64``, ``uint64``, and varying pointers on 64-bit targets) is then kept in
  one ZMM register instead of two YMM registers. Without the option, the code
  generation for these targets doesn't change. ``--opt=enable-zmm`` and
  ``--opt=disable-zmm`` are also accepted on the targets where they select the
  default, so the same flags can be passed for all targets that support both
  modes.

* ``--opt=enable-zmm`` changes the ABI of non-exported functions on these
  targets that take or return varying 64-bit values, varying pointers on 64-bit
  targets (with either ``--addressing=32`` or ``--addressing=64``), or
  ``uniform`` short vectors wider than 256 bits, such as ``uniform float<16>``.
  Such a value is passed in one ZMM register with ``--opt=enable-zmm`` and in
  two YMM registers without it, and the function has the same symbol name in
  both cases. Object files compiled with and without ``--opt=enable-zmm`` must
  not call such functions in each other. Exported functions are not affected.

Updating ISPC Programs For Changes In ISPC 1.32.0
-------------------------------------------------

Standard Library Changes:

* Parallel bit deposit and extract functions ``pdep32()``, ``pext32()``,
  ``pdep64()``, and ``pext64()`` have been added to the standard library, with
  ``uniform`` and ``varying`` overloads operating on ``uint32`` and ``uint64``
  values. ``pdep`` deposits the low bits of a value into the set-bit positions
  of a mask, and ``pext`` gathers the bits selected by a mask into the low bits
  of the result; for example, ``pdep32(5u, 0x52u) == 0x42u``. They are useful,
  for example, for computing Morton codes. Arguments are converted to the
  unsigned type of the function, so a negative ``int32`` passed to
  ``pdep64()`` is sign-extended, and a ``uint64`` passed to ``pdep32()`` is
  truncated.

New CPU Support:

* ``--cpu=znver6`` has been added for AMD Zen 6 processors (requires ISPC built
  with LLVM 23 or newer). It maps to the ``avx512icl-x16`` target and enables
  native ``float16`` arithmetic.

Compiler Switches:

* Dependency files generated with ``-M``/``-MF`` now quote filenames
  containing spaces and other Make-special characters. A new ``-MQ <target>``
  option specifies a dependency rule target that is quoted for Make, while
  ``-MT <target>`` uses the target verbatim.

New Architecture Support:

* PowerPC 64-bit little-endian (ppc64le) support, which is experimental and
  enabled with the ``PPC64_ENABLED=ON`` CMake option, is now also available
  for the FreeBSD target OS. It is not included in official ISPC binaries; to
  use it, build ISPC from source.

Updating ISPC Programs For Changes In ISPC 1.31.0
-------------------------------------------------

ISPC Targets:

* New ``avx10.2nvl-x4``, ``avx10.2nvl-x8``, ``avx10.2nvl-x16``,
  ``avx10.2nvl-x32``, and ``avx10.2nvl-x64`` targets have been added for Intel
  Nova Lake processors. These targets implement AVX10.2 and APX (Advanced
  Performance Extensions) but, unlike the ``avx10.2dmr`` (Diamond Rapids)
  targets, they do not include AMX. The corresponding predefined macro is
  ``ISPC_TARGET_AVX10_2NVL``.
* The multi-target runtime dispatcher now selects an AMX-bearing server target
  variant (``avx512spr``, ``avx512gnr``, ``avx10.2dmr``) only when the system
  supports AMX, instead of relying solely on the ISA ordering.

New Options:

* A new ``--opt=disable-apx[=<list>]`` option allows disabling x86 APX
  (Advanced Performance Extensions) sub-features, which are enabled by default
  on APX-capable targets such as ``avx10.2dmr`` and ``avx10.2nvl``. With no
  list it disables all APX sub-features; otherwise it accepts a comma-separated
  subset of ``egpr``, ``ndd``, ``push2pop2``, ``ppx``, ``ccmp``, ``cf``,
  ``nf``, ``zu``, and ``jmpabs``.

Windows x64 Stack Unwinding For APX:

* On Windows x64, code that uses the APX extended general purpose registers
  (``egpr``, R16-R31) cannot be described by the legacy v1/v2 SEH unwind
  encodings, which have no register-number field for registers beyond R15.
  When targeting Windows on an APX-capable target (the ``avx10.2dmr`` and
  ``avx10.2nvl`` families) with ``egpr`` enabled, ISPC now automatically
  requests Windows x64 unwind information version 3. If you need
  compatibility with an older unwinder, disable the extended registers with
  ``--opt=disable-apx=egpr``, which also drops the unwind v3 request.

New Features:

* Implementation of two new fast-math modes: ``balanced`` and ``aggressive``.
  These modes bring more aggressive optimizations compared to the default
  ``legacy`` mode. The latter was the mode provided so far in previous ISPC
  versions. It is still available and left unchanged. The fast-math mode can be
  specified with the option ``--opt=fast-math:<mode>``. See the optimization
  settings section for more information about the new modes.

Standard Library Changes:

* **Breaking change**: ``reduce_add()`` now returns the same type as its
  input. Previously the signatures widened the result, but the
  implementation was inconsistent and partially incorrect. The new
  same-type convention also matches the prevailing convention in other
  SIMD/SPMD ecosystems and is consistent with ``reduce_min()`` /
  ``reduce_max()`` in ISPC. For overflow-safe accumulation, cast the
  input to a wider type explicitly, e.g. ``reduce_add((int32)x)`` for an
  ``int16`` ``x``. Any code that relied on the previous widened return
  type must be updated.
* The Gauss error function ``erf`` and the complementary error function ``erfc``
  have been added to the standard library.
* The ``expm1`` function (meant to compute ``exp(x)-1`` accurately), and the
  ``log1p`` function (meant to compute ``log(1+x)`` accurately) have also been
  added to the standard library.
* The hyperbolic functions ``sinh``, ``cosh`` and ``tanh`` have also been added
  to the standard library.
* The precision of several existing math functions has been improved, including
  ``asin`` (especially close to 0), ``acos``, ``atan`` (which now also handles
  ``-0`` correctly), and the default ``log``. As a result, the values these
  functions return may differ slightly from previous ISPC versions. Code that
  relies on bit-exact results (for example, golden-output comparisons) may need
  to update its expected values.

New Architecture Support:

* Initial support for the PowerPC 64-bit little-endian (ppc64le) architecture
  has been added using generic targets (e.g., generic-i32x4). The baseline is
  POWER ISA 2.7 (POWER8+) with VSX. This support is experimental and not
  included in official ISPC binaries. To use it, build ISPC from source with
  the ``PPC64_ENABLED=ON`` CMake option. Usage: ``ispc --arch=ppc64le
  --target=generic-i32x4 foo.ispc -o foo.o``.

Updating ISPC Programs For Changes In ISPC 1.30.0
-------------------------------------------------

New Features:

* Intel AMX (Advanced Matrix Extensions) support has been added to the standard
  library. AMX provides hardware acceleration for matrix operations, particularly
  useful for machine learning workloads. The new ``<amx.isph>`` header provides
  functions for tile configuration, data loading/storing, and matrix dot products
  for INT8, BF16, and FP16 data types. AMX is supported on ``avx512spr``,
  ``avx512gnr``, and ``avx10.2dmr`` targets. Please refer to
  `Intel AMX (Advanced Matrix Extensions)`_ for more details.

Language Changes:

* Integral type aliases (``size_t``, ``ptrdiff_t``, ``intptr_t``, ``uintptr_t``)
  can now be used as non-type template parameters.

Deprecated Targets:

* The ``sse2-i32x4`` and ``sse2-i32x8`` targets are no longer deprecated. Based
  on customer feedback indicating active use, we have decided to retain these
  targets and removed the deprecation warning.

Updating ISPC Programs For Changes In ISPC 1.29.0
-------------------------------------------------

Language Changes:

The compiler now assumes that all loops with non-constant conditions will make
forward progress and eventually terminate. This enables optimizations based
on the assumption that loops will not execute indefinitely. Infinite loops
with constant conditions like ``for (;;)`` or ``while (1)`` are treated
specially and do not have this assumption applied.

Compiler Switches:

* Added ``--profile-sample-use=<file>`` to enable profile-guided optimization
  using sample profile data. When provided, the ISPC compiler loads the
  specified sample profile data file and uses it to guide optimization decisions
  during compilation. Use with ``--sample-profiling-debug-info`` to generate
  debug information optimized for sample-based profiling.

* Added ``--[no-]internal-export-functions`` to control generation of internal
  (ISPC-callable) versions of exported functions. The flag is enabled by default.
  When disabled (``--no-internal-export-functions``), only external versions are
  generated and calling exported functions from ISPC code will result in a
  compilation error.

* Added ``--stack-protector[=<level>]`` flag to enable Stack Smash Protection (SSP)
  for ISPC functions, providing runtime detection of stack buffer overflows.
  ``--stack-protector`` (equivalent to ``--stack-protector=on``) enables stack
  protectors for functions vulnerable to stack smashing. ``--stack-protector=strong``
  enables stack protectors for functions that contain arrays of any size or take
  addresses of local variables. ``--stack-protector=all`` enables stack protectors
  for all functions. ``--stack-protector=none`` disables stack protectors (default).

* The default DWARF version has been updated to DWARF 5, matching the LLVM
  default. If your debugging tools do not support DWARF 5, you can use the
  ``--dwarf-version=<N>`` flag to specify an earlier version.

Warning for Exported Function Calls:

A new warning has been introduced to prepare for an upcoming behavior change in
exported functions. Currently, ``export`` functions generate both internal
(ISPC-callable) and external (C/C++-callable) versions. Starting in ISPC 1.30,
the default behavior will change to generate only external versions, matching
the behavior of the ``external_only`` attribute.

In ISPC 1.29, the compiler issues a **warning** when an exported function
without the ``external_only`` attribute is called from ISPC code. This warning
helps identify code that may be affected by the upcoming change. To address
this warning, you can:

* Use a non-exported function for ISPC-to-ISPC calls
* Add the ``external_only`` attribute (see `external_only`_) to the function
  (note: this will generate an **error** instead of a warning)
* Use the ``--no-internal-export-functions`` command-line flag to suppress
  internal version generation (note: this will generate **errors** instead of
  warnings for all exported function calls)

Note: The compiler can only detect calls to exported functions within the same
compilation unit. Cross-module calls to exported functions cannot be detected.

ISPC Targets:

* New ``avx512gnr-x4``, ``avx512gnr-x8``, ``avx512gnr-x16``, ``avx512gnr-x32``,
  and ``avx512gnr-x64`` targets have been added for Intel Granite Rapids processors.
  These targets support AVX-512 with AMX-FP16 capabilities.
* ``avx10.2`` family of targets has been renamed to ``avx10.2dmr``. The macro
  ``ISPC_TARGET_AVX10_2`` has been replaced with ``ISPC_TARGET_AVX10_2DMR``.
* ``sse2-i32x4`` and ``sse2-i32x8`` targets are deprecated and will be removed in
  future releases.
* ``gen9-x8``, and ``gen9-x16`` targets have been removed.

Predefined Macros:

* New predefined macros ``ISPC_TARGET_HAS_FP16_SUPPORT`` and
  ``ISPC_TARGET_HAS_FP64_SUPPORT`` have been added following the consistent
  naming convention used by other target capability macros. The old macro names
  ``ISPC_FP16_SUPPORTED`` and ``ISPC_FP64_SUPPORTED`` remain available for
  backward compatibility but are now deprecated.

* The ``ISPC_TARGET_AVX512GNR`` macro has been added.

* The ``ISPC_TARGET_AVX10_2`` macro has been replaced with
  ``ISPC_TARGET_AVX10_2DMR`` to match the target renaming.


Updating ISPC Programs For Changes In ISPC 1.28.0
-------------------------------------------------

New Features:

* Added a new command-line option ``--include-float16-conversions``. This
  option makes the compiler include float16 conversion functions in the
  compiled module. This is useful for targets that do not have native
  instructions for float16 conversions, such as x86 targets prior to AVX2.
  This option is disabled by default.

* ISPC can now generate nanobind wrappers for ISPC modules, allowing easy
  and lightweight integration of ISPC code with Python. The generated wrappers
  can be built into native Python modules and imported into Python code. The
  ``--nanobind-wrapper=<filename>`` command-line option enables this feature.

* Struct operator overloading has been extended. Extended support for
  overloading unary (``++``, ``--``, ``-``, ``!``, ``~``), binary (``*``,
  ``/``, ``%``, ``+``, ``-``, ``>>``, ``<<``, ``==``, ``!=``, ``<``, ``>``,
  ``<=``, ``>=``, ``&``, ``|``, ``^``, ``&&``, ``||``), and assignment
  (``=``, ``+=``, ``-=`` , ``*=``, ``/=``, ``%=``, ``<<=``, ``>>=``, ``&=``,
  ``|=``, ``^=``) operators for struct types.

* ISPC can now be used as a C++ library (``libispc``) for embedding ISPC
  compilation directly into applications. It now also provides CMake
  configuration files for easy integration into other CMake projects. The
  library includes experimental Just-In-Time (JIT) compilation capabilities
  for runtime code generation and execution. See the section
  `Using ISPC as a Library`_ for more details.

* Added a new ``include/intrinsics`` directory containing header files that
  implement selected SSE intrinsics in ISPC. If you're porting existing code
  from intrinsics to ISPC, you can use these headers as a reference.

Language and Syntax Changes:

* Integer literals are now stricter:

  * Limits the number of occurrences of ``[uUlL]`` symbols (e.g., ``ulll``,
    ``uul``, and ``lulu`` are not valid anymore).
  * The value modification suffix (i.e., ``[kMG]``) must precede the type
    modification suffix (i.e., ``[uUlL]`` symbols).
  * Like C/C++, ``lL`` and ``Ll`` suffixes are no longer allowed (i.e., mixing
    lower- and upper-case ``L`` to form a ``LL`` suffix).

Standard Library Changes:

* ``select`` functions now support unsigned integer types ``uint8``,
  ``uint16``, ``uint32``, and ``uint64`` as well as uniform short vectors.

* Added new functions: ``isinf``, ``isfinite``, and ``srgb8_to_float``.

* Standard library functions for short vectors have been moved to a separate
  header file ``short_vec.isph``. They are no longer defined implicitly for
  every file compiled with ISPC. Code using such functions should now include
  this file with:

  ::

     #include "short_vec.isph"

* Support for short vector types has been added to the following element-wise
  functions: ``fmod``, ``isnan``, ``rsqrt_fast``, and ``clamp``.

Debugging:

The default DWARF version was updated to DWARF 5. You can still
specify any supported DWARF version with the ``--dwarf-version=`` switch.

Updating ISPC Programs For Changes In ISPC 1.27.0
-------------------------------------------------

New targets:

New targets have been added for platforms supporting Intel® Advanced Vector
Extensions 10.2: ``avx10.2-x4``, ``avx10.2-x8``, ``avx10.2-x16``,
``avx10.2-x32``, and ``avx10.2-x64``.  Additionally, a new macro
``ISPC_TARGET_AVX10_2`` has been introduced.

Standard library:

* Cross-lane operations - ``broadcast``, ``rotate``, ``shift``, and
  ``shuffle`` - are now supported for unsigned types.
* ISPC's data handling capabilities have been extended to include signed and
  unsigned ``int8`` and ``int16`` types in the reduction functions.
* Support for ``packed_load`` and ``packed_store`` operations has also been
  expanded to include: ``int8``, ``int16`` (signed/unsigned), ``float16``,
  ``float``, and ``double``.
* The cube root function ``cbrt`` has been added to the standard library for
  ``float`` and ``double`` types.
* Dot product functionality has been enhanced with mixed signedness support for
  16-bit integers. The following input combinations are now supported: u16 x u16
  (unsigned x unsigned), i16 x i16 (signed x signed), u16 x i16 (mixed
  signedness). For consistency with other naming conventions, the function
  ``dot2add_i16_packed`` has been renamed to ``dot2add_i16i16_packed``.

New standard library functions for short vectors:

The ``max``, ``min`` and ``abs`` functions for short vectors of basic types
have been added to the standard library. They support both uniform and varying
short vector types for all basic types supported by the corresponding standard
functions, i.e., signed and unsigned integer types and floating-point types.

It makes it possible, for example, to find the maximum value between two short
vectors:

::

    uniform int<3> a = {1, 2, 3};
    uniform int<3> b = {3, -2, 1};
    uniform int<3> c = max(a, b); // c = {3, 2, 3}

    varying float<4> x, y;
    varying float<4> z = max(x, y);

Support for short vector types has also been added for the following
floating-point element-wise functions: ``round``, ``floor``, ``ceil``,
``trunc``, ``rcp``, ``rcp_fast``, ``sqrt``, ``rsqrt``, ``sin``, ``asin``,
``cos``, ``acos``, ``tan``, ``atan``, ``exp``, ``log``, ``atan2``, ``pow`` and
``cbrt``.

Language changes:

* The ``aligned(N)`` attribute is now available to specify the alignment of
  variables and struct types.
* A bug was fixed where unsigned array indices or pointer arithmetic with
  unsigned offsets could result in overflow due to sign extension when promoting
  to pointer size. This issue is now resolved, and the compiler correctly
  handles unsigned integer indexing and pointer arithmetic.

Compiler flags changes:

* The ``-dD`` and ``-dM`` flags are now supported. They are useful for debugging the
  preprocessor and checking the macros defined by the compiler.

Updating ISPC Programs For Changes In ISPC 1.26.0
-------------------------------------------------

There are breaking changes to ARM support:

* The ``--arch=arm`` flag, which previously mapped to ARMv7 (32-bit), now maps
  to ARMv8 (32-bit). There are no changes to ``--arch=aarch64``, which continues
  to map to ARMv8 (64-bit).
* The CPU definitions for the ARMv7 architecture have been removed:
  ``cortex-a9`` and ``cortex-a15``.
* New CPU definitions have been introduced, including ``cortex-a55``,
  ``cortex-a78``, ``cortex-a510``, and ``cortex-a520``, along with support for
  new Apple devices.
* New double-pumped targets have been introduced: ``neon-i16x16`` and
  ``neon-i8x32``.

Language Updates:

* Macro definitions for the LLVM version that ISPC is based on have been added.
  Please refer to `The Preprocessor`_ for more details.
* The ``__attribute__((deprecated))`` attribute can now be applied to a function
  to mark it as deprecated, generating a warning when the function is called.

Compiler flags changes:

* The ``--nocpp`` command-line flag is deprecated and will be removed in a
  future release.
* The target ``avx512knl-x16`` has been removed.
* The ``--darwin-version-min`` option has been added to specify the minimum
  deployment target version for macOS and iOS applications. This addresses a new
  linker behavior introduced in Xcode 15.0, which issues a warning when no
  version is provided.

The behavior of user programs when no supported ISA is detected in the
auto-dispatch code has changed. Instead of raising the ``SIGABRT`` signal, the
system will now raise ``SIGILL``.  This affects users who rely on ``SIGABRT`` in
their signal handlers for error handling or recovery.  Such users must update
their code to handle ``SIGILL`` instead. This change improves predictability and
removes the dispatcher's reliance on the C standard library.

Updating ISPC Programs For Changes In ISPC 1.25.0
-------------------------------------------------

The ISPC language has been extended to support the ``__attribute__(())`` syntax
for variable and function declarations. The following attributes are now
supported: ``noescape``, ``address_space(N)``, ``external_only``, and
``unmangled``. The macro ``ISPC_ATTRIBUTE_SUPPORTED`` is defined if the ISPC
compiler supports attribute syntax. Please refer to the `Attributes`_ section
for more details and the full list of supported attributes.

This release introduces support for the ``-ffunction-sections`` command-line
flag, which generates each function in a separate section. This flag is useful
for reducing the size of the final executable by removing unused functions.
Please refer to the `Basic Command-line Options`_ section for more details.

In some cases, such as shared libraries, the ``-ffunction-sections`` flag alone
may not be sufficient to remove unused ISPC copies of exported functions.  To
address this, you can use the ``external_only`` function attribute.  This
attribute can only be applied to exported functions and instructs the compiler
to remove the ISPC version of the function.  For more information, please refer
to the `Attributes`_ and `Functions and Function Calls`_ sections.

Template support for short vectors and array declarations has been extended.
You can now use both type and non-type parameters to specify the type and
dimensions of these types.

For ARM targets, IEEE 754-compliant instructions (``fminnm`` and ``vminnm``) are
now generated for min/max operations, replacing the previous use of ``fmin`` and
``vmin``.

The ``avx512knl-x16``, ``gen9-x8``, and ``gen9-x16`` targets are deprecated and
will be removed in future releases.

Updating ISPC Programs For Changes In ISPC 1.24.0
-------------------------------------------------

This release extends the standard library with new functions performing dot
product operations. These functions utilize specific hardware instructions from
AVX-VNNI and AVX512-VNNI. The ISPC targets that support native VNNI
instructions are ``avx2vnni-i32x*``, ``avx512icl-*`` and ``avx512spr-*``. The
first two targets (``avx2vnni-*`` and ``avx512icl-*``) were introduced in this
release. Please refer to `Dot product`_ for more details.

Now, uniform integers and enums can be used as non-type template parameters.
Please refer to `Function Templates`_ for more details.

The release contains the following changes that may affect compatibility with
older versions:

* ``--pic`` command line flag now corresponds to the ``-fpic`` flag of Clang
  and GCC, whereas the newly introduced ``--PIC`` corresponds to ``-fPIC``.
  The previous behavior of ``--pic`` flag corresponded to ``-fPIC`` flag. In
  some cases, to preserve previous behavior, users may need to switch to
  ``--PIC``.
* Newly introduced macro definitions for numeric limits can cause conflicts
  with user-defined macros with same names. When this happens, ISPC emits
  warnings about macro redefinition. Please, refer to `The Preprocessor`_ for
  the full list of macro definitions.
* The implementation of ``round`` standard library function was aligned across
  all targets. It may potentially affect the results of the code that uses this
  function for the following targets: ``avx2-i16x16``, ``avx2-i8x32`` and all
  AVX-512 targets. Please, refer to `Basic Math Functions`_ for more details.

Updating ISPC Programs For Changes In ISPC 1.23.0
-------------------------------------------------

This release contains the following changes that may affect compatibility with
older versions:

* `true` `bool` values in storage were changed from `-1` to `1` to match C/C++ ABI.
  Previously, ISPC treated `bool` values similarly to C/C++ in terms of size, but
  incorrectly interpreted their actual values. This meant that `true` in ISPC
  might not have translated correctly to true in C/C++. This issue was introduced
  in version 1.13.0. Starting now, ISPC correctly stores and interprets `true`
  values in a way that aligns with C/C++ expectations.

A couple of improvements have been made to variables initialization:

* Variables with const qualifiers can be initialized using the values of
  previously initialized const variables including arithmetic operations above
  them. It now works also with varying types.
* Enumeration type values can be used as constants.

The result of selection operator can now be used as lvalue if it has suitable
type.

Updating ISPC Programs For Changes In ISPC 1.22.0
-------------------------------------------------

Template operators with explicit specializations and instantiations were introduced to
the language. The usage of different function specifiers with templates were fixed and
aligned, please refer to `Function Templates`_ section for more details.

Now, command-line switch `--dwarf-version=<n>` forces DWARF format debug info generation
on Windows. It allows to debug ISPC code linked with MinGW generated code.

Updating ISPC Programs For Changes In ISPC 1.21.0
-------------------------------------------------

Now, in case of signed integer overflow, `ispc` will assume undefined behavior similar to
C and C++. This change may cause compatibility issues. You can manage this behavior by
using the `--[no-]wrap-signed-int` compiler switch. The default behavior (before version
1.21.0) can be preserved by using `--wrap-signed-int`, which maintains defined wraparound
behavior for signed integers, though it may limit some compiler optimizations.

Template function specializations with explicit template arguments were introduced to the
language, please refer to `Function Templates`_ section for more details.

Updating ISPC Programs For Changes In ISPC 1.20.0
-------------------------------------------------

New version of `sse4` targets were added, now you can specify either `sse4.1`
or `sse4.2`, for example `sse4.2-i32x4`. The changes are fully backward
compatible, meaning that `sse4` versions are still accepted and aliased to
`sse4.2`. Multi-target compilation accepts only one of `sse4`/`sse4.1`/`sse4.2`
targets. All of these targets will produce an object file with `sse4` suffix in
multi-target compilation.

Updating ISPC Programs For Changes In ISPC 1.19.0
-------------------------------------------------

New targets were added:

* avx512spr-x4, avx512spr-x8, avx512spr-x16, avx512spr-x32, avx512spr-x64 for
  4th generation Intel® Xeon® Scalable (codename Sapphire Rapids) CPUs. A macro
  ``ISPC_TARGET_AVX512SPR`` was added.
* xehpc-x16 and xehpc-x32 for Intel® Data Center GPU Max (codename Ponte Vecchio).

Function templates were introduced to the language, please refer to the `Function
Templates`_ section for more details. Two new keywords were introduced: ``template``
and ``typename``.

``ISPC_FP16_SUPPORTED`` macro was introduced for the targets supporting FP16.

Updating ISPC Programs For Changes In ISPC 1.18.0
-------------------------------------------------

AVX-512 targets were renamed to drop "base type" (or "mask size"), old naming is accepted for
compatibility. New names are avx512skx-x4, avx512skx-x8, avx512skx-x16,
avx512skx-x32, avx512skx-x64, and avx512knl-x16.

Standard library gained full support for ``float16`` type.  Note that it is
fully supported only on the targets with native hardware support.
On the other targets emulation is still not guaranteed, but may work in some cases.

The compiler gained support for ``-E`` switch for running preprocessor only,
which is similar to the switch of C/C++ compilers.  Also, as a result of bug fix,
in case of preprocessor error, the compiler will crash now.  It used not to crash and
produced some output (sometimes correct!).  As it was a convenient feature for some
users running experiments in isolated environment (like ignoring missing includes
when compiling on `Compiler Explorer`_), the ``--ignore-preprocessor-errors`` switch
was added to preserve this behavior.

.. _Compiler Explorer: https://godbolt.org/

Updating ISPC Programs For Changes In ISPC 1.17.0
-------------------------------------------------

The release introduces new data type ``float16`` and floating point literals
with ``f16`` suffix.

For the sake of unification with C/C++, capital letter X may be used in
hexadecimal prefix (``0X``) and capital letter P as a separator for exponent in
hexadecimal floating point. For example: ``0X1P16``.

The naming of Xe targets, architectures, device names has changed.

The standard library got new ``prefetchw_{l1,l2,l3}()`` intrinsics for
prefetching in anticipation of a write.

The algorithms used for implementation of ``rsqrt(double)`` and ``rcp(double)``
standard library functions have changed on AVX-512 and may affect the existing
code.

Updating ISPC Programs For Changes In ISPC 1.16.0
-------------------------------------------------

The release has several new functions in the standard library that may
affect compatibility:

* ``alloca()`` - refer to `Stack Memory Allocation`_ for more details.
* ``assume()`` - refer to `Compiler Optimization Hints`_ for more details.
* ``trunc()`` - refer to `Basic Math Functions`_ for more details.

The language got experimental feature for calling LLVM intrinsics. This
should not affect compatibility with existing programs.
See `LLVM Intrinsic Functions`_ for more details.

Updating ISPC Programs For Changes In ISPC 1.15.0
-------------------------------------------------

The release has several new language features, which do not affect compatibility.
Namely, packed_[load|store]_active() stdlib functions for 64 bit types, and loop
unroll pragmas: "#pragma unroll" and "#pragma nounroll".

Updating ISPC Programs For Changes In ISPC 1.14.1
-------------------------------------------------

The release doesn't contain language changes, which may affect compatibility with
older versions.

Updating ISPC Programs For Changes In ISPC 1.14.0
-------------------------------------------------

This release contains the following changes that may affect compatibility with
older versions:

* "generic" targets were removed. Please use native targets instead.

New i8 and i16 targets were introduced: avx2-i8x32, avx2-i16x16, avx512skx-i8x64,
and avx512skx-i16x32.

Windows x86_64 target now supports ``__vectorcall`` calling convention.
It's off by default, can be enabled by ``--vectorcall`` command line switch.

Updating ISPC Programs For Changes In ISPC 1.13.0
-------------------------------------------------

This release contains the following changes that may affect compatibility with
older versions:

* Representation of ``bool`` type in storage was changed from target-specific to
  one byte per boolean value.  So size of ``varying bool`` is target width (in
  bytes), and size of ``uniform bool`` is one.  This definition is compatible
  with C/C++, hence improves interoperability.

* type aliases for unsigned types were added: ``uint8``, ``uint16``, ``uint32``,
  ``uint64``, and ``uint``.  To detect if these types are supported you can
  check if ISPC_UINT_IS_DEFINED macro is defined, this is handy for writing code
  which works with older versions of ``ispc``.

* ``extract()``/``insert()`` for boolean arguments, and ``abs()`` for all integer and
  FP types were added to standard library.

Updating ISPC Programs For Changes In ISPC 1.12.0
-------------------------------------------------

This release contains the following changes that may affect compatibility with
older versions:

* ``noinline`` keyword was added.

* Standard library functions ``rsqrt_fast()`` and ``rcp_fast()`` were added.

* AVX1.1 (IvyBridge) targets and generic KNC and KNL targets were removed.
  Note that KNL is still supported through avx512knl-i32x16.

The release also introduces static initialization for varying variables, which
should not affect compatibility.

This release introduces experimental cross OS compilation support and ARM/AARCH64
support. It also contains a new 128-bit AVX2 target (avx2-i32x4) and a CPU
definition for Ice Lake client (--device=icl).

Updating ISPC Programs For Changes In ISPC 1.11.0
-------------------------------------------------

This release redefined the -O1 compiler option to optimize for size, so it may require
adjusting your build system accordingly.

Starting with version 1.11.0, auto-generated headers use ``#pragma once``. In the unlikely
case that your C/C++ compiler does not support that, please use the ``--no-pragma-once``
``ispc`` switch.

This release also introduces a new AVX-512 target avx512skx-i32x8. It produces code,
which doesn't use ZMM registers.

Updating ISPC Programs For Changes In ISPC 1.10.0
-------------------------------------------------

The release has several new language features, which do not affect compatibility.
Namely, new streaming stores, aos_to_soa/soa_to_aos intrinsics for 64 bit types,
and a "#pragma ignore".

One change that may potentially affect compatibility is the changed size of short vector
types. If you use short vector types for data passed between C/C++ and ISPC, you
may want to pay attention to it.

Updating ISPC Programs For Changes In ISPC 1.9.2
------------------------------------------------

The release doesn't contain language changes, which may affect compatibility with
older versions.

Updating ISPC Programs For Changes In ISPC 1.9.1
------------------------------------------------

The release doesn't contain language changes, which may affect compatibility with
older versions. It introduces new AVX-512 target: avx512skx-i32x16.

Updating ISPC Programs For Changes In ISPC 1.9.0
------------------------------------------------

The release doesn't contain language changes, which may affect compatibility with
older versions. It introduces new AVX-512 target: avx512knl-i32x16.

Updating ISPC Programs For Changes In ISPC 1.8.2
------------------------------------------------

The release doesn't contain language changes, which may affect compatibility with
older versions. Though you may want to be aware of the following:

* Mangling of uniform types was changed to not include varying width, so now you
  may use uniform structures and pointers to uniform types as return types in
  export functions in multi-target compilation.

Updating ISPC Programs For Changes In ISPC 1.7.0
------------------------------------------------

This release contains several changes that may affect compatibility with
older versions:

* The algorithm for selecting overloaded functions was extended to cover more
  types of overloading, and handling of reference types was fixed. At the same
  time the old scheme, which blindly used the function with "the best score"
  summed for all arguments, was switched to the C++ approach, which requires
  "the best score" for each argument. If the best function doesn't exist, a
  warning is issued in this version. It will be turned into an error in the
  next version. A simple example: Suppose we have two functions: max(int, int)
  and max(unsigned int, unsigned int). The new rules lead to an error when
  calling max(int, unsigned int), as the best choice is ambiguous.

* Implicit cast of pointer to const type to void* was disallowed. Use explicit
  cast if needed.

* A bug which prevented "const" qualifiers from appearing in emitted .h files
  was fixed. Consequently, "const" qualifiers now properly appearing in emitted
  .h files may cause compile errors in pre-existing codes.

* get_ProgramCount() was moved from stdlib to examples/util/util.isph file. You
  need to include this file to be able to use this function.

Updating ISPC Programs For Changes In ISPC 1.6.0
------------------------------------------------

This release adds support for `Operators Overloading`_, so a word ``operator``
becomes a keyword and it potentially creates a conflict with existing user
function. Also a new library function packed_store_active2() was introduced,
which also may create a conflict with existing user functions.

Updating ISPC Programs For Changes In ISPC 1.5.0
------------------------------------------------

This release adds support for double precision floating point constants.
Double precision floating point constants are floating point number with
``d`` suffix and optional exponent part. Here are some examples: 3.14d,
31.4d-1, 1.d, 1.0d, 1d-2. Note that floating point number without suffix is
treated as single precision constant.

Updating ISPC Programs For Changes In ISPC 1.3
----------------------------------------------

This release adds a number of new iteration constructs, which in turn use
new reserved words: ``unmasked``, ``foreach_unique``, ``foreach_active``,
and ``in``.  Any program that happens to have a variable or function with
one of these names must be modified to rename that symbol.

Updating ISPC Programs For Changes In ISPC 1.2
----------------------------------------------

The following changes were made to the language syntax and semantics for
the ``ispc`` 1.2 release:

* Syntax for the "launch" keyword has been cleaned up; it's now no longer
  necessary to bracket the launched function call with angle brackets. (In
  other words, now use ``launch foo();``, rather than ``launch < foo() >;``.)

* When using pointers, the pointed-to data type is now "uniform" by
  default.  Use the varying keyword to specify varying pointed-to types
  when needed.  (i.e. ``float *ptr`` is a varying pointer to uniform float
  data, whereas previously it was a varying pointer to varying float
  values.) Use ``varying float *`` to specify a varying pointer to varying
  float data, and so forth.

* The details of "uniform" and "varying" and how they interact with struct
  types have been cleaned up.  Now, when a struct type is declared, if the
  struct elements don't have explicit "uniform" or "varying" qualifiers,
  they are said to have "unbound" variability.  When a struct type is
  instantiated, any unbound variability elements inherit the variability of
  the parent struct type. See `Struct Types`_ for more details.

* ``ispc`` has a new language feature that makes it much easier to use the
  efficient "(array of) structure of arrays" (AoSoA, or SoA) memory layout
  of data.  A new ``soa<n>`` qualifier can be applied to structure types to
  specify an n-wide SoA version of the corresponding type.  Array indexing
  and pointer operations with arrays SoA types automatically handles the
  two-stage indexing calculation to access the data.  See `Structure of
  Array Types`_ for more details.

Updating ISPC Programs For Changes In ISPC 1.1
----------------------------------------------

The major changes introduced in the 1.1 release of ``ispc`` are first-class
support for pointers in the language and new parallel loop constructs.
Adding this functionality required a number of syntactic changes to the
language.  These changes should generally lead to straightforward minor
modifications of existing ``ispc`` programs.

These are the relevant changes to the language:

* The syntax for reference types has been changed to match C++'s syntax for
  references and the ``reference`` keyword has been removed.  (A diagnostic
  message is issued if ``reference`` is used.)

  + Declarations like ``reference float foo`` should be changed to ``float &foo``.

  + Any array parameters in function declaration with a ``reference``
    qualifier should just have ``reference`` removed: ``void foo(reference
    float bar[])`` can just be ``void foo(float bar[])``.

* It is now a compile-time error to assign an entire array to another
  array.

* A number of standard library routines have been updated to take
  pointer-typed parameters, rather than references or arrays an index
  offsets, as appropriate.  For example, the ``atomic_add_global()``
  function previously took a reference to the variable to be updated
  atomically but now takes a pointer.  In a similar fashion,
  ``packed_store_active()`` takes a pointer to a ``uniform unsigned int``
  as its first parameter rather than taking a ``uniform unsigned int[]`` as
  its first parameter and a ``uniform int`` offset as its second parameter.

* It is no longer legal to pass a varying lvalue to a function that takes a
  reference parameter; references can only be to uniform lvalue types.  In
  this case, the function should be rewritten to take a varying pointer
  parameter.

* There are new iteration constructs for looping over computation domains,
  ``foreach`` and ``foreach_tiled``.  In addition to being syntactically
  cleaner than regular ``for`` loops, these can provide performance
  benefits in many cases when iterating over data and mapping it to program
  instances.  See the Section `Parallel Iteration Statements: "foreach" and
  "foreach_tiled"`_ for more information about these.


Getting Started with ISPC
=========================

Installing ISPC
---------------

The `ispc downloads web page`_ has prebuilt executables for Windows\*,
Linux\* and macOS\* available for download.  Alternatively, you can
download the source code from that page and build it yourself; see the
`ispc wiki`_ for instructions about building ``ispc`` from source.

.. _ispc downloads web page: http://ispc.github.io/downloads.html
.. _ispc wiki: http://github.com/ispc/ispc/wiki

Once you have an executable for your system, copy it into a directory
that's in your ``PATH``.  Congratulations--you've now installed ``ispc``.

Compiling and Running a Simple ISPC Program
-------------------------------------------

The directory ``examples/cpu/simple`` in the ``ispc`` distribution includes a
simple example of how to use ``ispc`` with a short C++ program.  See the
file ``simple.ispc`` in that directory (also reproduced here.)

::

    export void simple(uniform float vin[], uniform float vout[],
                       uniform int count) {
        foreach (index = 0 ... count) {
            float v = vin[index];
            if (v < 3.)
                v = v * v;
            else
                v = sqrt(v);
            vout[index] = v;
        }
    }

This program loops over an array of values in ``vin`` and computes an
output value for each one.  For each value in ``vin``, if its value is less
than three, the output is the value squared, otherwise it's the square root
of the value.

The first thing to notice in this program is the presence of the ``export``
keyword in the function definition; this indicates that the function should
be made available to be called from application code.  The ``uniform``
qualifiers on the parameters to ``simple`` indicate that the corresponding
variables are non-vector quantities--this concept is discussed in detail in the
`"uniform" and "varying" Qualifiers`_ section.

Each iteration of the ``foreach`` loop works on a number of input values in
parallel--depending on the compilation target chosen, it may be 4, 8, 16, 32, or
even 64 elements of the ``vin`` array, processed efficiently with the CPU's or
GPU's SIMD hardware.  Here, the variable ``index`` takes all values from 0 to
``count-1``.  After the load from the array to the variable ``v``, the
program can then proceed, doing computation and control flow based on the
values loaded.  The result from the running program instances is written to
the ``vout`` array before the next iteration of the ``foreach`` loop runs.

To build and run examples, go to the ``examples`` directory and create a ``build`` folder.
Run ``cmake -DISPC_EXECUTABLE=<path_to_ispc_binary> ../``. On Linux\* and
macOS\*, the makefile will be generated in that directory. On Windows\*,
Microsoft Visual Studio solution ``ispc_examples.sln`` will be created. In
either case, build it now! We'll walk through the details of the compilation
steps in the following section, `Using The ISPC Compiler`_.)  In addition to
compiling the ``ispc`` program, in this case the ``ispc`` compiler also
generates a small header file, ``simple.h``.  This header file includes the
declaration for the C-callable function that the above ``ispc`` program is
compiled to.  The relevant parts of this file are:

::

  #ifdef __cplusplus
  extern "C" {
  #endif // __cplusplus
      extern void simple(float vin[], float vout[], int32_t count);
  #ifdef __cplusplus
  }
  #endif // __cplusplus

It's not mandatory to ``#include`` the generated header file in your C/C++
code (you can alternatively use a manually-written ``extern`` declaration
of the ``ispc`` functions you use), but it's a helpful check to ensure that
the function signatures are as expected on both sides.

Here is the main program, ``simple.cpp``, which calls the ``ispc`` function
above.

::

  #include <stdio.h>
  #include "simple.h"

  int main() {
      float vin[16], vout[16];
      for (int i = 0; i < 16; ++i)
          vin[i] = i;

      simple(vin, vout, 16);

      for (int i = 0; i < 16; ++i)
          printf("%d: simple(%f) = %f\n", i, vin[i], vout[i]);
  }

Note that the call to the ``ispc`` function in the middle of ``main()`` is
a regular function call.  (And it has the same overhead as a C/C++ function
call, for that matter.)

When the executable ``simple`` runs, it generates the expected output:

::

    0: simple(0.000000) = 0.000000
    1: simple(1.000000) = 1.000000
    2: simple(2.000000) = 4.000000
    3: simple(3.000000) = 1.732051
    ...

For a slightly more complex example of using ``ispc``, see the `Mandelbrot
set example`_ page on the ``ispc`` website for a walk-through of an ``ispc``
implementation of that algorithm.  After reading through that example, you
may want to examine the source code of the various examples in the
``examples/`` directory of the ``ispc`` distribution.

.. _Mandelbrot set example: http://ispc.github.io/example.html

Using The ISPC Compiler
=======================

To go from an ``ispc`` source file to an object file that can be linked
with application code, enter the following command

::

   ispc foo.ispc -o foo.o

(On Windows, you may want to specify ``foo.obj`` as the output filename.)

Basic Command-line Options
--------------------------

The ``ispc`` executable can be run with ``--help`` to print a list of
accepted command-line arguments.  By default, the compiler compiles the
provided program (and issues warnings and errors), but doesn't
generate any output.

If the ``-o`` flag is given, it will generate an output file (a native
object file by default).

::

   ispc foo.ispc -o foo.obj

To generate a text assembly file, pass ``--emit-asm``:

::

   ispc foo.ispc -o foo.s --emit-asm

To generate LLVM bitcode, use the ``--emit-llvm`` flag.
To generate LLVM bitcode in textual form, use the ``--emit-llvm-text`` flag.

To run only the preprocessor, use the ``-E`` flag.

::

    ispc foo.ispc -E -o foo.i
    ispc foo.ispc -E -o foo.ispi

In this mode, the output will be directed to ``stdout`` if no output file is
specified.  The standard suffixes ``.i`` or ``.ispi`` are assumed for preprocessor output.

By default, the compilation will fail if the preprocessor encounters an error.
To ignore the preprocessor errors and proceed with normal compilation flow,
``--ignore-preprocessor-errors`` switch may be used.

To debug preprocessor, use ``-dD`` or ``-dM`` flags. The ``-dM`` flag lists
``#define`` directives for all the macros during the execution of the
preprocessor, including predefined macros, instead of the normal output. The
``-dD`` flag lists both the ``#define`` directives and the result of
preprocessing.

Optimizations are on by default; they can be turned off with ``-O0``:

::

   ispc foo.ispc -o foo.obj -O0

There is support for generating debugging symbols; this is enabled with the
``-g`` command-line flag.  Using ``-g`` doesn't affect optimization level;
to debug unoptimized code pass ``-O0`` flag.

The ``-h`` flag can also be used to direct ``ispc`` to generate a C/C++
header file that includes C/C++ declarations of the C-callable ``ispc``
functions and the types passed to it.

The ``-M`` flag emits a Make-style dependency rule to standard output. Use
``-MF <filename>`` to write that rule to a file. Dependency filenames and the
default target are quoted for Make. Use ``-MT <target>`` to specify a target
verbatim, preserving Make expressions such as ``$(OBJDIR)/foo.o``, or
``-MQ <target>`` to quote a target containing spaces or other Make-special
characters. If multiple ``-MT`` or ``-MQ`` options are given, the last one
takes precedence. The ``-MMM <filename>`` option writes a flat dependency
list instead of a Make rule.

The ``-D`` option can be used to specify definitions to be passed along to
the pre-processor, which runs over the program input before it's compiled.
For example, including ``-DTEST=1`` defines the pre-processor symbol
``TEST`` to have the value ``1`` when the program is compiled.

The compiler issues a number of performance warnings for code constructs
that compile to relatively inefficient code.  These warnings can be
silenced with the ``--wno-perf`` flag (or by using ``--woff``, which turns
off all compiler warnings.)  Furthermore, ``--werror`` can be provided to
direct the compiler to treat any warnings as errors.

The ``--pic`` flag can be used to generate position-independent code suitable
for use in a shared library. The ``--PIC`` flag can be used to generate
position-independent code suitable for dynamic linking avoiding any limit on
the size of the global offset table. When no ``--pic`` or ``--PIC`` flag is
provided, the compiler enforces target-specific default behavior.

The ``-ffunction-sections`` flag can be used to generate each function in a
separate section. This flag is useful for reducing the size of the final
executable by removing unused functions when it is combined with linker flag
that removes unused sections: ``--gc-sections`` for ``GNU ld`` and ``/OPT:REF``
for ``MSVC link.exe``. On macOS, this flag does not have any effect (as in
clang) because dead stripping ``-dead_strip`` for ``ld64`` works differently.
The ``-fno-function-sections`` disables this behavior.

The ``--darwin-version-min`` option was added to specify the minimum deployment
target version for macOS and iOS applications addressing the new linker
introduced in Xcode 15.0 that issues a warning when no version is provided.
The version should be specified in the format ``[major.minor]``. When an empty
string ("") is passed, no minimum version will be specified in the output binary.

The ``--nanobind-wrapper=<filename>`` option can be used to generate a
``nanobind`` wrapper for the ISPC module. This allows easy and lightweight
integration of ISPC code into Python. The generated wrapper can be built into a
native Python module and imported into Python code. During wrapper generation,
we assume the following:

* All pointer types are treated as numpy arrays: both ``TYPE*`` and ``TYPE[]``
  map to ``nb::ndarray``
* .data() method returns compatible pointer
* ``nanobind`` headers and library are required to build the wrapper.

See `nanobind`_ and `numpy`_ documentation for more details.

.. _nanobind: https://nanobind.readthedocs.io/en/latest/

.. _numpy: https://numpy.org/doc/stable/

Selecting The Compilation Target
--------------------------------

There are four options that affect the compilation target: ``--arch``,
which sets the target architecture, ``--device`` (also may be spelled as ``--cpu``),
which sets the target CPU or GPU, ``--target``, which sets the target instruction
set, and ``--target-os``, which sets the target operating system.

If none of these options is specified, ``ispc`` generates code for the host
OS and for the architecture of the system the compiler is running on (i.e.
64-bit x86-64 (``--arch=x86-64``) on x86 systems and ARM NEON on ARM systems).

To compile to a 32-bit x86 target, for example, supply ``--arch=x86`` on
the command line:

::

   ispc foo.ispc -o foo.obj --arch=x86

To compile for Intel Xe LP platform:

::

   ispc foo.ispc -o foo.bin --target=xelp-x16 --device=tgllp --emit-zebin

Currently-supported architectures are ``x86``, ``x86-64``, ``xe64``,
``arm``, and ``aarch64``.

The target CPU determines both the default instruction set used as well as
which CPU architecture the code is tuned for.  ``ispc --help`` provides a
list of all of the supported CPUs.  By default, the CPU type of the system
on which you're running ``ispc`` is used to determine the target CPU.

::

   ispc foo.ispc -o foo.obj --device=corei7-avx

Next, ``--target`` selects the target instruction set.  For targets without
hardware support for masking, the target string is of the form ``[ISA]-i[mask size]x[gang size]``.
For example, ``--target=avx2-i32x16`` specifies a target with the AVX2 instruction set,
a mask size of 32 bits, and a gang size of 16.  For targets with hardware masking support,
which are AVX-512 and GPU targets, the target string is of the form
``[ISA]-x[gang size]``.  For example, ``--target=xehpg-x16`` specifies Intel XeHPG
as a target ISA and defines a gang size of 16.

By default, the target instruction set is chosen based on the most capable
one supported by the system on which you're running ``ispc``.  In this case a warning
will be issued noting the target used for compilation.  It is recommended to
always use ``--target`` switch to explicitly specify the target.

To get the complete list of supported targets, please use ``--help`` switch
and note the list in the description of ``--target``, or use ``--support-matrix``
switch, which will give the complete information of supported combinations
of target, arch and target OS.

The following CPU targets are supported:

============= ========================= ===========================================================
CPU target    SIMD instruction set      First-CPU codename to support the target
============= ========================= ===========================================================
sse2          SSE2                      Intel Pentium 4 (2001), AMD Athlon 64 (2003)
sse4.1        SSE4.1                    Intel Penryn (2007), AMD Bulldozer/Jaguar (2011/2013)
sse4.2        SSE4.2                    Intel Nehalem (2008), AMD Bulldozer/Jaguar (2011/2013)
avx, avx1     AVX                       Intel Sandy Bridge (2011), AMD Bulldozer/Jaguar (2011/2013)
avx2          AVX2                      Intel Haswell (2013) [#]_, AMD Excavator (2015)
avx2vnni      AVX2                      Intel Alder Lake (2021), AMD Zen5 (2024)
avx512skx     AVX-512                   Intel Skylake Xeon (2017), AMD Zen4 (2022)
avx512icl     AVX-512                   Intel Icelake (2019), AMD Zen4/Zen5/Zen6 (2022/2024/2026+)
avx512spr     AVX-512 + AMX             Intel Sapphire Rapids (2023)
avx512gnr     AVX-512 + AMX FP16        Intel Granite Rapids (2024)
avx10.2dmr    AVX10.2 + AMX             Intel Diamond Rapids (2026+)
avx10.2nvl    AVX10.2                   Intel Nova Lake (2026+)
neon          ARMv8 NEON                ARM Cortex-A35/A53/A57 (2012-2015)
============= ========================= ===========================================================

.. [#] This exclude models branded as Celeron and Pentium (starting with
       Tiger Lake 2020 CPUs and newer).

For more information about the AVX-512 targets, please read this `AVX-512 CPU compatibility table`_

.. _AVX-512 CPU compatibility table: https://en.wikipedia.org/wiki/Advanced_Vector_Extensions#AVX-512_CPU_compatibility_table

The ``avx10.2nvl`` and ``avx10.2dmr`` targets enable APX (Advanced Performance
Extensions) by default. Executing code that uses APX requires both CPU and
operating system support. Explicitly named ``avx10.2nvl`` and ``avx10.2dmr``
targets keep APX enabled regardless of the system on which ``ispc`` runs; use
``--opt=disable-apx`` to produce code that does not require operating system
APX support (disabling only a subset of the sub-features, for example
``--opt=disable-apx=egpr``, still requires it). When the target is detected
from the system on which ``ispc`` runs, that is with ``--target=host`` (also
when ``--cpu`` is given, which then only tunes for the detected target) or with
neither ``--target`` nor ``--cpu``, APX is disabled if the operating system
does not support it. ``--cpu=nvl`` or ``--cpu=dmr`` without ``--target``
selects the target from the CPU and keeps APX enabled, as an explicitly named
target does.

The following GPU targets are supported:

============= ========================= ===========================================================
GPU target    GPU microarchitecture     First-GPU codename to support the target
============= ========================= ===========================================================
xelp          Intel XeLP                Intel Tiger Lake LP iGPU (2020)
xehpg         Intel XeHPG               Intel Arc Alchemist GPU (2022)
xehpc         Intel XeHPC               Intel Ponte Vecchio GPU (2022)
xelpg         Intel XeLPG               Intel Meteor Lake iGPU (2023)
xe2hpg        Intel Xe2HPG              Intel Battlemage GPU (2024)
xe2lpg        Intel Xe2LPG              Intel Lunar Lake iGPU (2024)
============= ========================= ===========================================================

The other following targets are supported:

============= ========================= ===========================================================
Target        Description               Hardware to support the target
============= ========================= ===========================================================
generic       Platform-agnostic         Any compatible CPU/GPU
============= ========================= ===========================================================

Consult your CPU's manual for specifics on which vector instruction set it
supports.

The mask size may be 8, 16, 32, or 64 bits, though not all combinations of ISA
and mask size are supported.  For best performance, the best general
approach is to choose a mask size equal to the size of the most common
data type in your programs.  For example, if most of the computations are done using
32-bit floating-point values, an ``i32`` target is appropriate.  However,
if you're mostly doing computation with 8-bit data types, ``i8`` is a better choice.

See `Basic Concepts: Program Instances and Gangs of Program Instances`_ for
more discussion of the "gang size" and its implications for program
execution.

The naming scheme for compilation targets changed in August 2013; the
following table shows the relationship between names in the old scheme and
in the new scheme:

============= ===========
Target        Former Name
------------- -----------
avx1-i32x8    avx, avx1
avx1-i32x16   avx-x2
avx2-i32x8    avx2
avx2-i32x16   avx2-x2
neon-8        n/a
neon-16       n/a
neon-32       n/a
sse2-i32x4    sse2
sse2-i32x8    sse2-x2
sse4.2-i32x4  sse4
sse4.2-i32x8  sse4-x2
sse4.2-i8x16  n/a
sse4.2-i16x8  n/a
============= ===========

The full list of supported targets is below.

x86 targets:

``sse2-i32x4``, ``sse2-i32x8``, ``sse4.1-i8x16``, ``sse4.1-i16x8``, ``sse4.1-i32x4``,
``sse4.1-i32x8``, ``sse4.2-i8x16``, ``sse4.2-i16x8``, ``sse4.2-i32x4``, ``sse4.2-i32x8``,
``avx1-i32x4``, ``avx1-i32x8``, ``avx1-i32x16``, ``avx1-i64x4``, ``avx2-i8x32``,
``avx2-i16x16``, ``avx2-i32x4``, ``avx2-i32x8``, ``avx2-i32x16``, ``avx2-i64x4``,
``avx2vnni-i32x4``, ``avx2vnni-i32x8``, ``avx2vnni-i32x16``,
``avx512skx-x4``, ``avx512skx-x8``, ``avx512skx-x16``, ``avx512skx-x32``,
``avx512skx-x64``, ``avx512icl-x4``, ``avx512icl-x8``, ``avx512icl-x16``, ``avx512icl-x32``,
``avx512icl-x64``, ``avx512spr-x4``, ``avx512spr-x8``, ``avx512spr-x16``, ``avx512spr-x32``,
``avx512spr-x64``, ``avx512gnr-x4``, ``avx512gnr-x8``, ``avx512gnr-x16``, ``avx512gnr-x32``,
``avx512gnr-x64``.

Neon targets:

``neon-i8x16``, ``neon-i16x8``, ``neon-i32x4``, ``neon-i32x8``, ``neon-i8x32`` and ``neon-i16x16``.

These targets correspond to ARMv8 (64-bit) when ``--arch=aarch64`` is used (default) and
to ARMv8 (32-bit) when ``--arch=arm`` is used.

Xe targets:

``xelp-x8``, ``xelp-x16``, ``xehpg-x8``, ``xehpg-x16``, ``xehpc-x16``, ``xehpc-x32``.

Note that ``sse4.1`` and ``sse4.2`` targets may not be used together in
multi-target compilation. While the auto-dispatch code will correctly detect
the difference between these two ISAs, they both yield a binary with ``sse4``
suffix. This limitation is to maintain backward compatibility with build
systems expecting ``sse4`` suffix.

Finally, ``--target-os`` selects the target operating system. Depending on
your host ``ispc`` may support Windows, Linux, macOS, Android, iOS and PS4/PS5
targets. Running ``ispc --help`` and looking at the output for the ``--target-os``
option gives the list of supported targets. By default ``ispc`` produces the
code for your host operating system.

::

   ispc foo.ispc -o foo.obj --target-os=android

Note that cross-OS compilation is in the experimental stage. We encourage you to
try it and send us a note with your experiences or to file a bug or feature
requests with the ``ispc`` `bug tracker`_.


Selecting 32 or 64 Bit Addressing
---------------------------------

By default, ``ispc`` uses 32-bit arithmetic for performing addressing
calculations, even when using a 64-bit compilation target like x86-64.
This implementation approach can provide substantial performance benefits
by reducing the cost of addressing calculations.  (Note that pointers
themselves are still maintained as 64-bit quantities for 64-bit targets.)

If you need to be able to address more than 4GB of memory from your
``ispc`` programs, the ``--addressing=64`` command-line argument can be
provided to cause the compiler to generate 64-bit arithmetic for addressing
calculations.  Note that it is safe to mix object files where some were
compiled with the default ``--addressing=32`` and others were compiled with
``--addressing=64``.


Stack smash protection (SSP)
----------------------------

``ispc`` can generate code to guard against stack smashing by enabling
the LLVM functionality. The ``--stack-protector`` command-line argument
enables stack protectors for some functions vulnerable to stack smashing.
This option is equivalent to ``--stack-protector=on``.
``--stack-protector=strong`` enables stack protectors for functions that
contain arrays of any size, as well as for functions that take the arguments
of local variables. ``--stack-protector=all`` enables stack protectors for
all functions. ``--stack-protector=none`` will not generate any stack protectors,
which is the default.


The Preprocessor
----------------

``ispc`` automatically runs the C preprocessor on your input program before
compiling it.  Thus, you can use ``#ifdef``, ``#define``, and so forth in
your ispc programs.

A number of preprocessor symbols are automatically defined before the
preprocessor runs:

.. list-table:: Predefined Preprocessor symbols and their values

  * - Symbol name
    - Value
    - Description
  * - ISPC
    - 1
    - Enables detecting that the ``ispc`` compiler is processing the file
  * - ISPC_TARGET_{GENERIC, NEON, SSE2, SSE4, AVX, AVX2, AVX512SKX, AVX512ICL, AVX512SPR, AVX512GNR, AVX10_2DMR, AVX10_2NVL}
    - 1
    - One of these will be set, depending on the compilation target
  * - ISPC_POINTER_SIZE
    - 32 or 64
    - Number of bits used to represent a pointer for the target architecture
  * - ISPC_MAJOR_VERSION
    -
    - Major version of the ``ispc`` compiler/language
  * - ISPC_MINOR_VERSION
    -
    - Minor version of the ``ispc`` compiler/language
  * - LLVM_VERSION_MAJOR
    -
    - Major version of the LLVM compiler used by ``ispc``
  * - LLVM_VERSION_MINOR
    -
    - Minor version of the LLVM compiler used by ``ispc``
  * - PI
    - 3.1415926535
    - Mathematics
  * - TARGET_WIDTH
    - Vector width of the target, e.g., 8 for sse2-i32x8
    - Can be used for code versioning for static varying initialization
  * - TARGET_ELEMENT_WIDTH
    - Element width in bytes, e.g., 4 for i32
    - Can be used for code versioning for static varying initialization
  * - ISPC_UINT_IS_DEFINED
    - 1
    - The macro is defined if uint8/uint16/uint32/uint64 types are defined in the ``ispc`` (it's defined in 1.13.0 and later)
  * - ISPC_ATTRIBUTE_SUPPORTED
    - 1
    - The macro is defined if the ``ispc`` compiler supports ``__attribute__(())`` syntax.
  * - ISPC_TARGET_HAS_FP16_SUPPORT
    - 1
    - The macro is defined if float16 type is supported by the ``ispc`` target.
      The implementation may rely either on native hardware support or emulation.
  * - ISPC_FP16_SUPPORTED
    - 1
    - Deprecated alias for ISPC_TARGET_HAS_FP16_SUPPORT, kept for backward compatibility.
  * - ISPC_TARGET_HAS_FP64_SUPPORT
    - 1
    - The macro is defined if double type is supported by the target.
  * - ISPC_FP64_SUPPORTED
    - 1
    - Deprecated alias for ISPC_TARGET_HAS_FP64_SUPPORT, kept for backward compatibility.
  * - ISPC_LLVM_INTRINSICS_ENABLED
    - 1
    - The macro is always defined, calling LLVM intrinsics is always enabled
      (see `LLVM Intrinsic Functions`_)
  * - INT8_MIN, INT16_MIN, INT32_MIN, INT64_MIN
    -
    - Minimum value of signed integer types of the corresponding size
  * - INT8_MAX, INT16_MAX, INT32_MAX, INT64_MAX
    -
    - Maximum value of signed integer types of the corresponding size
  * - UINT8_MAX, UINT16_MAX, UINT32_MAX, UINT64_MAX
    -
    - Maximum value of unsigned integer types of the corresponding size
  * - F16_MIN, FLT_MIN, DBL_MIN
    -
    - Smallest positive normal number of the corresponding floating-point type
  * - F16_MAX, FLT_MAX, DBL_MAX
    -
    - Largest normal number of the corresponding floating-point type

Others Standard Predefined Macros:

``__FILE__`` expands to the name of the current input file, in the form of a C
string constant.

``__LINE__`` expands to the current line number in the input file, in the form
of a decimal integer constant.

``__DATE__`` expands to a string constant containing the date the preprocessor
was run, e.g., ``"Feb  3 2025"``.

``__TIME__`` expands to a string constant containing the time the preprocessor
was run, e.g., ``"13:14:33"``.

Variadic Macros:

Variadic macros are supported in ``ispc``. The ``__VA_ARGS__`` and
``__VA_OPT__`` macros are defined inside a variadic macro definition.

``__VA_ARGS__`` is a variable argument list macro that represents the arguments
after the last named argument.

``__VA_OPT__(...)`` is a function macro that expands to its argument if the
variable argument has any tokens, but if the variable argument does not have
any tokens, the ``__VA_OPT__`` expands to nothing.

To illustrate, consider the following example:

::

    #define PRINT(fmt, ...) print(fmt, __VA_ARGS__)
    #define EPRINT(fmt, ...) print(fmt __VA_OPT__(,) __VA_ARGS__)

    void test_va_args() {
        PRINT("% % %\n", 0, 1, 2);
        // PRINT("Hello, World!\n"); is compilation error
        // you can't call PRINT with just string because of trailing comma in
        // macro expansion, call EPRINT with __VA_OPT__(,) instead
        EPRINT("Hello, World!\n");
    }


Pragma Directives
-----------------

``ispc`` supports the following ``#pragma`` directives.

``#pragma ignore warning`` directives direct the compiler to ignore compiler warnings for individual lines.

.. list-table:: ``#pragma ignore warning`` directives and their functions:

  * - ``#pragma`` name
    - Use
  * - ``#pragma ignore warning(all)``
    - Turns off all ``ispc`` compiler warnings including performance warnings for the following line of code.
  * - ``#pragma ignore warning(perf)``
    - Turns off only performance warnings for the following line of code.
  * - ``#pragma ignore warning``
    - Turns off all ``ispc`` compiler warnings including performance warnings for the following line of code.

When using ``#pragma ignore warning`` before a call to a macro, it suppresses warnings from the expanded macro code.


Debugging
---------

The ``-g`` command-line flag can be supplied to the compiler, which causes
it to generate debugging symbols.  The debug info is emitted in DWARF format
on Linux\* and macOS\*.  The version of the DWARF can be controlled by
command-line switch ``--dwarf-version={2,3,4,5}``. Default DWARF version is 5.
On Windows\* CodeView format is used by default (it's natively supported by
Microsoft Visual Studio\*) but this switch can force the generation of DWARF
format that can be used, e.g., together with MinGW generated code.
Running ``ispc`` programs in the debugger, setting breakpoints, printing out
variables is just the same as debugging C/C++ programs.  Similarly, you can
directly step up and down the call stack between ``ispc`` code and C/C++
code.

One limitation of the current debugging support is that the debugger
provides a window into an entire gang's worth of program instances, rather
than just a single program instance.  (These concepts will be introduced
shortly, in `Basic Concepts: Program Instances and Gangs of Program Instances`_
). Thus, when a ``varying`` variable is printed, the values for
each of the program instances are displayed.  Along similar lines, the path
the debugger follows through program source code passes each statement that
any program instance wants to execute (see `Control Flow Within A Gang`_
for more details on control flow in ``ispc``.)

While debugging, a variable, ``__mask``, is available to provide the
current program execution mask at the current point in the program

Another option for debugging is
to use the ``print`` statement for ``printf()`` style debugging.  (See
`Output Functions`_ for more information.)  You can also use the ability to
call back to application code at particular points in the program, passing
a set of variable values to be logged or otherwise analyzed from there.


Optimization Settings
---------------------

The ``ispc`` compiler has a number of optimization settings that can be
controlled via command-line flags. These options can be specified using the
`--opt=<option>` flag. Below is a list of available optimization options:

Available options:

- ``disable-apx[=<list>]``

  Disable x86 APX (Advanced Performance Extensions) sub-features. APX
  sub-features are enabled by default on APX-capable targets such as
  ``avx10.2dmr`` and ``avx10.2nvl``. With no list, all APX sub-features are
  disabled; otherwise the value is a comma-separated subset of the sub-feature
  names: ``egpr`` (extended general purpose registers R16-R31), ``ndd``
  (non-destructive destination), ``push2pop2`` (PUSH2/POP2 instructions),
  ``ppx`` (push-pop acceleration), ``ccmp`` (conditional compare and test),
  ``cf`` (conditional faulting), ``nf`` (no-flags ALU variants), ``zu``
  (zero-upper SETcc/IMUL), and ``jmpabs`` (64-bit absolute JMP). The
  sub-features are independent, so any combination can be disabled. The exact
  set of sub-features a given ISPC build accepts depends on its LLVM backend;
  run ``ispc --help`` to see the list supported by your build.

- ``disable-assertions``

  Remove assertion statements from the final code. This can reduce the overhead
  of runtime checks.

- ``disable-fma``

  Disable the generation of 'fused multiply-add' (FMA) instructions on targets
  that support them.

- ``disable-gathers``

  Disable the generation of gather instructions on targets that support them.

- ``disable-loop-unroll``

  Disable loop unrolling.

- ``disable-scatters``

  Disable the generation of scatter instructions on targets that support them.

- ``disable-zmm``

  Disable the use of ZMM registers for AVX-512 targets in favor of YMM registers.
  This also affects the ABI. ZMM registers are 512-bit wide, while YMM registers
  are 256-bit wide. This option is only supported for the ``avx512skx-x16`` and
  ``avx512icl-x16`` targets, and the following generic targets: ``generic-i32x16``,
  ``generic-i1x16``, ``generic-i1x32``, ``generic-i1x64``. It is also accepted
  for the 8-wide AVX-512 targets, which don't use ZMM registers by default (see
  ``enable-zmm``). It can't be combined with ``enable-zmm``.

- ``enable-zmm``

  Use ZMM registers on the 8-wide AVX-512 targets (``avx512skx-x8``,
  ``avx512icl-x8``, ``avx512spr-x8``, ``avx512gnr-x8``, ``avx10.2dmr-x8`` and
  ``avx10.2nvl-x8``), which use only YMM registers by default. This also affects
  the ABI. Varying values of 32-bit and smaller types fit in YMM registers, so
  the option mainly affects vectors of 64-bit types (``double``, ``int64``,
  ``uint64``, and varying pointers on 64-bit targets with either
  ``--addressing=32`` or ``--addressing=64``), which otherwise are split across
  two YMM registers. Other code, such as copies of large uniform data, gathers
  and scatters with 64-bit offsets, and ``uniform`` short vectors wider than 256
  bits, may use ZMM registers as well. The option is also accepted for the
  targets that use ZMM registers by default (the targets that support
  ``disable-zmm``). It can't be combined with ``disable-zmm``.

- ``fast-masked-vload``

  Enable faster masked vector loads on SSE targets. Note that this may result in
  memory accesses beyond the end of an array, which could cause undefined
  behavior if not handled carefully.

- ``fast-math[:<mode>]``

  Perform non-IEEE-compliant optimizations of numeric expressions. These
  optimizations may improve performance but can result in less precise results
  or different behavior compared to IEEE-compliant math. Various fast-math
  modes are available.

  Available modes:

  - ``legacy`` (default)

    Replace divisions by constants (i.e., ``x / const``) to multiplications by
    the inverse (i.e., ``x * (1/const)``), and perform reciprocal approximations
    (i.e., ``x / y`` is replaced with ``x * rcp(y)``). Please read the
    documentation about ``rcp()`` for more information about its precision.
    This was the unique implicit mode available in version 1.30 and earlier. 
    Its behavior is the same in newer versions.

  - ``balanced``

    Enable *imprecise* optimizations. This mode may dramatically change results
    in floating-point in pathological cases (e.g., up to a point it can produce
    unexpected infinities or even "not a number" values).
    It can:

    - Perform algebraically equivalent transformations such as re-association;
    - Perform floating-point contractions (e.g., fusing a multiply followed
      by an addition into a fused multiply-and-add);
    - Treat divisions as multiplications by reciprocals
      (i.e., consider ``a / b`` to be equivalent to ``a * (1.0 / b)``, and
      ``a / (b / c)`` to ``a * (c / b)``, and vice versa for both);
    - Treat the sign of a zero argument or zero result as insignificant.

    As opposed to the ``aggressive`` mode, this one does not produce any
    *undefined behavior* as such.
    Technically, this mode currently enables the LLVM's following fast-math
    flags: ``reassoc``, ``contract``, ``arcp``, ``nsz``. This may change in a
    future release.

  - ``aggressive``

    Enable *unsafe* optimizations and even more imprecise ones. 
    In addition to the optimizations enabled by the ``balanced`` mode, this one
    also assumes there are neither +/- infinities nor "not a number" values in
    order to perform further optimizations. Codes breaking these assumptions
    exhibit an *undefined behavior*.
    This mode can also perform approximations of math functions (e.g., ``sqrt()``)
    and reciprocals (similar to what ``rcp()`` does).
    Technically, this mode currently enables all the LLVM's fast-math flags and
    unexpected values currently produce poison values.

- ``force-aligned-memory``

  Always issue "aligned" vector load and store instructions.

- ``reset-ftz-daz``

  Reset FTZ (Flush-to-Zero) and DAZ (Denormals-Are-Zero) flags on ISPC extern
  function entrance and restore them on return.


Other ways of passing arguments to ISPC
---------------------------------------

In addition to specifying arguments on the command line, if the ``ISPC_ARGS``
environment variable has been set it is split into arguments and these arguments
are appended to any provided on the command line.

It is also possible to pass arguments to ``ispc`` in a file. If an argument has
the form ``@<filename>``, where ``<filename>`` exists and is readable, it is
replaced with the content of the file split into arguments. Note that it *is*
allowed for a file to contain a further ``@<filename>`` argument.

Where a file or environment variable is split into arguments, this is done based on
the arguments being separated by one or more whitespace characters, including tabs
and newlines. There is no means of escaping or quoting a character to allow an
argument to contain a whitespace character.

Sample-Based Profile-Guided Optimization
-----------------------------------------

ISPC supports sample-based profile-guided optimization (PGO) to improve performance
by using profile data collected from representative program runs. This allows the
compiler to make better optimization decisions based on actual runtime behavior.

The sample-based PGO workflow consists of three main steps:

1. **Generate optimized debug information for profiling**:
   Compile your ISPC program with the ``--sample-profiling-debug-info`` flag to
   generate debug information optimized for sample-based profiling::

     ispc --sample-profiling-debug-info -O2 -o program.o program.ispc

2. **Collect profile data**:

   a. **General Case**:

      Run the executable under a sampling profiler. The Linux Perf profiler is
      commonly used for this purpose. The LLVM tool ``llvm-profgen`` can convert
      Perf output.

      **When using Perf**::

        perf record -b -e BR_INST_RETIRED.NEAR_TAKEN:uppp ./code

      If the event above is unavailable, ``branches:u`` is probably next-best.

      Note the use of the ``-b`` flag. This tells Perf to use the Last Branch Record
      (LBR) to record call chains. While this is not strictly required, it provides
      better call information, which improves the accuracy of the profile data.

      **Converting profile data to LLVM format**:

      The LLVM tool ``llvm-profgen`` can be used to generate the LLVM sample profile::

        llvm-profgen --binary=./code --output=code.prof --perfdata=perf.data

      Please note, ``perf.data`` must be collected with ``-b`` flag to Linux perf for
      the above step to work.

   b. **Intel hardware (HWPGO)**:

      On Intel CPUs, profile data can be collected using Hardware Profile Guided
      Optimization (HWPGO), which uses Performance Monitoring Counters (PMCs) to
      generate optimization profiles with very low overhead. This results in a lower
      overhead, faster, and more efficient way to establish a performance optimization
      profile for your primary workload execution path. For more details, see
      https://www.intel.com/content/www/us/en/developer/articles/technical/hwpgo.html

3. **Recompile with profile data**:
   Use the collected profile data to guide optimizations in a second compilation::

     ispc --profile-sample-use=code.prof -O2 -o program_optimized.o program.ispc

   The ``--profile-sample-use`` flag instructs the compiler to load the sample
   profile data and use it to guide optimization decisions during compilation.

Using ISPC as a Library
========================

Starting with ISPC 1.28.0, ISPC can be used as a C++ library (``libispc``)
to embed ISPC compilation directly into applications. This allows you to
compile ISPC code programmatically.

Library Initialization
-----------------------

Before using any ISPC library functions, you must initialize the library::

    #include "ispc/ispc.h"

    int main() {
        // Initialize ISPC library - call once at startup
        if (!ispc::Initialize()) {
            std::cerr << "Failed to initialize ISPC library\n";
            return 1;
        }

        // Use ISPC library functions...

        // Shutdown ISPC library - call once at exit
        ispc::Shutdown();
        return 0;
    }

The ``Initialize()`` function initializes the LLVM targets and creates global state.
The ``Shutdown()`` function releases all global resources.

Simple Compilation Interface
-----------------------------

The simplest way to compile ISPC code is using ``CompileFromArgs()``::

    #include "ispc/ispc.h"
    #include <vector>
    #include <string>

    std::vector<std::string> args = {
        "my_program.ispc",         // Input file
        "--target=host",           // Target specification
        "-O2",                     // Optimization level
        "-o", "my_program.o",      // Output object file
        "-h", "my_program.h"       // Output header file
    };

    int result = ispc::CompileFromArgs(args);
    if (result == 0) {
        std::cout << "Compilation successful\n";
    } else {
        std::cerr << "Compilation failed\n";
    }

All standard ISPC command-line options are supported.

Advanced Interface with ISPCEngine
-----------------------------------

For more control over the compilation process, use the ``ISPCEngine`` class::

    #include "ispc/ispc.h"

    std::vector<std::string> args = {
        "my_program.ispc", "--target=host", "-O2"
    };

    auto engine = ispc::ISPCEngine::CreateFromArgs(args);
    if (!engine) {
        std::cerr << "Failed to create ISPC engine\n";
        return 1;
    }
    int result = engine->Execute();
    if (result == 0) {
        std::cout << "Compilation successful\n";
    }

The ``ISPCEngine`` allows you to separate argument parsing from execution,
which can be useful for more complex compilation workflows.

Just-In-Time (JIT) Compilation Interface
-----------------------------------------

ISPC provides Just-In-Time (JIT) compilation capabilities that allow you to
compile ISPC code at runtime and execute it directly in memory without
generating intermediate files. This is useful for applications that need
dynamic code generation or runtime optimization.

Basic JIT Usage
^^^^^^^^^^^^^^^

Here's a simple example of JIT compilation::

    #include "ispc/ispc.h"

    // Function pointer type for your ISPC function
    typedef void (*simple_func_t)(float input[], float output[], int count);

    // Initialize ISPC
    if (!ispc::Initialize()) {
        std::cerr << "Failed to initialize ISPC\n";
        return 1;
    }

    // Create an engine for JIT compilation
    std::vector<std::string> args = {"--target=host", "-O2"};
    auto engine = ispc::ISPCEngine::CreateFromArgs(args);

    if (!engine) {
        std::cerr << "Failed to create ISPC engine\n";
        return 1;
    }

    // Compile ISPC file to JIT
    int result = engine->CompileFromFileToJit("my_program.ispc");
    if (result != 0) {
        std::cerr << "JIT compilation failed\n";
        return 1;
    }

    // Get function pointer from JIT-compiled code
    auto func_ptr = engine->GetJitFunction("my_function");
    if (!func_ptr) {
        std::cerr << "Function not found in JIT code\n";
        return 1;
    }

    // Cast and call the function
    simple_func_t my_function = reinterpret_cast<simple_func_t>(func_ptr);

    // Use the function
    float input[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float output[4];
    my_function(input, output, 4);

    // Clean up
    ispc::Shutdown();

Runtime Function Registration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

JIT-compiled ISPC code may need access to runtime functions (like ``ISPCLaunch``,
``ISPCSync``, ``ISPCAlloc``) for task-based parallel execution. You must register
these functions before compilation::

    // Define runtime function implementations
    void ISPCLaunch(void **handlePtr, void *f, void *d, int count0, int count1, int count2) {
        // Your implementation
    }

    void ISPCSync(void *handle) {
        // Your implementation
    }

    void *ISPCAlloc(void **handlePtr, int64_t size, int32_t alignment) {
        // Your implementation
        return aligned_alloc(alignment, size);
    }

    // Register runtime functions with the JIT engine
    if (!engine->SetJitRuntimeFunction("ISPCLaunch", (void*)ISPCLaunch) ||
        !engine->SetJitRuntimeFunction("ISPCSync", (void*)ISPCSync) ||
        !engine->SetJitRuntimeFunction("ISPCAlloc", (void*)ISPCAlloc)) {
        std::cerr << "Failed to set runtime functions\n";
        return 1;
    }

    // Now compile - the JIT code can call these runtime functions
    engine->CompileFromFileToJit("parallel_program.ispc");

JIT Management Functions
^^^^^^^^^^^^^^^^^^^^^^^^

The ``ISPCEngine`` provides several functions for managing JIT-compiled code:

* ``CompileFromFileToJit(filename)`` - Compile an ISPC file to JIT
* ``GetJitFunction(name)`` - Retrieve a function pointer by name
* ``SetJitRuntimeFunction(name, ptr)`` - Register a runtime function
* ``ClearJitRuntimeFunction(name)`` - Remove a specific runtime function
* ``ClearJitRuntimeFunctions()`` - Remove all runtime functions
* ``ClearJitCode()`` - Clear all JIT-compiled code

JIT Limitations and Considerations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Single Target Only**: JIT compilation only supports single target compilation.
  Multi-target compilation will result in an error.

* **Thread Safety**: JIT compilation is not thread-safe. Use JIT functionality
  from a single thread only.

* **Function Lifetime**: JIT-compiled function pointers remain valid only as long
  as the ``ISPCEngine`` instance exists. Do not use function pointers after the
  engine is destroyed.

* **Error Handling**: Always check return values and function pointers for null.
  JIT compilation can fail for various reasons (syntax errors, missing files, etc.).
  Errors and warnings from JIT compilation will be sent to stderr.

* **Memory Management**: JIT-compiled code uses internal memory management.
  Calling ``ClearJitCode()`` will invalidate all previously obtained function pointers.

* **Platform Support**: JIT compilation requires LLVM JIT support and may not be
  available on all platforms or build configurations.

Compatibility
-------------

For compatibility with C-style interfaces, the library also provides
``argc``/``argv`` variants:

* ``ispc::CompileFromCArgs(int argc, char* argv[])``
* ``ispc::ISPCEngine::CreateFromCArgs(int argc, char* argv[])``

These functions have the same behavior as their vector counterparts.

CMake Integration
-----------------

ISPC provides CMake configuration files (``ispcConfig.cmake``) for easy
integration into CMake projects.

Basic Usage
^^^^^^^^^^^

After installing ISPC, you can use ``find_package()``::

    find_package(ispc REQUIRED)

    # Link against the ISPC shared library
    target_link_libraries(my_target ispc::lib)

The ``find_package()`` command locates the ISPC installation and imports
the shared library target. The configuration files are installed to
``<install_prefix>/lib/cmake/ispc/``.

CMake Variables
^^^^^^^^^^^^^^^

The CMake configuration provides these variables:

* ``ISPC_FOUND`` - True if ISPC was found
* ``ISPC_INCLUDE_DIRS`` - Path to ISPC headers (``include/``)
* ``ISPC_LIBRARY`` - Path to ISPC shared library
* ``ISPC_EXECUTABLE`` - Path to ISPC compiler executable

CMake Example
^^^^^^^^^^^^^

Here's a complete ``CMakeLists.txt`` for a project using ISPC as a library::

    cmake_minimum_required(VERSION 3.31)
    project(MyISPCApp)

    set(CMAKE_CXX_STANDARD 17)

    # Find ISPC library
    find_package(ispc REQUIRED)

    # Create executable
    add_executable(my_app main.cpp)

    # Link ISPC library
    target_link_libraries(my_app ispc::lib)

    # Optional: Print found information
    message(STATUS "ISPC found: ${ISPC_FOUND}")
    message(STATUS "ISPC executable: ${ISPC_EXECUTABLE}")
    message(STATUS "ISPC include dirs: ${ISPC_INCLUDE_DIRS}")


The ISPC Parallel Execution Model
=================================

Though ``ispc`` is a C-based language, it is inherently a language for
parallel computation.  Understanding the details of ``ispc``'s parallel
execution model that are introduced in this section is critical for writing
efficient and correct programs in ``ispc``.

``ispc`` supports two types of parallelism: task parallelism to parallelize
across multiple processor cores and SPMD parallelism to parallelize across
the SIMD vector lanes on a single core.  Most of this section focuses on
SPMD parallelism, but see `Tasking Model`_ at the end of this section for
discussion of task parallelism in ``ispc``.

This section will use some snippets of ``ispc`` code to illustrate various
concepts.  Given ``ispc``'s relationship to C, these should be
understandable on their own, but you may want to refer to the `The ISPC
Language`_ section for details on language syntax.


Basic Concepts: Program Instances and Gangs of Program Instances
----------------------------------------------------------------

Upon entry to an ``ispc`` function called from C/C++ code, the execution
model switches from the application's serial model to ``ispc``'s execution
model.  Conceptually, a number of ``ispc`` *program instances* start
running concurrently.  The group of running program instances is
called a *gang* (a term borrowed from "gang scheduling", since ``ispc`` provides
certain guarantees about control flow coherence among program instances
running in a gang, as detailed in `Gang Convergence Guarantees`_.)  An
``ispc`` program instance is thus similar to a CUDA* "thread" or an OpenCL*
"work-item", and an ``ispc`` gang is similar to a CUDA* "warp".

An ``ispc`` program expresses the computation performed by a gang of
program instances, using an "implicit parallel" model, where the ``ispc``
program generally describes the behavior of a single program instance, even
though a gang of them is actually executing together.  This implicit model
is the same as that used for shaders in programmable graphics pipelines,
OpenCL* kernels, and CUDA*.  For example, consider the following ``ispc``
function:

::

    float func(float a, float b) {
         return a + b / 2.;
    }

In C, this function describes a simple computation on two individual
floating-point values.  In ``ispc``, this function describes the
computation to be performed by each program instance in a gang.  Each
program instance has distinct values for the variables ``a`` and ``b``, and
thus each program instance generally computes a different result when
executing this function.

The gang of program instances starts executing in the same hardware thread
and context as the application code that called the ``ispc`` function; no
thread creation or context switching is done under the covers by ``ispc``.
Rather, the set of program instances is mapped to the SIMD lanes of the
current processor, leading to excellent utilization of hardware SIMD units
and high performance.

The number of program instances in a gang is relatively small; in practice,
it's no more than 2-4 times the native SIMD width of the target hardware.
Typically, this means four or eight program instances in a gang on a CPU
using the 4-wide SSE instruction set, eight or sixteen on a CPU
using 8-wide AVX/AVX2, eight, sixteen, thirty-two, or sixty-four on an AVX-512 CPU,
and eight or sixteen on an Intel GPU.

Control Flow Within A Gang
--------------------------

Almost all the standard control-flow constructs are supported by ``ispc``;
program instances are free to follow different program execution paths than
other ones in their gang.  For example, consider a simple ``if`` statement
in ``ispc`` code:

::

   float x = ..., y = ...;
   if (x < y) {
      // true statements
   }
   else {
      // false statements
   }

In general, the test ``x < y`` may have different results for different
program instances in the gang: some of the currently running program
instances want to execute the statements for the "true" case and some want
to execute the statements for the "false" case.

Complex control flow in ``ispc`` programs generally works as expected,
computing the same results for each program instance in a gang as would
have been computed if the equivalent code ran serially in C to compute each
program instance's result individually.  However, we will now provide a more
precise definition of the execution model for control flow to clearly
specify the language's behavior in specific situations.

We will specify the notion of a *program counter* and how it is updated to
step through the program, and an *execution mask* that indicates which
program instances want to execute the instruction at the current program
counter.  The program counter is shared by all of the
program instances in the gang; it points to a single instruction to be
executed next.  The execution mask is a per-program-instance boolean value
that indicates whether or not side effects from the current instruction
should affect each program instance.  Thus, for example, if a statement
were to be executed with an "all off" mask, there should be no observable
side-effects.

Upon entry to an ``ispc`` function called by the application, the execution
mask is "all on" and the program counter points at the first statement in
the function.  The following two statements describe the required behavior
of the program counter and the execution mask over the course of execution
of an ``ispc`` function.

  1. The program counter will have a sequence of values corresponding to a
  conservative execution path through the function, wherein if *any*
  program instance wants to execute a statement, the program counter will
  pass through that statement.

  2. At each statement the program counter passes through, the execution
  mask will be set such that its value for a particular program instance is
  "on" if and only if the program instance wants to execute that statement.

Note that these definitions provide the compiler some latitude; for example,
the program counter is allowed to pass through a series of statements with the
execution mask "all off" because doing so has no observable side-effects.

Elsewhere, we will speak informally of the *control flow coherence* of a
program; this notion describes the degree to which the program instances in
the gang want to follow the same control flow path through a function (or,
conversely, whether most statements are executed with a "mostly on"
execution mask or a "mostly off" execution mask.)  In general, control flow
divergence leads to reductions in SIMD efficiency (and thus performance) as
different program instances want to perform different computations.


Control Flow Example: If Statements
-----------------------------------

As a concrete example of the interplay between program counter and
execution mask, one way that an ``if`` statement like the one in the
previous section can be represented is shown by the following pseudo-code
compiler output:

::

   float x = ..., y = ...;
   bool test = (x < y);
   mask originalMask = get_current_mask();
   set_mask(originalMask & test);
   if (any_mask_entries_are_enabled()) {
     // true statements
   }
   set_mask(originalMask & ~test);
   if (any_mask_entries_are_enabled()) {
     // false statements
   }
   set_mask(originalMask);

In other words, the program counter steps through the statements for both
the "true" case and the "false" case, with the execution mask set so that
no side-effects from the true statements affect the program instances that
want to run the false statements, and vice versa.  However, a block of
statements does not execute if the mask is "all off" upon entry to that
block.  The execution mask is then restored to the value it had before the
``if`` statement.

Control Flow Example: Loops
---------------------------

``for``, ``while``, and ``do`` statements are handled in an analogous
fashion.  The program counter continues to run additional iterations of the
loop until all of the program instances are ready to exit the loop.

Therefore, if we have a loop like the following:

::

    int limit = ...;
    for (int i = 0; i < limit; ++i) {
        ...
    }

where ``limit`` has the value 1 for all of the program instances but one,
and has value 1000 for the other one, the program counter will step through
the loop body 1000 times.  The first time, the execution mask will be all
on (assuming it is all on going into the ``for`` loop), and the remaining
999 times, the mask will be off except for the program instance with a
``limit`` value of 1000.  (This would be a loop with poor control flow
coherence!)

A ``continue`` statement in a loop may be handled either by disabling the
execution mask for the program instances that execute the ``continue`` and
then continuing to step the program counter through the rest of the loop,
or by jumping to the loop step statement, if all program instances are
disabled after the ``continue`` has executed.  ``break`` statements are
handled in a similar fashion.

The compiler assumes that all loops with non-constant conditions will make
forward progress and eventually terminate. This enables optimizations based
on the assumption that loops will not execute indefinitely. A loop has a
non-constant condition when the condition expression depends on runtime values
(e.g., ``while (i < count)`` or ``for (int i = 0; i < n; i++)``). For such
loops, the compiler can apply optimizations like loop unrolling and
vectorization more aggressively, since it knows the loop will eventually exit.

In contrast, infinite loops with constant conditions like ``for (;;)`` or
``while (1)`` (or ``while (true)``) are treated specially and do not have
this forward progress assumption applied. These are loops where the condition
is a compile-time constant that evaluates to true, indicating an intentionally
infinite loop.

Gang Convergence Guarantees
---------------------------

The ``ispc`` execution model provides an important guarantee about the
behavior of the program counter and execution mask: the execution of
program instances is *maximally converged*.  Maximal convergence means that
if two program instances follow the same control path, they are guaranteed
to execute each program statement concurrently. If two program instances
follow diverging control paths, it is guaranteed that they will reconverge
as soon as possible in the function (if they do later reconverge). [#]_

.. [#] This is another significant difference between the ``ispc``
       execution model and the one implemented by OpenCL* and CUDA*, which
       doesn't provide this guarantee.

Maximal convergence means that in the presence of divergent control flow
such as the following:

::

   if (test) {
     // true
   }
   else {
     // false
   }

It is guaranteed that all program instances that were running before the
``if`` test will also be running after the end of the ``else`` block.
(This guarantee stems from the notion of having a single program counter
for the gang of program instances, rather than the concept of a unique
program counter for each program instance.)

Another implication of this property is that it would be illegal for the
``ispc`` implementation to execute a function with an 8-wide gang by
running it two times, with a 4-wide gang representing half of the original
8-wide gang each time.

It also follows that given the following program:

::

    if (programIndex == 0) {
        while (true)  // infinite loop
            ;
    }
    print("hello, world\n");

the program will loop infinitely and the ``print`` statement will never be
executed.  (A different execution model that allowed gang divergence might
execute the ``print`` statement since not all program instances were caught
in the infinite loop in the example above.)

The way that "varying" function pointers are handled in ``ispc`` is also
affected by this guarantee: if a function pointer is ``varying``, then it
has a possibly-different value for all running program instances.  Given a
call to a varying function pointer, ``ispc`` must maintain as much
execution convergence as possible; the assembly code generated finds the
set of unique function pointers over the currently running program
instances and calls each one just once, such that the executing program
instances when it is called are the set of active program instances that
had that function pointer value.  The order in which the various function
pointers are called in this case is undefined.


Uniform Data
------------

A variable that is declared with the ``uniform`` qualifier represents a
single value that is shared across the entire gang.  (In contrast, the
default variability qualifier for variables in ``ispc``, ``varying``,
represents a variable that has a distinct storage location for each program
instance in the gang.)  (Though see the discussion in `Struct Types`_ for
some subtleties related to ``uniform`` and ``varying`` when used with
structures.)

It is an error to try to assign a ``varying`` value to a ``uniform``
variable, though ``uniform`` values can be assigned to ``uniform``
variables.  Assignments to ``uniform`` variables are not affected by the
execution mask (there's no unambiguous way that they could be); rather,
they always apply if the program counter pointer passes through a statement
that is a ``uniform`` assignment.


Uniform Control Flow
--------------------

One advantage of declaring variables that are shared across the gang as
``uniform``, when appropriate, is the reduction in storage space required.
A more important benefit is that it can enable the compiler to generate
substantially better code for control flow; when a test condition for a
control flow decision is based on a ``uniform`` quantity, the compiler can
be immediately aware that all of the running program instances will follow
the same path at that point, saving the overhead of needing to deal with
control flow divergence and mask management.  (To distinguish the two forms
of control flow, we will say that control flow based on ``varying``
expressions is "varying" control flow.)

Consider for example an image filtering operation where the program loops
over pixels adjacent to the given (x,y) coordinates:

::

    float box3x3(uniform float image[32][32], int x, int y) {
        float sum = 0;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                sum += image[y+dy][x+dx];
        return sum / 9.;
    }

In general each program instance in the gang has different values for ``x``
and ``y`` in this function.  For the box filtering algorithm here, all of
the program instances will actually want to execute the same number of
iterations of the ``for`` loops, with all of them having the same values
for ``dx`` and ``dy`` each time through.  If these loops are instead
implemented with ``dx`` and ``dy`` declared as ``uniform`` variables, then
the ``ispc`` compiler can generate more efficient code for the loops. [#]_

.. [#] In this case, a sufficiently smart compiler could determine that
   ``dx`` and ``dy`` have the same value for all program instances and thus
   generate more optimized code from the start, though this optimization
   isn't yet implemented in ``ispc``.

::

        for (uniform int dy = -1; dy <= 1; ++dy)
            for (uniform int dx = -1; dx <= 1; ++dx)
                sum += image[y+dy][x+dx];

In particular, ``ispc`` can avoid the overhead of checking to see if any of
the running program instances wants to do another loop iteration.  Instead,
the compiler can generate code where all instances always do the same
iterations.

The analogous benefit comes when using ``if`` statements--if the test in an
``if`` statement is based on a ``uniform`` test, then the result will by
definition be the same for all of the running program instances.  Thus, the
code for only one of the two cases needs to execute.  ``ispc`` can generate
code that jumps to one of the two, avoiding the overhead of needing to run
the code for both cases.


Uniform Variables and Varying Control Flow
------------------------------------------

Recall that in the presence of varying control flow, both the "true" and
"false" clauses of an ``if`` statement may be executed, with the side
effects of the instructions masked so that they only apply to the program
instances that are supposed to be executing the corresponding clause.
Under this model, we must define the effect of modifying ``uniform``
variables in the context of varying control flow.

In general, modifying ``uniform`` variables under varying control flow
leads to the ``uniform`` variable having a value that depends on whether
any of the program instances in the gang followed a particular execution
path.  Consider the following example:

::

    float a = ...;
    uniform int b = 0;
    if (a == 0) {
        ++b;
        // b is 1
    }
    else {
        b = 10;
        // b is 10
    }
    // whether b is 1 or 10 depends on whether any of the values
    // of "a" in the executing gang were 0.

Here, if any of the values of ``a`` across the gang was non-zero, then
``b`` will have a value of 10 after the ``if`` statement has executed.
However, if all of the values of ``a`` in the currently-executing program
instances at the start of the ``if`` statement had a value of zero, then
``b`` would have a value of 1.


Data Races Within a Gang
------------------------

In order to be able to write well-formed programs where program instances
depend on values that are written to memory by other program instances
within their gang, it's necessary to have a clear definition of when
side-effects from one program instance become visible to other program
instances running in the same gang.

In the model implemented by ``ispc``, any side effect from one program
instance is visible to other program instances in the gang after the next
sequence point in the program. [#]_

.. [#] This is a significant difference between ``ispc`` and SPMD languages
   like OpenCL* and CUDA*, which require barrier synchronization among the
   running program instances with functions like ``barrier()`` or
   ``__syncthreads()``, respectively, to ensure this condition.

Generally, sequence points include the end of a full expression, before a
function is entered in a function call, at function return, and at the end
of initializer expressions.  The fact that there is no sequence point
between the increment of ``i`` and the assignment to ``i`` in ``i=i++`` is
why the effect that expression is undefined in C, for example.  See, for
example, the `Wikipedia page on sequence points`_ for more information
about sequence points in C and C++.

.. _Wikipedia page on sequence points: http://en.wikipedia.org/wiki/Sequence_point

In the following example, we have declared an array of values ``v``, with
one value for each running program instance.  In the below, assume that
``programCount`` gives the gang size, and the ``varying`` integer value
``programIndex`` indexes into the running program instances starting from
zero.  (Thus, if 8 program instances are running, the first one of them
will have a value 0, the next one a value of 1, and so forth up to 7.)

::

    int x = ...;
    uniform int tmp[programCount];
    tmp[programIndex] = x;
    int neighbor = tmp[(programIndex+1)%programCount];

In this code, the running program instances have written their values of
``x`` into the ``tmp`` array such that the ith element of ``tmp`` is equal
to the value of ``x`` for the ith program instance.  Then, the program
instances load the value of ``neighbor`` from ``tmp``, accessing the value
written by their neighboring program instance (wrapping around to the first
one at the end.)  This code is well-defined and without data races, since
the writes to and reads from ``tmp`` are separated by a sequence point.

(For this particular application of communicating values from one program
instance to another, there are more efficient built-in functions in the
``ispc`` standard library; see `Cross-Program Instance Operations`_ for
more information.)

It is possible to write code that has data races across the gang of program
instances.  For example, if the following function is called with multiple
program instances having the same value of ``index``, then it is undefined
which of them will write their value of ``value`` to ``array[index]``.

::

    void assign(uniform int array[], int index, int value) {
        array[index] = value;
    }

As another example, if the values of the array indices ``i`` and ``j`` have
the same values for some of the program instances, and an assignment like
the following is performed:

::

    int i = ..., j = ...;
    uniform int array[...] = { ... };
    array[i] = array[j];


then the program's behavior is undefined, since there is no sequence point
between the reads and writes to the same location.

While this rule that says that program instances can safely depend on
side-effects from other program instances in their gang eliminates a
class of synchronization requirements imposed by some other SPMD languages,
it conversely means that it is possible to write ``ispc`` programs that
compute different results when run with different gang sizes.


Tasking Model
-------------

``ispc`` provides an asynchronous function call (i.e. tasking) mechanism
through the ``launch`` keyword.  (The syntax is documented in the `Task
Parallelism: "launch" and "sync" Statements`_ section.)  A function called
with ``launch`` executes asynchronously from the function that called it;
it may run immediately or it may run concurrently on another processor in
the system, for example.

If a function launches multiple tasks, there are no guarantees about the
order in which the tasks will execute.  Furthermore, multiple launched
tasks from a single function may execute concurrently.

A function that has launched tasks may use the ``sync`` keyword to force
synchronization with the launched functions; ``sync`` causes a function to
wait for all of the tasks it has launched to finish before execution
continues after the ``sync``.  (Note that ``sync`` only waits for the tasks
launched by the current function, not tasks launched by other functions).

Alternatively, when a function that has launched tasks returns, an implicit
``sync`` waits for all launched tasks to finish before allowing the
function to return to its calling function.  This feature is important
since it enables parallel composition: a function can call second function
without needing to be concerned if the second function has launched
asynchronous tasks or not--in either case, when the second function
returns, the first function can trust that all of its computation has
completed.


The ISPC Language
=================

``ispc`` is an extended version of the C programming language, providing a
number of new features that make it easy to write high-performance SPMD
programs for the CPU and GPU.  Note that due to not only the few small syntactic
differences between ``ispc`` and C code but more importantly ``ispc``'s
fundamentally parallel execution model, C code can't just be recompiled to
correctly run in parallel with ``ispc``.  However, starting with working C
code and porting it to ``ispc`` can be an efficient way to quickly write
``ispc`` programs.

This section describes the syntax and semantics of the ``ispc`` language.
To understand how to use ``ispc``, you need to understand both the language
syntax and ``ispc``'s parallel execution model, which was described in the
previous section, `The ISPC Parallel Execution Model`_.

Relationship To The C Programming Language
------------------------------------------

This subsection summarizes the differences between ``ispc`` and C; if you
are already familiar with C, you may find it most effective to focus on
this subsection and then on the topics in the remainder of this section
that introduce new language features.  You may also find it helpful to
compare the ``ispc`` and C++ implementations of various algorithms in the
``ispc`` ``examples/`` directory to get a sense of the close relationship
between ``ispc`` and C.

Specifically, C89 is used as the baseline for comparison in this subsection
(this is also the version of C described in the Second Edition of Kernighan
and Ritchie's book).  (``ispc`` adopts some features from C99 and C++,
which will be highlighted below.)

``ispc`` has the same syntax and features as C for the following:

* Expression syntax and basic types
* Syntax for variable declarations
* Control flow structures: ``if``, ``for``, ``while``, ``do``, and ``switch``.
* Pointers, including function pointers, ``void *``, and C's array/pointer
  duality (arrays are converted to pointers when passed to functions, etc.)
* Structs and arrays
* Support for recursive function calls
* Support for separate compilation of source files
* "Short-circuit" evaluation of ``||``, ``&&`` and ``? :`` operators
* The preprocessor

``ispc`` adds a number of features from C++ and C99 to this base:

* A boolean type, ``bool``, as well as built-in ``true`` and ``false``
  values
* Reference types (e.g. ``const float &foo``)
* Comments delimited by ``//``
* Variables can be declared anywhere in blocks, not just at their start.
* Iteration variables for ``for`` loops can be declared in the ``for``
  statement itself (e.g. ``for (int i = 0; ...``)
* The ``inline`` qualifier to indicate that a function should be inlined
* Function overloading by parameter type
* Hexadecimal floating-point constants
* Dynamic memory allocation with ``new`` and ``delete``.
* Limited support for overloaded operators (`Operators Overloading`_).

``ispc`` also adds a number of new features that aren't in C89, C99, or
C++:

* Parallel ``foreach`` and ``foreach_tiled`` iteration constructs (see
  `Parallel Iteration Statements: "foreach" and "foreach_tiled"`_)
* The ``foreach_active`` and ``foreach_unique`` iteration constructs, which
  provide ways of iterating over subsets of the program instances in the
  gang.  See `Iteration over active program instances: "foreach_active"`_
  and `Iteration over unique elements: "foreach_unique"`_.)
* Language support for task parallelism (see `Task Parallel Execution`_)
* "Coherent" control flow statements that indicate that control flow is
  expected to be coherent across the running program instances (see
  `"Coherent" Control Flow Statements: "cif" and Friends`_)
* A rich standard library, though one that differs from C's (see `The
  ISPC Standard Library`_.)
* Short vector types (see `Short Vector Types`_)
* Syntax to specify integer constants as bit vectors (e.g. ``0b1100`` is 12)

There are a number of features of C89 that are not supported in ``ispc``
but are likely to be supported in future releases:

* There are no types named ``char``, ``short``, or ``long`` (or ``long
  double``).  However, there are built-in ``int8``, ``int16``, and
  ``int64`` types
* Character constants
* String constants and arrays of characters as strings
* ``goto`` statements are partially supported (see `Unstructured Control Flow: "goto"`_)
* ``union`` types
* Bitfield members of ``struct`` types
* Variable numbers of arguments to functions
* Literal floating-point constants (even without an ``f`` suffix) are
  currently treated as ``float`` type, not ``double``. To specify a double-precision
  floating-point constant, use the ``d`` suffix.
* The ``volatile`` qualifier
* The ``register`` storage class for variables.  (Will be ignored).

The following C89 features are not expected to be supported in any future
``ispc`` release:

* "K&R" style function declarations
* The C standard library
* Octal integer constants

The following reserved words from C89 are also reserved in ``ispc``:

``break``, ``case``, ``const``, ``continue``, ``default``, ``do``,
``double``, ``else``, ``enum``, ``extern``, ``float``, ``for``, ``goto``,
``if``, ``int``, ``NULL``, ``return``, ``signed``, ``sizeof``, ``static``,
``struct``, ``switch``, ``typedef``, ``unsigned``, ``void``, and ``while``.

``ispc`` additionally reserves the following words:

``bool``, ``cdo``, ``cfor``, ``cif``, ``cwhile``, ``delete``, ``export``,
``false``, ``float16``, ``foreach``, ``foreach_active``, ``foreach_tiled``,
``foreach_unique``, ``in``, ``inline``, ``int8``, ``int16``, ``int32``,
``int64``, ``invoke_sycl``, ``launch``, ``new``, ``noinline``, ``print``,
``soa``, ``sync``, ``task``, ``template``, ``true``, ``typename``, ``uint8``,
``uint16``, ``uint32``, ``uint64``, ``uint``, ``uniform``, ``unmasked``,
``varying``, ``__attribute__``, ``__regcall``, ``__vectorcall``.


Lexical Structure
-----------------

Tokens in ``ispc`` are delimited by white-space and comments.  The
white-space characters are the usual set of spaces, tabs, and carriage
returns/line feeds.  Comments can be delineated with ``//``, which starts a
comment that continues to the end of the line, or the start of a comment
can be delineated with ``/*`` at the start and with ``*/`` at the end.
Like C/C++, comments can't be nested.

Identifiers in ``ispc`` are sequences of characters that start with an
underscore or an upper-case or lower-case letter, and then followed by
zero or more letters, numbers, or underscores.  Identifiers that start with
two underscores are reserved for use by the compiler.

Integer Literals
----------------
Integer numeric constants can be specified in base 10, hexadecimal, or
binary.  (Octal integer constants aren't supported).  Base 10 constants are
given by a sequence of one or more digits from 0 to 9.  Hexadecimal
constants are denoted by a leading ``0x`` or ``0X`` and then one or more digits from
0-9, a-f, or A-F.  Finally, binary constants are denoted by a leading
``0b`` and then a sequence of 1s and 0s.

Here are three ways of specifying the integer value "15":

::

   int fifteen_decimal = 15;
   int fifteen_hex     = 0xf;
   int fifteen_binary  = 0b1111;

A number of suffixes can be provided with integer numeric constants.
First, "u" denotes that the constant is unsigned, and "ll" denotes a 64-bit
integer constant (while "l" denotes a 32-bit integer constant). The
aforementioned suffixes can also be written in uppercase. However, like in C,
you cannot mix uppercase and lowercase in a given suffix (e.g. uLl or ulL).
It is also possible to denote units of 1024, 1024*1024, or 1024*1024*1024 with
the SI-inspired suffixes "k", "M", and "G" respectively. Note that the latter
suffixes must precede the type-related suffixes. Here is an example:

::

   uint three = 3ul;
   int two_kb = 2k;         // 2048
   int two_megs = 2M;       // 2 * 1024 * 1024
   int one_gig = 1G;        // 1024 * 1024 * 1024
   uint three_gig = 3Gu;    // 3 * 1024 * 1024 * 1024
   uint64 six_gig = 6GuLL;  // 6 * 1024 * 1024 * 1024
   int64 ten_gig = 10Gll;   // 10 * 1024 * 1024 * 1024

Floating Point Literals
-----------------------

ISPC supports 3 floating point types : ``float16``, ``float`` and ``double``.

* ``float16`` is an IEEE 754 half-precision (16 bit format) floating point type.
* ``float`` is an IEEE 754 single-precision (32 bit format) floating point type.
* ``double`` is an IEEE 754 double-precision (64 bit format) floating point type.

Floating-point constants of all three types can be specified in one of three ways.

* Decimal floating-point with radix separator - a sequence of zero or more
  0-9 digits, followed by a period, followed by zero or more 0-9 digits.
  There must be at least one digit before or after the period. If floating-point
  suffix is used, radix separator is optional.
* Scientific notation - a decimal base followed by an "e" or "E", then optional
  plus or minus sign, and then a decimal exponent.
* Hexadecimal floating-point constant - bit-accurate representation of a particular
  floating-point number. It starts with "0x" or "0X" prefix, followed by a zero
  or a one, a period, and then the remainder of the mantissa in hexadecimal form,
  with digits from 0-9, a-f, or A-F. The start of the exponent is denoted by a "p"
  or "P", which is then followed by an optional plus or minus sign and then digits
  from 0 to 9, representing decimal value of the exponent. The exponent is never
  optional for hexadecimal floating-point literals.

The default type for floating-point literals is ``float``. Floating-point
literals can be specified by adding one of the following suffixes:

.. list-table:: Operators

  * - Suffix
    - Type
  * - ``f16`` or ``F16``
    - ``float16``
  * - ``f`` or ``F``
    - ``float``
  * - ``d`` or ``D``
    - ``double``


For example:

``float`` type floating point literals

::

  float16 two_f16   = 2.0f16;                // 2.0
  float16 pi_f16    = 0x1.92p+1f16;          // 3.1406
  float16 neg_f16   = -65520.f16;            // -Inf
  float   two_f     = 0x1p+1;                // 2.0
  float   pi_f      = 0x1.921fb6p+1;         // 3.14159274
  float   neg_f     = -0x1.ffep+11;          // -4095.0
  double  two_d     = 2.0d;                  // 2.0
  double  pi_d      = 0x1.921fb54442d18p+1d; // 3.1415926535897931
  double  neg_d     = -0.3333333333333333d;  // -1/3


Also, "Fortran double" format is accepted - a scientific notation with a literal
"d" or "D" used instead of "e". This notation yields a double precision floating
point literal:

::

  double d1 = 1.234d+3;  // 1234.0d
  double d2 = 1.234e+3d; // 1234.0d


String Literals
---------------

String constants in ``ispc`` are denoted by an opening double quote ``"``
followed by any character other than a newline, up to a closing double
quote.  Within the string, a number of special escape sequences can be used
to specify special characters.  These sequences all start with an initial
``\`` and are listed below:

.. list-table:: Escape sequences in strings

  * - ``\\``
    - backslash: ``\``
  * - ``\"``
    - double quotation mark: ``"``
  * - ``\'``
    - single quotation mark: ``'``
  * - ``\a``
    - bell (alert)
  * - ``\b``
    - backspace character
  * - ``\f``
    - formfeed character
  * - ``\n``
    - newline
  * - ``\r``
    - carriage return
  * - ``\t``
    - horizontal tab
  * - ``\v``
    - vertical tab
  * - ``\`` followed by one or more digits from 0-8
    - ASCII character in octal notation
  * - ``\x``, followed by one or more digits from 0-9, a-f, A-F
    - ASCII character in hexadecimal notation

``ispc`` doesn't support a string data type; string constants can be passed
as the first argument to the ``print()`` statement, however.  ``ispc`` also
doesn't support character constants.

The following identifiers are reserved as language keywords: ``bool``,
``break``, ``case``, ``cdo``, ``cfor``, ``cif``, ``const``, ``continue``,
``cwhile``, ``default``, ``delete``, ``do``, ``double``, ``else``, ``enum``,
``export``, ``extern``, ``false``, ``float16``, ``float``, ``for``,
``foreach``, ``foreach_active``, ``foreach_tiled``, ``foreach_unique``,
``goto``, ``if``, ``in``, ``inline``, ``int8``, ``int16``, ``int32``,
``int64``, ``int``, ``invoke_sycl``, ``launch``, ``new``, ``noinline``,
``NULL``, ``print``, ``return``, ``signed``, ``sizeof``, ``soa``, ``static``,
``struct``, ``switch``, ``sync``, ``task``, ``template``, ``true``,
``typedef``, ``typename``, ``uint8``, ``uint16``, ``uint32``, ``uint64``,
``uint``, ``uniform``, ``unmasked``, ``unsigned``, ``varying``, ``void``,
``while``, ``__attribute__``, ``__regcall``, ``__vectorcall``.

``ispc`` defines the following operators and punctuation:

.. list-table:: Operators

  * - Symbols
    - Use
  * - ``=``
    - Assignment
  * - ``+``, ``-``, \*, ``/``, ``%``
    - Arithmetic operators
  * - ``&``, ``|``, ``^``, ``!``, ``~``, ``&&``, ``||``, ``<<``, ``>>``
    - Logical and bitwise operators
  * - ``++``, ``--``
    - Pre/post increment/decrement
  * - ``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``
    - Relational operators
  * - ``*=``, ``/=``, ``+=``, ``-=``, ``<<=``, ``>>=``, ``&=``, ``|=``
    - Compound assignment operators
  * - ``?``, ``:``
    - Selection operators
  * - ``;``
    - Statement separator
  * - ``,``
    - Expression separator
  * - ``.``
    - Member access

A number of tokens are used for grouping in ``ispc``:

.. list-table:: Grouping Tokens

  * - ``(``, ``)``
    - Parenthesization of expressions, function calls, delimiting specifiers
      for control flow constructs.
  * - ``[``, ``]``
    - Array and short-vector indexing
  * - ``{``, ``}``
    - Compound statements


Types
-----

Basic Types and Type Qualifiers
-------------------------------

``ispc`` is a statically-typed language.  It supports a variety of core
basic types:

* ``void``: "empty" type representing no value.
* ``bool``: boolean value; may be assigned ``true``, ``false``, or the
  value of a boolean expression.
* ``int8``: 8-bit signed integer.
* ``unsigned int8``: 8-bit unsigned integer; may also be specified as ``uint8``.
* ``int16``: 16-bit signed integer.
* ``unsigned int16``: 16-bit unsigned integer; may also be specified as ``uint16``.
* ``int``: 32-bit signed integer; may also be specified as ``int32``.
* ``unsigned int``: 32-bit unsigned integer; may also be specified as
  ``unsigned int32``, ``uint32`` or ``uint``.
* ``int64``: 64-bit signed integer.
* ``unsigned int64``: 64-bit unsigned integer; may also be specified as ``uint64``.
* ``float16``: 16-bit floating point value
* ``float``: 32-bit floating point value
* ``double``: 64-bit double-precision floating point value.

There are also a few built-in types related to pointers and memory:

* ``size_t``: the maximum size of any object (structure or array)
* ``ptrdiff_t``: an integer type large enough to represent the difference
  between two pointers
* ``intptr_t``: signed integer type that is large enough to represent
  a pointer value
* ``uintptr_t``: unsigned integer type large enough to represent a pointer

Implicit type conversion between values of different types is done
automatically by the ``ispc`` compiler.  Thus, a value of ``float`` type
can be assigned to a variable of ``int`` type directly.  In binary
arithmetic expressions with mixed types, types are promoted to the "more
general" of the two types, with the following precedence:

::

  double > uint64 > int64 > float > uint32 > int32 >
      float16 > uint16 > int16 > uint8 > int8 > bool

In other words, adding an ``int64`` to a ``double`` causes the ``int64`` to
be converted to a ``double``, the addition to be performed, and a
``double`` value to be returned.  If a different conversion behavior is
desired, then explicit type-casts can be used, where the destination type
is provided in parenthesis around the expression:

::

    double foo = 1. / 3.;
    int bar = (float)foo + (float)foo;  // 32-bit float addition

If a ``bool`` is converted to an integer numeric type (``int``, ``int64``,
etc.), then the result is a non-zero value if the ``bool`` has the value
``true`` and has the value zero otherwise. A ``bool`` with value ``true``
is not guaranteed to be one if converted to an integer numeric type.

Variables can be declared with the ``const`` qualifier, which prohibits
their modification.

::

    const float PI = 3.1415926535;

As in C, the ``extern`` qualifier can be used to declare a function or
global variable defined in another source file, and the ``static``
qualifier can be used to define a variable or function that is only visible
in the current scope.  The values of ``static`` variables declared in
functions are preserved across function calls.

Signed and Unsigned Integer Types
---------------------------------

Like in C and C++ signed and unsigned integer types behave differently with
respect to overflow. Unsigned integer types have defined behavior in case of
overflow and underflow, they are guaranteed to wraparound. I.e. maximum
unsigned integer value plus one is guaranteed to be zero. Signed integer types
have **undefined** behavior in case of overflow and underflow, they are **not**
guaranteed to wraparound. This is done on purpose to enable the compiler to be more
aggressive with optimizations of signed types.

There is a subtle difference with C and C++ for 8 and 16 bit integer types. In
C and C++ binary operations require *integer promotions* for both operands,
while ``ispc`` does not. This means that C and C++ do not have 8 and 16 bit
arithmetic and all operations are promoted to at least to 32 bits, and hence,
overflow and underflow do not happen for these types. If the resulting value is
outside the 8 and 16 bit type range and it is assigned to 8 or 16 bit variable,
the result is truncated. In ``ispc`` there are no *integer promotions* rules,
and hence, overflow and underflow may happen for 8 and 16 bit types.

Note that undefined behavior for signed integer overflow was introduced in
``ispc`` only starting from version ``1.21.0``, which may cause compatibility
issues. This behavior can be managed by ``--[no-]wrap-signed-int`` compiler
switch. ``--no-wrap-signed-int`` enables undefined behavior for signed integer
overflow / underflow and it is the default. If the old behavior (before
``1.21.0``) needs to be preserved, use ``--wrap-signed-int``, which cause
signed integers to have defined wraparound behavior (keep in mind that it will
prevent some compiler optimizations).

``--no-wrap-signed-int`` also lets ``ispc`` assume that the byte offset of an
array element or of pointer arithmetic with a signed index doesn't overflow,
and, with the default 32-bit addressing on a 64-bit target, that the 32-bit
byte offset of an unsigned index doesn't wrap if the index or the pointer is
varying: such an unsigned index whose byte offset doesn't fit in 32 bits gives
undefined behavior, even if it would wrap around to a valid address. ``--wrap-signed-int`` turns these assumptions off,
too.

"uniform" and "varying" Qualifiers
----------------------------------

If a variable has a ``uniform`` qualifier, then there is only a single
instance of that variable shared by all program instances in a gang.  (In
other words, it necessarily has the same value across all of the program
instances.)  In addition to requiring less storage than varying values,
``uniform`` variables lead to a number of performance advantages when they
are applicable (see `Uniform Control Flow`_, for example.)  Varying
variables may be qualified with ``varying``, though doing so has no effect,
as ``varying`` is the default.

There are two exceptions for this rule described in `Pointer Types`_ and
`Type Casting`_ sections.

``uniform`` variables can be modified as the program executes, but only in
ways that preserve the property that they have a single value for the
entire gang.  Thus, it's legal to add two uniform variables together and
assign the result to a uniform variable, but assigning a non-``uniform``
(i.e., ``varying``) value to a ``uniform`` variable is a compile-time
error.

``uniform`` variables implicitly type-convert to varying types as required:

::

   uniform int x = ...;
   int y = ...;
   int z = x * y;  // x is converted to varying for the multiply

Arrays themselves aren't uniform or varying, but the elements that they
store are:

::

    float foo[10];
    uniform float bar[10];

The first declaration corresponds to 10 gang-wide ``float`` values in
memory, while the second declaration corresponds to 10 ``float`` values.


Defining New Names For Types
----------------------------

The ``typedef`` keyword can be used to name types:

::

    typedef int64 BigInt;
    typedef float Float3[3];

Following C's syntax, the code above defines ``BigInt`` to have ``int64``
type and ``Float3`` to have ``float[3]`` type.

Also as in C, ``typedef`` doesn't create a new type: it just provides an
alternative name for an existing type.  Thus, in the above example, it is
legal to pass a value with ``float[3]`` type to a function that has been
declared to take a ``Float3`` parameter.


Pointer Types
-------------

It is possible to have pointers to data in memory; pointer arithmetic,
changing values in memory with pointers, and so forth is supported as in C.
As with other basic types, pointers can be both ``uniform`` and
``varying``.

**Like other types in ispc, pointers are** ``varying`` **by default, if an
explicit** ``uniform`` **qualifier isn't provided. However, the default
variability of the pointed-to type is** ``uniform``. This rule will be
illustrated and explained in examples below.

For example, the ``ptr`` variable in the code below is a varying pointer to
``uniform float`` values.  Each program instance has a separate pointer
value and the assignment to ``*ptr`` generally represents a scatter to
memory.

::

    uniform float a[] = ...;
    int index = ...;
    float * ptr = &a[index];
    *ptr = 1;

A ``uniform`` pointer can be declared with an appropriately-placed
qualifier:

::

    float f = 0;
    varying float * uniform pf = &f;  // uniform pointer to a varying float
    *pf = 1;

The placement of the ``uniform`` qualifier to declare a ``uniform`` pointer
may be initially surprising, but it matches the form of how, for example, a
pointer that is itself ``const`` (as opposed to pointing to a ``const``
type) is declared in C.  (Reading the declaration from right to left gives
its meaning: a uniform pointer to a float that is varying.)

A subtlety comes in in cases like the where a ``uniform`` pointer points to a
``varying`` data type. In this case, each program instance accesses a distinct
location in memory (because the underlying ``varying`` data type is itself laid
out with a separate location in memory for each program instance.)

::

    float a;
    varying float * uniform pa = &a;
    *pa = programIndex;  // same as (a = programIndex)

Also as in C, arrays are silently converted into pointers:

::

    float a[10] = { ... };
    varying float * uniform pa = a;     // pointer to first element of a
    varying float * uniform pb = a + 5; // pointer to 5th element of a

Any pointer type can be explicitly typecast to another pointer type, as
long as the source type isn't a ``varying`` pointer when the destination
type is a ``uniform`` pointer.

::

    float *pa = ...;
    int *pb = (int *)pa;  // legal, but beware

Like other types, ``uniform`` pointers can be typecast to be ``varying``
pointers, however.

Any pointer type can be assigned to a ``void`` pointer without a type cast:

::

    float foo(void *);
    int *bar = ...;
    foo(bar);

There is a special ``NULL`` value that corresponds to a NULL pointer.  As a
special case, the integer value zero can be implicitly converted to a NULL
pointer and pointers are implicitly converted to boolean values in
conditional expressions.

::

    void foo(float *ptr) {
        if (ptr != 0) { // or, (ptr != NULL), or just (ptr)
           ...

It is legal to explicitly type-cast a pointer type to an integer type and
back from an integer type to a pointer type.  Note that this  conversion
isn't performed implicitly, for example for function calls.

Function Pointer Types
----------------------

Pointers to functions can also be taken and used as in C and C++.
The syntax for declaring function pointer types is the same as in those
languages; it's generally easiest to use a ``typedef`` to help:

::

    int inc(int v) { return v+1; }
    int dec(int v) { return v-1; }

    typedef int (*FPType)(int);
    FPType fptr = inc;  // vs. int (*fptr)(int) = inc;

Given a function pointer, the function it points to can be called:

::

    int x = fptr(1);

It's not necessary to take the address of a function to assign it to a
function pointer or to dereference it to call the function.

As with pointers to data in ``ispc``, function pointers can be either
``uniform`` or ``varying``.  A call through a ``uniform`` causes all of the
running program instances in the gang to call into the target function; the
implications of a call through a ``varying`` function pointer are discussed
in the section `Gang Convergence Guarantees`_.


Reference Types
---------------

``ispc`` also provides reference types (like C++ references) that can be
used for passing values to functions by reference, allowing functions can
return multiple results or modify existing variables.

::

    void increment(float &f) {
        ++f;
    }

As in C++, once a reference is bound to a variable, it can't be rebound
to a different variable:

::

    float a = ..., b = ...;
    float &r = a;  // makes r refer to a
    r = b;  // assigns b to a, doesn't make r refer to b

An important limitation with references in ``ispc`` is that references
can't be bound to varying lvalues; doing so causes a compile-time error to
be issued.  This situation is illustrated in the following code, where
``vptr`` is a ``varying`` pointer type (in other words, there each program
instance in the gang has its own unique pointer value)

::

    uniform float * uniform uptr = ...;
    float &ra = *uptr;  // ok
    uniform float * varying vptr = ...;
    float &rb = *vptr;  // ERROR: *ptr is a varying lvalue type

(The rationale for this limitation is that references must be represented
as either a uniform pointer or a varying pointer internally.  While
choosing a varying pointer would provide maximum flexibility and eliminate
this restriction, it would reduce performance in the common case where a
uniform pointer is all that's needed.  As a work-around, a varying pointer
can be used in cases where a varying lvalue reference would be desired.)

Enumeration Types
-----------------

It is possible to define user-defined enumeration types in ``ispc`` with
the ``enum`` keyword, which is followed by an optional enumeration type name
and then a brace-delimited list of enumerators with optional values:

::

    enum Color { RED, GREEN, BLUE };
    enum Flags {
        UNINITIALIZED = 0,
        INITIALIZED = 2,
        CACHED = 4
    };

Each ``enum`` declaration defines a new type; an attempt to implicitly
convert between enumerations of different types gives a compile-time error,
but enumerations of different types can be explicitly cast to one other.

::

    Color c = (Color)CACHED;

Enumerators are implicitly converted to integer types, however, so they can
be directly passed to routines that take integer parameters and can be used
in expressions including integers, for example.  However, the integer
result of such an expression must be explicitly cast back to the enumerated
type if it to be assigned to a variable with the enumerated type.

::

    Color c = RED;
    int nextColor = c+1;
    c = (Color)nextColor;

In this particular case, the explicit cast could be avoided using an
increment operator.

::

    Color c = RED;
    ++c;  // c == GREEN now


Short Vector Types
------------------

``ispc`` supports a parameterized type to define short vectors.  These
short vectors can only be used with basic types like ``float`` and ``int``;
they can't be applied to arrays or structures.  Note: ``ispc`` does *not*
use these short vectors to facilitate program vectorization; they are
purely a syntactic convenience.  Using them or writing the corresponding
code without them shouldn't lead to any noticeable performance differences
between the two approaches.

Syntax similar to C++ templates is used to declare these types:

::

    float<3> foo;   // vector of three floats
    double<6> bar;

The length of these vectors can be arbitrarily long, though the expected
usage model is relatively short vectors.

You can use ``typedef`` to create types that don't carry around
the brackets around the vector length:

::

    typedef float<3> float3;

The vector length must be a compile-time constant.

::

    uniform int i = foo();
    float<i> vec; // ERROR: length must be compile-time constant

Arithmetic on these short vector types works as one would expect; the
operation is applied component-wise to the values in the vector. The vector
length can be a template parameter.  Here is a short example:

::

    template <int N>
    float<N> func(float<N> a, float<N> b) {
        a += b;    // add individual elements of a and b
        a *= 2.;   // multiply all elements of a by 2
        bool<N> test = a < b;  // component-wise comparison
        return test ? a : b;   // return each minimum component
    }

As shown by the above code, scalar types automatically convert to
corresponding vector types when used in vector expressions.  In this
example, the constant ``2.`` above is converted to a three-vector of 2s for
the multiply in the second line of the function implementation.

Type conversion between other short vector types also works as one would
expect, though the two vector types must have the same length:

::

    float<3> foo = ...;
    int<3> bar = foo;    // ok, cast elements to ints
    int<4> bat = foo;    // ERROR: different vector lengths
    float<4> bing = foo; // ERROR: different vector lengths

For convenience, short vectors can be initialized with a list of individual
element values:

::

    float x = ..., y = ..., z = ...;
    float<3> pos = { x, y, z };

Omitted short-vector elements in an initializer list are initialized to zero.


There are two mechanisms to access the individual elements of these short
vector data types.  The first is with the array indexing operator:

::

    float<4> foo;
    for (uniform int i = 0; i < 4; ++i)
        foo[i] = i;

``ispc`` also provides a specialized mechanism for naming and accessing
the first few elements of short vectors based on an overloading of
the structure member access operator.  The syntax is similar to that used
in HLSL, for example.

::

    float<3> position;
    position.x = ...;
    position.y = ...;
    position.z = ...;

More specifically, the first element of any short vector type can be
accessed with ``.x`` or ``.r``, the second with ``.y`` or ``.g``, the third
with ``.z`` or ``.b``, and the fourth with ``.w`` or ``.a``.  Just like
using the array indexing operator with an index that is greater than the
vector size, accessing an element that is beyond the vector's size is
undefined behavior and may cause your program to crash.

It is also possible to construct new short vectors from other short vector
values using this syntax, extended for "swizzling".  For example,

::

    float<3> position = ...;
    float<3> new_pos = position.zyx;  // reverse order of components
    float<2> pos_2d = position.xy;

Though a single element can be assigned to, as in the examples above, it is
not currently possible to use swizzles on the left-hand side of assignment
expressions:

::

    int8<2> foo = ...;
    int8<2> bar = ...;
    foo.yz = bar;   // Error: can't assign to left-hand side of expression


Array Types
-----------

Arrays of any type can be declared just as in C and C++:

::

    float a[10]; // array of 10 varying floats
    uniform int * varying b[20]; // array of 20 varying pointers to uniform int

Multidimensional arrays can be specified as arrays of arrays; the following
declares an array of 5 arrays of 15 floats.

::

    uniform float a[5][15];

The size of arrays must be a compile-time constant, though array size can
be determined from array initializer lists; see the following section,
`Declarations and Initializers`_, for details.  One exception to this is
that functions can be declared to take "unsized arrays" as parameters:

::

    void foo(float array[], int length);

Finally, the name of an array will be automatically implicitly converted to
a uniform pointer to the array type if needed:

::

    uniform int a[10];
    int * uniform ap = a;


Struct Types
------------

Aggregate data structures can be built using ``struct``.

::

    struct Foo {
        float time;
        int flags[10];
    };

As in C++, after a ``struct`` is declared, an instance can be created using
the ``struct``'s name:

::

    Foo f;

Alternatively, ``struct`` can be used before the structure name:

::

    struct Foo f;

Members in a structure declaration may each have ``uniform`` or ``varying``
qualifiers, or may have no rate qualifier, in which case their variability
is initially "unbound".

::

    struct Bar {
        uniform int a;
        varying int b;
        int c;
    };


In the declaration above, the variability of ``c`` is unbound.  The
variability of struct members that are unbound is resolved when a struct is
defined; if the ``struct`` is ``uniform``, then unbound members are
``uniform``, and if the ``struct`` is ``varying``, then unbound members are
varying.

::

    Bar vb;
    uniform Bar ub;

Here, ``b`` is a ``varying Bar`` (since ``varying`` is the default
variability).  If ``Bar`` is defined as above, then ``vb.a`` is still a
``uniform int``, since its variability was bound in the original
declaration of the ``Bar`` type.  Similarly, ``vb.b`` is ``varying``.  The
variability of ``vb.c`` is ``varying``, since ``vb`` is ``varying``.

(Similarly, ``ub.a`` is ``uniform``, ``ub.b`` is ``varying``, and ``ub.c``
is ``uniform``.)

In most cases, it's worthwhile to declare ``struct`` members with unbound
variability so that all have the same variability for both ``uniform`` and
``varying`` structs.  In particular, if a ``struct`` has a member with
bound ``uniform`` type, it's not possible to index into an array of the
struct type with a ``varying`` index.  Consider the following example:

::

    struct Foo { uniform int a; };
    uniform Foo f[...] = ...;
    int index = ...;
    Foo fv = f[index];  // ERROR

Here, the ``Foo`` type has a member with bound ``uniform`` variability.
Because ``index`` has a different value for each program instance in the
above code, the value of ``f[index]`` needs to be able to store a different
value of ``Foo::a`` for each program instance.  However, a ``varying Foo``
still has only a single ``a`` member, since ``a`` was declared with
``uniform`` variability in the declaration of ``Foo``.  Therefore, the
indexing operation in the last line results in an error.


Operators Overloading
---------------------

ISPC has support for overloaded operators for ``struct`` types. This allows you
to define custom behavior when operators are used with your ``struct`` types.

Binary Operators
----------------

Binary operators that can be overloaded include: ``*, /, %, +, -, >>, <<, ==,
!=, <, >, <=, >=, &, |, ^, &&, and ||``. Operator overloading support is
similar to the one in the C++ language.

To overload a binary operator for ``struct S``, you need to declare and
implement a function using keyword ``operator``, which accepts two parameters of
type ``struct S`` or ``struct S&`` and returns either of these types or another
appropriate type. For example:

::

    struct S { float re, im;};
    struct S operator*(struct S a, struct S b) {
        struct S result;
        result.re = a.re * b.re - a.im * b.im;
        result.im = a.re * b.im + a.im * b.re;
        return result;
    }

    void foo(struct S a, struct S b) {
        struct S mul = a*b;
        print("a.re:   %\na.im:   %\n", a.re, a.im);
        print("b.re:   %\nb.im:   %\n", b.re, b.im);
        print("mul.re: %\nmul.im: %\n", mul.re, mul.im);
    }

Unary Operators
----------------

ISPC also supports overloading unary operators: ``++, --, -, !, and ~``. For
unary operators, the implementation depends on the operator type:

1. **Prefix Increment/Decrement (** ``++x`` **,** ``--x`` **)**: Define a function that
   takes a reference to your struct and returns the modified struct.

::

    struct S operator++(struct S &s) {
        // Increment logic here
        s.value++;
        return s;
    }

2. **Postfix Increment/Decrement (** ``x++`` **,** ``x--`` **)**: Define a function that
   takes a reference to your struct and an additional dummy int parameter,
   returning the original value before modification.

::

    struct S operator++(struct S &s, int) {
        struct S temp = s;  // Save original value
        s.value++;          // Modify the original
        return temp;        // Return saved original
    }

3. **Unary Minus, Logical NOT, Bitwise NOT (** ``-x`` **,** ``!x`` **,** ``~x`` **)**: Define a
   function that takes your struct by value and returns an appropriate result.

::

    struct S operator-(struct S s) {
        struct S result;
        result.value = -s.value;
        return result;
    }

    bool operator!(struct S s) {
        return s.value == 0;  // Return true if "empty" or "zero"
    }

Assignment Operators
--------------------

ISPC also supports overloading assignment operators for ``struct`` types. The assignment
operators include: ``=, +=, -=, *=, /=, %=, <<=, >>=, &=, |=, and ^=``. This allows for
more intuitive operations with custom data types.

1. **Basic Assignment (** ``=`` **)**: Define a function that takes a reference to your struct
   as the left-hand side and a value (or reference) of another type as the right-hand side,
   returning a reference to the modified struct.

::

    struct Matrix {
        float elements[16];
    };

    struct Matrix& operator=(struct Matrix &A, const struct FloatMatrix &B) {
        // Copy elements with possible type conversion
        for (uniform int i = 0; i < 16; i++) {
            A.elements[i] = B.elements[i];  // Implicit float to double conversion
        }
        return A;
    }

2. **Compound Assignment (** ``+=`` **,** ``-=`` **, etc.)**: Define a function that takes a reference
   to your struct as the left-hand side and a value (or reference) as the right-hand side,
   returning a reference to the modified struct.

::

    struct Vector2 {
        float x, y;
    };

    struct Vector2& operator+=(struct Vector2 &v, const struct Vector2 &other) {
        v.x += other.x;
        v.y += other.y;
        return v;
    }

    void foo() {
        struct Vector2 v = {1.0f, 2.0f};
        struct Vector2 u = {3.0f, 4.0f};

        v += u;  // v now contains {4.0f, 6.0f}
    }


Structure of Array Types
------------------------

If data can be laid out in memory so that the executing program instances
access it via loads and stores of contiguous sections of memory, overall
performance can be improved noticeably.  One way to improve this memory
access coherence is to lay out structures in "structure of arrays" (SOA)
format in memory; the benefits from SOA layout are discussed in more detail
in the `Use "Structure of Arrays" Layout When Possible`_ section in the
ispc Performance Guide.

.. _Use "Structure of Arrays" Layout When Possible: perfguide.html#use-structure-of-arrays-layout-when-possible

``ispc`` provides two key language-level capabilities for laying out and
accessing data in SOA format:

* An ``soa`` keyword that transforms a regular ``struct`` into an SOA version
  of the struct.
* Array indexing syntax for SOA arrays that transparently handles SOA
  indexing.

As an example, consider a simple struct declaration:

::

    struct Point { float x, y, z; };

With the ``soa`` rate qualifier, an array of SOA variants of this structure
can be declared:

::

    soa<8> Point pts[...];

The in-memory layout of the ``Point`` instances has had the SOA transformation
applied, such that there are 8 ``x`` values in memory followed by 8 ``y``
values, and so forth.  Here is the effective declaration of ``soa<8>
Point``:

::

    struct { uniform float x[8], y[8], z[8]; };

Given an array of SOA data, array indexing (and pointer arithmetic) is done
so that the appropriate values from the SOA array are accessed.  For
example, given:

::

    soa<8> Point pts[...];
    uniform float x = pts[10].x;

The generated code effectively accesses the second 8-wide SOA structure and
then loads the third ``x`` value from it.  In general, one can write the
same code to access arrays of SOA elements as one would write to access
them in AOS layout.

Note that it directly follows from SOA layout that the layout of a single
element of the array isn't contiguous in memory--``pts[1].x`` and
``pts[1].y`` are separated by 7 ``float`` values in the above example.

There are a few limitations to the current implementation of SOA types in
``ispc``; these may be relaxed in future releases:

* It's illegal to typecast ``soa`` data to ``void`` pointers.
* Reference types are illegal in SOA structures
* All members of SOA structures must have no rate qualifiers--specifically,
  it's illegal to have an explicitly-qualified ``uniform`` or ``varying``
  member of a structure that has ``soa`` applied to it.


Declarations and Initializers
-----------------------------

Variables are declared and assigned just as in C:

::

    float foo = 0, bar[5];
    float bat = func(foo);

More complex declarations are also possible:

::

    void (*fptr_array[16])(int, int);

Here, ``fptr_array`` is an array of 16 pointers to functions that have
``void`` return type and take two ``int`` parameters.

If a variable is declared without an initializer expression, then its value
is undefined until a value is assigned to it.  Reading an undefined
variable is undefined behavior.

Any variable that is declared at file scope (i.e. outside a function) is a
global variable.  If a global variable is qualified with the ``static``
keyword, then it is only visible within the compilation unit in which it was
defined.  As in C/C++, a variable with a ``static`` qualifier inside a
function maintains its value across function invocations.

As in C++, variables don't need to be declared at the start of a basic
block:

::

    int foo = ...;
    if (foo < 2) { ... }
    int bar = ...;

Variables can also be declared in ``for`` statement initializers:

::

    for (int i = 0; ...)

Varying variables can be initialized with individual element values in braces.
The number of values has to be equal to the target width. So, static varying
initialization is not portable across targets with different widths unless
guarded with ``#if TARGET_WIDTH``:

::

    #if TARGET_WIDTH == 4
        varying int bar = { 1, 2, 3, 4 };
    #elif TARGET_WIDTH == 8
        varying int bar = { 1, 2, 3, 4, 5, 6, 7, 8 };
    #elif TARGET_WIDTH == 16
        ...
    #endif

However, there is a special case when only one value is in braces. All
vector elements are initialized with this value:

::

    varying int x = { 3, };

It is effectively equivalent to:

::

    varying int x = 3;

Arrays can be initialized with individual element values in braces:

::

    int bar[2][4] = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } };

An array with an initializer expression can be declared with some or all of
its dimensions unspecified.  In this case, the "shape" of the initializer
expression is used to determine the array dimensions:

::

    // This corresponds to bar[2][4], due to the initializer expression
    int bar[][] = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } };

Structures can also be initialized by providing element values in braces:

::

    struct Color { float r, g, b; };
    ....
    Color d = { 0.5, .75, 1.0 }; // r = 0.5, ...

Arrays of structures and arrays inside structures can be initialized with
the expected syntax:

::

    struct Foo { int x; float bar[3]; };
    Foo fa[2] = { { 1, { 2, 3, 4 } }, { 10, { 20, 30, 40 } } };
    // now, fa[1].bar[2] == 40, and so forth

Variables with const qualifiers can be initialized using the values of
previously initialized const variables including arithmetic operations above
them:

::

    const uniform int x = 1;
    const uniform int y = 1 + 2;
    ...
    const varying int x = { 1, 2, 3, 2 + 2 };
    const varying int y = x * 2;

Constexpr
^^^^^^^^^

``constexpr`` declares variables and functions that can be evaluated at
compile time. ``constexpr`` values can be used in constant-expression
contexts such as array sizes, short vector lengths, ``switch`` case labels,
enumerator values, non-type template arguments, and default parameter values.

**Constexpr variables**

- ``constexpr`` implies ``const``.
- ``constexpr`` is not allowed on ``typedef`` declarations.
- The initializer must be a constant expression.
- Supported types (v1): atomic, enum, pointer, short vector, array, and struct.
- Arrays must have fully specified sizes.
- Struct/array elements must themselves be constexpr-supported types.
- Pointer values are limited to null or addresses of globals/functions.
- ``constexpr`` values may be ``uniform`` or ``varying``. Varying constexpr
  values are lane-wise compile-time constants; contexts that require uniform
  constants still require uniform results.

Examples:

::

    constexpr uniform int Tile = 16;
    uniform float buf[Tile];

    struct Pair { int a; int b; };
    constexpr uniform Pair P = { 1, 2 };
    constexpr uniform int PB = P.b;

    constexpr uniform int Arr[3] = { 10, 20, 30 };
    constexpr uniform int A2 = Arr[2];

    constexpr varying int lane = programIndex;
    constexpr varying int off = lane * 4;

**Constexpr functions**

``constexpr`` functions can be evaluated at compile time when called in a
constant-expression context. The function is still generated as normal code
and can be called at runtime.

Requirements (v1):

- The function body must be constexpr-suitable at definition time.
- The function must return a value (no ``void`` return in v1).
- The function may call other ``constexpr`` functions and supported
  ``@llvm.ispc.bitcast`` overloads for equal-width integer/floating-point
  reinterpretation, including uniform short vectors with equal logical
  payload sizes. Storage padding does not participate in the bitcast. Integer
  saturating add/subtract intrinsics, ``@llvm.smin``, ``@llvm.smax``,
  ``@llvm.umin``, ``@llvm.umax``, and CPU ``@llvm.ispc.packmask`` can also be
  evaluated. The standard library's integer min/max, saturating add/subtract,
  and numeric bit-conversion builtins have equivalent compiler-supplied
  constant-evaluation semantics. Runtime calls retain their target-specific
  implementations.
- ``constexpr`` is not allowed on function parameters.
- Control flow conditions must be uniform.
- Pointer dereference is not allowed; address-of is limited to globals/functions
  (not locals/parameters).
- ``task``, ``export``, and ``extern "C"/"SYCL"`` are not allowed on
  ``constexpr`` functions in v1.
- A constexpr function has ODR linkage (``linkonce_odr``) by default.
- ``static`` and explicitly ``inline`` constexpr functions have internal
  linkage, following the existing ISPC rules for those qualifiers.

Example:

::

    constexpr uniform int gcd(uniform int a, uniform int b) {
        while (b != 0) {
            uniform int t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    uniform int buf[gcd(48, 18)];

**Templates and intrinsic immediates**

A constexpr function can calculate a control value for a normal runtime
function template. Dependent expressions such as ``operation<N + 1>()`` and
``operation<control(N)>()`` are evaluated after template substitution. Local
constexpr variables can also be used as non-type arguments.

LLVM intrinsic immediate arguments must evaluate to uniform scalar constants.
The compiler evaluates and emits these operands before optimization; this does
not depend on inlining. To preserve this guarantee across library layers, pass
the control as a non-type template argument until the direct intrinsic call.
An ordinary ``uniform int`` function parameter is not a constant inside its
callee, even if every caller supplies a constant.

For example, the AMX template overloads use this pattern::

    #include <amx.isph>

    constexpr uniform int accumulator_tile(uniform int first) {
        return first + 2;
    }

    template<int First> void clear_accumulator() {
        amx_tile_zero<accumulator_tile(First)>();
    }

The target must support the instantiated AMX operation. Tile indices are
checked before conversion to the intrinsic's operand type.

Uniform scalar ``&&``, ``||``, and ``?:`` short-circuit during constant
evaluation. Varying expressions that require writes under a partial lane mask
cannot be evaluated as constexpr in v1. Initialized local arrays, structs, and
short vectors support element assignment, including nested elements and
compound assignments. Array and short-vector indices must be uniform and in
bounds. Copying an aggregate preserves value semantics: changing the copy does
not change the original. Writes through pointers or references remain
unsupported.

Existing ``float16bits``, ``floatbits``, ``doublebits``, and ``intbits`` calls
can be used in constant expressions. These operations preserve the exact bit
pattern, including signed zero and NaN payloads, for uniform and varying
values. Floating-point ``abs``, ``isinf``, ``isfinite``, and ``signbits`` share
their implementations with constant evaluation. Their call syntax and runtime
semantics are unchanged.

**Forward references**

Global initializers, default parameter values, and static assertions may call ``constexpr``
functions defined later in the same file. Other constant-expression contexts
(array sizes, short vector lengths, template arguments) still require
definitions to be visible before use.

**Static assertions**

``static_assert(condition, "message");`` checks a condition during compilation.
The message is optional. The condition must be a uniform scalar compile-time
constant convertible to ``bool``. Static assertions can appear at file scope
or inside a function body and emit no runtime instructions.

Use static assertions to validate immediate operands before narrowing them to
the type required by an intrinsic::

    template<uint64 Scale>
    constexpr uniform int checked_scale() {
        static_assert(Scale == 1 || Scale == 2 || Scale == 4 || Scale == 8,
                      "Scale must be one of 1, 2, 4, or 8.");
        return (uniform int)Scale;
    }

Assertions in templates are checked when the template is instantiated.
Local constexpr variables can be used after their declarations. An ordinary
function parameter is not a compile-time constant, including a parameter of
a constexpr function. ``static_assert`` is a declaration check, so an assertion
in a runtime-dead branch still applies. ``--opt=disable-assertions`` affects
runtime assertions and does not disable static assertions.


Attributes
----------

ISPC provides GNU-style attribute syntax using the ``__attribute__`` keyword.
This section contains the list of currently supported attributes.

noescape
--------

``__attribute__((noescape))`` can be placed on a function parameter of a
uniform pointer type. It informs the compiler that the pointer cannot escape,
i.e., no reference to the object the pointer points to, derived from the
parameter value, will survive after the function returns. Applying this
attribute to a varying pointer type is not supported.

::

    uniform int *uniform global_ptr;

    void nonescaping(__attribute__((noescape)) uniform int * uniform ptr) {
        // OK, because ptr doesn't escape the function
        *ptr = 1;
    }

    void escaping(__attribute__((noescape)) uniform int * uniform ptr) {
        // Not OK, because ptr escapes the function
        global_ptr = ptr;
    }


address_space
-------------

``__attribute__((address_space(N)))`` is an Xe-specific attribute that can be
applied to a pointer type or a reference type.  The value of this type points
to or refers to the value allocated in the provided address space.  The address
space is a non-negative integer value, and the default address space is 0.
ISPC doesn't support allocation of data in address spaces other than the
default one.  Placing this attribute to a varying pointer or reference type is
not supported.

::

    uniform int example(__attribute__((address_space(1))) uniform int *uniform ptr) {
        // ptr points to value in address space 1
        return *ptr;
    }

    // allocation of data in non-default address space is not supported
    __attribute__((address_space(1))) uniform int x;


unmangled
---------

``__attribute__((unmangled))`` can be applied to a function declaration to
prevent its name from being mangled. This is useful when name mangling is not
desired, but other qualifiers like ``export`` or ``extern`` are unsuitable due
to the additional features they introduce.

::

    __attribute__((unmangled)) void foo(int a, int b);


external_only
----------------

``__attribute__((external_only))`` can be applied to a function with
``export`` qualifier. It informs the compiler that it should not generate an
ISPC version of the function. This is useful for functions that are only called
from C/C++ in case when the user wants to reduce the size of the generated
code. The same effect can be achieved by using the ``-ffunction-sections`` compiler
option but not in all cases (e.g., shared libraries with ISPC code), so this
attribute is provided as more fine-grained control.

The ``--no-internal-export-functions`` command-line flag can be used to apply
this behavior to all exported functions in the compilation unit, without having
to annotate each function individually. This flag is enabled by default
(``--internal-export-functions``) to maintain backward compatibility.

deprecated
----------

``__attribute__((deprecated))`` can be applied to a function to mark it as
deprecated. The compiler will issue a warning when the function is called.
There are two ways to use this attribute in ISPC with or without a message:

::

    __attribute__((deprecated)) void foo();
    __attribute__((deprecated("Use bar() instead."))) void foo();

aligned
-------

``__attribute__((aligned(N)))`` can be applied to variables to specify their
alignment:

::

    __attribute__((aligned(16))) uniform int x;

To specify the alignment of a type (such as a struct), place the attribute
after the struct definition. This means that any variable of this type will be
aligned unless overridden.

::

    struct S { int x; } __attribute__((aligned(16)));
    // v is aligned to 16 bytes
    struct S v;

Consider the following example that combines both the type alignment and the
variable alignment.

::

    // v16 is aligned to 16 bytes
    __attribute__((aligned(16))) struct S { int x; } __attribute__((aligned(32))) v16;
    // v32 is aligned to 32 bytes
    struct S v32;

Note that ISPC doesn't support ``__attribute__((aligned))`` without an
argument. It also doesn't support placing the aligned attribute for specific
members of struct types.

Expressions
-----------

All of the operators from C that you'd expect for writing expressions are
present.  Rather than enumerating all of them, here is a short summary of
the range of them available in action.

::

    unsigned int i = 0x1234feed;
    unsigned int j = (i << 3) ^ ~(i - 3);
    i += j / 6;
    float f = 1.234e+23;
    float g = j * f / (2.f * i);
    double h = (g < 2) ? f : g/5;

Structure member access and array indexing also work as in C.

::

   struct Foo { float f[5]; int i; };
   Foo foo = { { 1,2,3,4,5 }, 2 };
   return foo.f[4] - foo.i;


The address-of operator, pointer dereference operator, and pointer member
operator also work as expected.

::

    struct Foo { float a, b, c; };
    Foo f;
    Foo * uniform fp = &f;
    (*fp).a = 0;
    fp->b = 1;

As in C and C++, evaluation of the ``||`` and ``&&`` logical operators as
well as the selection operator ``? :`` is "short-circuited"; the right hand
side won't be evaluated if the value from the left-hand side determines the
logical operator's value.  For example, in the following code,
``array[index]`` won't be evaluated for values of ``index`` that are
greater than or equal to ``NUM_ITEMS``.

::

    if (index < NUM_ITEMS && array[index] > 0) {
        // ...
    }

Short-circuiting may impose some overhead in the generated code; for cases
where short-circuiting is undesirable due to performance impact, see
the section `Logical and Selection Operations`_, which introduces helper
functions in the standard library that provide these operations without
short-circuiting.


Dynamic Memory Allocation
-------------------------

``ispc`` programs can dynamically allocate (and free) memory, using syntax
based on C++'s ``new`` and ``delete`` operators:

::

   int count = ...;
   int *ptr = new int[count];
   // use ptr...
   delete[] ptr;

In the above code, each program instance allocates its own ``count`` sized
array of ``uniform int`` values, uses that memory, and then deallocates
that memory.  Uses of ``new`` and ``delete`` in ``ispc`` programs are
implemented as calls to C library's aligned memory allocation routines,
which are platform-dependent (``posix_memalign()`` and ``free()`` on Linux\*
and macOS\* and ``_aligned_malloc()`` and ``_aligned_free()`` on Windows\*). So it's
advised to pair ISPC's ``new`` and ``delete`` with each other, but not with
C/C++ memory management functions.

Note that the rules for ``uniform`` and ``varying`` for ``new`` are
analogous to the corresponding rules for pointers (as described in
`Pointer Types`_).  Specifically, if a specific rate qualifier isn't
provided with the ``new`` expression, then the default is that a "varying"
``new`` is performed, where each program instance performs a unique
allocation.  The allocated type, in turn, is by default ``uniform``.

After a pointer has been deleted, it is illegal to access the memory it
points to.  However, that deletion happens on a per-program-instance basis.
In other words, consider the following code:

::

    int *ptr = new int[count];
    // use ptr
    if (count > 1000)
        delete[] ptr;
    // ...

Here, the program instances where ``count`` is greater than 1000 have
deleted the dynamically allocated memory pointed to by ``ptr``, but the
other program instances have not.  As such, it's illegal for the former set
of program instances to access ``*ptr``, but it's perfectly fine for the
latter set to continue to use the memory ``ptr`` points to.  Note that it
is illegal to delete a pointer value returned by ``new`` more than one
time.

Sometimes, it's useful to be able to do a single allocation for the entire
gang of program instances.  A ``new`` statement can be qualified with
``uniform`` to indicate a single memory allocation:

::

    float * uniform ptr = uniform new float[10];

While a regular call to ``new`` returns a ``varying`` pointer (i.e. a
distinct pointer to separately-allocated memory for each program instance),
a ``uniform new`` performs a single allocation and returns a ``uniform``
pointer.  Recall that with a ``uniform`` ``new``, the default variability
of the allocated type is ``varying``, so the above code is allocating an
array of ten ``varying float`` values.

When using ``uniform new``, it's important to be aware of a subtlety; if
the returned pointer is stored in a varying pointer variable (as may be
appropriate and useful for the particular program being written), then the
varying pointer may inadvertently be passed to a subsequent ``delete``
statement, which is an error: effectively

::

    varying float * ptr = uniform new float[10];
    // use ptr...
    delete ptr;  // ERROR: varying pointer is deleted

In this case, ``ptr`` will be deleted multiple times, once for each
executing program instance, which is an error (unless it happens that only
a single program instance is active in the above code.)

When using ``new`` statements, it's important to make an appropriate choice
of ``uniform`` or ``varying``, for both the ``new`` operator itself as well
as the type of data being allocated, based on the program's needs.
Consider the following four memory allocations:

::

    uniform float * uniform p1 = uniform new uniform float[10];
    float * uniform p2 = uniform new float[10];
    float * p3 = new float[10];
    varying float * p4 = new varying float[10];

Assuming that a ``float`` is 4 bytes in memory and if the gang size is 8
program instances, then the first allocation represents a single allocation
of 10 ``uniform float`` values (40 bytes), the second is a single
allocation of 10 ``varying float`` values (8*4*10 = 320 bytes), the third
is 8 allocations of 10 ``uniform float`` values (8 allocations of 40 bytes
each), and the last performs 8 allocations of 320 bytes each.

Note in particular that varying allocations of varying data types are rarely
desirable in practice.  In that case, each program instance is performing a
separate allocation of ``varying float`` memory.  In this case, it's likely
that the program instances will only access a single element of each
``varying float``, which is wasteful.  (This in turn is partially why the
allocated type is uniform by default with both pointers and ``new``
statements.)

Although ``ispc`` doesn't support constructors or destructors like C++, it
is possible to provide initializer values with ``new`` statements:

::

    struct Point { float x, y, z; };
    Point *pptr = new Point(10, 20, 30);

Here for example, the "x" element of the returned ``Point`` is initialized
to have the value 10 and so forth.  In general, the rules for how
initializer values provided in ``new`` statements are used to initialize
complex data types follow the same rules as initializers for variables
described in `Declarations and Initializers`_.


Type Casting
------------

C-style type casting expressions work as in the C language with an exception that
unbound type is not treated as ``varying`` by default.

When typecasting to some type ``T`` without specifying a variability, the
variability is derived from the type of expression being casted. I.e. the
expression ``(int) E`` has the same variability as original expression ``E``.
This feature may lead to confusion when the resulting expression is used
as a function argument. Consider an example:

::

    float bar(uniform float f);
    float bar(varying float f);
    float foo(uniform int B) {
       return bar((float)B);
    }

This code will yield the following warning suggesting to use fully qualified
type in this case.

::

   Warning: Typecasting to type "/*unbound*/ float" (variability not specified)
          from "uniform" type "uniform int32" results in "uniform" variability.
          In the context of function argument it may lead to unexpected behavior.
          Casting to "uniform float" is recommended.


Control Flow
------------

``ispc`` supports most of C's control flow constructs, including ``if``,
``switch``, ``for``, ``while``, ``do``.  It has limited support for
``goto``, detailed below.  It also supports variants of C's control flow
constructs that provide hints about the expected runtime coherence of the
control flow at that statement.  It also provides parallel looping
constructs, ``foreach`` and ``foreach_tiled``, all of which will be
detailed in this section.

Conditional Statements: "if"
----------------------------

The ``if`` statement behaves precisely as in C; the code in the "true"
block only executes if the condition evaluates to ``true``, and if an
optional ``else`` clause is provided, the code in the "else" block only
executes if the condition is false.

::

    float x = ..., y = ...;
    if (x < 0.)
        y = -y;
    else
        x *= 2.;

Conditional Statements: "switch"
--------------------------------

The ``switch`` conditional statement is also available, again with the same
behavior as in C; the expression used in the ``switch`` must be of integer
type (but it can be uniform or varying).  As in C, if there is no ``break``
statement at the end of the code for a given case, execution "falls
through" to the following case.  These features are demonstrated in the
code below.

::

    int x = ...;
    switch (x) {
    case 0:
    case 1:
        foo(x);
        /* fall through */
    case 5:
        x = 0;
        break;
    default:
        x *= x;
    }


Iteration Statements
--------------------

In addition to the standard iteration statements ``for``, ``while``, and
``do``, inherited from C/C++, ``ispc`` provides a number of additional
specialized ways to iterate over data.

Basic Iteration Statements: "for", "while", and "do"
----------------------------------------------------

``ispc`` supports ``for``, ``while``, and ``do`` loops, with the same
specification as in C.  As in C++, variables can be declared in the ``for``
statement itself:

::

    for (uniform int i = 0; i < 10; ++i) {
      // loop body
    }
    // i is now no longer in scope

You can use ``break`` and ``continue`` statements in ``for``, ``while``,
and ``do`` loops; ``break`` breaks out of the current enclosing loop, while
``continue`` has the effect of skipping the remainder of the loop body and
jumping to the loop step.

Note that all of these looping constructs have the effect of executing
independently for each of the program instances in a gang; for example, if
one of them executes a ``continue`` statement, other program instances
executing code in the loop body that didn't execute the ``continue`` will
be unaffected by it.


Iteration over active program instances: "foreach_active"
---------------------------------------------------------

The ``foreach_active`` construct specifies a loop that serializes over the
active program instances: the loop body executes once for each active
program instance, and with only that program instance executing.

As an example of the use of this construct, consider an application where
each program instance independently computes an offset into a shared array
that is being updated:

::

    uniform float array[...] = { ... };
    int index = ...;
    ++array[index];

If more than one active program instance computes the same value for
``index``, the above code has undefined behavior (see the section `Data
Races Within a Gang`_ for details.)  The increment of ``array[index]``
could instead be written inside a ``foreach_active`` statement:

::

    foreach_active (index) {
        ++array[index];
    }


The variable name provided in parenthesis after the ``foreach_active``
keyword (here, ``index``), causes a ``const uniform int64`` local variable
of that name to be declared, where the variable takes the ``programIndex``
value of the program instance executing at each loop iteration.

In the code above, because only one program instance is executing at a time
when the loop body executes, the update to ``array`` is well-defined.
Note that for this particular example, the "local atomic" operations in
the standard library could be used instead to safely update ``array``.
(However, local atomic functions aren't always available or appropriate for
more complex cases.)

``continue`` statements may be used inside ``foreach_active`` loops, though
``break`` and ``return`` are prohibited.  The order in which the active
program instances are processed in the loop is not defined.

See the `Using "foreach_active" Effectively`_ Section in the ``ispc``
Performance Guide for more details about ``foreach_active``.

.. _Using "foreach_active" Effectively: perfguide.html#using-foreach-active-effectively



Iteration over unique elements: "foreach_unique"
------------------------------------------------

It can be useful to iterate over the elements of a varying variable,
processing the subsets that have the same value together.  For
example, consider a varying variable ``x`` that has the values ``{1, 2, 2,
1, 1, 0, 0, 0}``, where the program is running on a target with a gang size
of 8 program instances.  Here, ``x`` has three unique values across the
program instances: ``0``, ``1``, and ``2``.

The ``foreach_unique`` looping construct allows us to iterate over these
unique values.  In the code below, the ``foreach_unique`` loop body
executes once for each of the three unique values, with execution mask set
to match the program instances where the varying value matches the current
unique value being processed.

::

    int x = ...; // assume {1, 2, 2, 1, 1, 0, 0, 0}
    foreach_unique (val in x) {
        extern void func(uniform int v);
        func(val);
    }

In the above, ``func()`` will be called three times, once with value 0,
once with value 1, and once with value 2.  When it is called for value 0,
only the last three program instances will be executing, and so forth.  The
order in which the loop executes for the unique values isn't defined.

The varying expression that provides the values to be iterated over is only
evaluated once, and it must be of an atomic type (``float``, ``int``,
etc.), an ``enum`` type, or a pointer type.  The iteration variable ``val``
is a variable of ``const uniform`` type of the iteration type; it can't be
modified within the loop.  Finally, ``break`` and ``return`` statements are
illegal within the loop body, but ``continue`` statements are allowed.


Parallel Iteration Statements: "foreach" and "foreach_tiled"
------------------------------------------------------------

The ``foreach`` and ``foreach_tiled`` constructs specify loops over a
possibly multi-dimensional domain of integer ranges.  Their role goes
beyond "syntactic sugar"; they provide one of the two key ways of
expressing parallel computation in ``ispc``.

In general, a ``foreach`` or ``foreach_tiled`` statement takes one or more
dimension specifiers separated by commas, where each dimension is specified
by ``identifier = start ... end``, where ``start`` is a signed integer
value less than or equal to ``end``, specifying iteration over all integer
values from ``start`` up to and including ``end-1``.  An arbitrary number
of iteration dimensions may be specified, with each one spanning a
different range of values.  Within the ``foreach`` loop, the given
identifiers are available as ``const varying int32`` variables.  The
execution mask starts out "all on" at the start of each ``foreach`` loop
iteration, but may be changed by control flow constructs within the loop.

It is illegal to have a ``break`` statement or a ``return`` statement
within a ``foreach`` loop; a compile-time error will be issued in this
case.  (It is legal to have a ``break`` in a regular ``for`` loop that's
nested inside a ``foreach`` loop.)  ``continue`` statements are legal in
``foreach`` loops; they have the same effect as in regular ``for`` loops:
a program instance that executes a ``continue`` statement effectively
skips over the rest of the loop body for the current iteration.

It is also currently illegal to have nested ``foreach`` statements; this
limitation will be removed in a future release of ``ispc``.

As a specific example, consider the following ``foreach`` statement:

::

    foreach (j = 0 ... height, i = 0 ... width) {
        // loop body--process data element (i,j)
    }

It specifies a loop over a 2D domain, where the ``j`` variable goes from 0
to ``height-1`` and ``i`` goes from 0 to ``width-1``.  Within the loop, the
variables ``i`` and ``j`` are available and initialized accordingly.

``foreach`` loops actually cause the given iteration domain to be
automatically mapped to the program instances in the gang, so that all of
the data can be processed, in gang-sized chunks.  As a specific example,
consider a simple ``foreach`` loop like the following, on a target where
the gang size is 8:

::

    foreach (i = 0 ... 16) {
        // perform computation on element i
    }

One possible valid execution path of this loop would be for the program
counter to step through the statements of this loop just ``16/8==2``
times; the first time through, with the ``varying int32`` variable ``i``
having the values (0,1,2,3,4,5,6,7) over the program instances, and the
second time through, having the values (8,9,10,11,12,13,14,15), thus
mapping the available program instances to all of the data by the end of
the loop's execution.

In general, however, you shouldn't make any assumptions about the order in
which elements of the iteration domain will be processed by a ``foreach``
loop.  For example, the following code exhibits undefined behavior:

::

    uniform float a[10][100];
    foreach (i = 0 ... 10, j = 0 ... 100) {
        if (i == 0)
            a[i][j] = j;
        else
            // Error: can't assume that a[i-1][j] has been set yet
            a[i][j] = a[i-1][j];

The ``foreach`` statement generally subdivides the iteration domain by
selecting sets of contiguous elements in the inner-most dimension of the
iteration domain.  This decomposition approach generally leads to coherent
memory reads and writes, but may lead to worse control flow coherence than
other decompositions.

Therefore, ``foreach_tiled`` decomposes the iteration domain in a way that
tries to map locations in the domain to program instances in a way that is
compact across all of the dimensions.  For example, on a target with an
8-wide gang size, the following ``foreach_tiled`` statement might process
the iteration domain in chunks of 2 elements in ``j`` and 4 elements in
``i`` each time.  (The trade-offs between these two constructs are
discussed in more detail in the `ispc Performance Guide`_.)

.. _ispc Performance Guide: perfguide.html#improving-control-flow-coherence-with-foreach-tiled

::

    foreach_tiled (j = 0 ... height, i = 0 ... width) {
        // loop body--process data element (i,j)
    }


Parallel Iteration with "programIndex" and "programCount"
---------------------------------------------------------

In addition to ``foreach`` and ``foreach_tiled``, ``ispc`` provides a
lower-level mechanism for mapping SPMD program instances to data to operate
on via the built-in ``programIndex`` and ``programCount`` variables.

``programIndex`` gives the index of the SIMD-lane being used for running
each program instance.  (In other words, it's a varying integer value that
has value zero for the first program instance, and so forth.)  The
``programCount`` builtin gives the total number of instances in the gang.
Together, these can be used to uniquely map executing program instances to
input data. [#]_

.. [#] ``programIndex`` is analogous to ``get_global_id()`` in OpenCL* and
       ``threadIdx`` in CUDA*.

As a specific example, consider an ``ispc`` function that needs to perform
some computation on an array of data.

::

    for (uniform int i = 0; i < count; i += programCount) {
        float d = data[i + programIndex];
        float r = ....
        result[i + programIndex] = r;
    }

Here, we've written a loop that explicitly loops over the data in chunks of
``programCount`` elements.  In each loop iteration, the running program
instances effectively collude amongst themselves using ``programIndex`` to
determine which elements to work on in a way that ensures that all of the
data elements will be processed.  In this particular case, a ``foreach``
loop would be preferable, as ``foreach`` naturally handles the case where
``programCount`` doesn't evenly divide the number of elements to be
processed, while the loop above assumes that case implicitly.


Remember that ``foreach`` begins each loop iteration with an "all on"
execution mask, meaning all program instances are active at the start.
In contrast, a ``for`` loop using ``programIndex`` and ``programCount``
respects the current execution mask, which may disable some instances.
To match the behavior of ``foreach`` with regard to masking, you should
use an ``unmasked`` region. For example:

::

    foreach (index = 0 ... 16) {
        values[index] = select(upd, newVal, values[index]);
    }


will be equivalent to the following code:

::

  unmasked {
      for (uniform int i = 0; i < 16; i+=programCount) {
          int index = i + programIndex;
          values[index] = select(upd, newVal, values[index]);
      }
  }


Unstructured Control Flow: "goto"
---------------------------------

``goto`` statements are allowed in ``ispc`` programs under limited
circumstances; specifically, only when the compiler can determine that if
any program instance executes a ``goto`` statement, then all of the program
instances will be running at that statement, such that all will follow the
``goto``.

Put another way: it's illegal for there to be "varying" control flow
statements in scopes that enclose a ``goto`` statement.  An error is issued
if a ``goto`` is used in this situation.

The syntax for adding labels to ``ispc`` programs and jumping to them with
``goto`` is the same as in C.  The following code shows a ``goto`` based
equivalent of a ``for`` loop where the induction variable ``i`` goes from
zero to ten.

::

      uniform int i = 0;
    check:
      if (i > 10)
          goto done;
      // loop body
      ++i;
      goto check;
    done:
      // ...


"Coherent" Control Flow Statements: "cif" and Friends
-----------------------------------------------------

``ispc`` provides variants of all of the standard control flow constructs
that allow you to supply a hint that control flow is expected to be
coherent at a particular point in the program's execution.  These
mechanisms provide the compiler a hint that it's worth emitting extra code
to check to see if the control flow is in fact coherent at run-time, in
which case a simpler code path can often be executed.

The first of these statements is ``cif``, indicating an ``if`` statement
that is expected to be coherent.  The usage of ``cif`` in code is just the
same as ``if``:

::

    cif (x < y) {
        ...
    } else {
        ...
    }

``cif`` provides a hint to the compiler that you expect that most of the
executing SPMD programs will all have the same result for the ``if``
condition.

Along similar lines, ``cfor``, ``cdo``, and ``cwhile`` check to see if all
program instances are running at the start of each loop iteration; if so,
they can run a specialized code path that has been optimized for the "all
on" execution mask case.


Functions and Function Calls
----------------------------

Like C, functions must be declared in ``ispc`` before they are called,
though a forward declaration can be used before the actual function
definition.  Also like C, arrays are passed to functions by reference.
Recursive function calls are legal:

::

    int gcd(int a, int b) {
        if (a == 0)
            return b;
        else
            return gcd(b%a, a);
    }

Functions can be declared with a number of qualifiers that affect their
visibility and capabilities.  As in C/C++, functions have global visibility
by default.  If a function is declared with a ``static`` qualifier, then it
is only visible in the file in which it was declared.

::

    static float lerp(float t, float a, float b) {
        return (1.-t)*a + t*b;
    }

Any function that can be launched with the ``launch`` construct in ``ispc``
must have a ``task`` qualifier; see `Task Parallelism: "launch" and "sync"
Statements`_ for more discussion of launching tasks in ``ispc``.

A function can also be given the ``unmasked`` qualifier; this qualifier
indicates that all program instances should be made active at the start of
the function execution (or, equivalently, that the current execution mask
shouldn't be passed to the function from the function call site.)  If it is
known that a function will always be called when all program instances are
executing, adding this qualifier can slightly improve performance.  See the
Section `Re-establishing The Execution Mask`_ for more discussion of
``unmasked`` program code.

Functions that are intended to be called from C/C++ application code must
have the ``export`` qualifier.  This causes them to have regular C linkage
and to have their declarations included in header files, if the ``ispc``
compiler is directed to generate a C/C++ header file for the file it
compiled. By default, ISPC generates both C/C++ and ISPC versions of the
function with the ``export`` qualifier. In cases when there are no calls from ISPC
code to the ``export`` function, the ISPC version of the function is not needed
and can be removed either by using the ``-ffunction-sections`` compiler option
together with the linker-specific option that collects garbage sections or by
using ``__attribute__((external_only))``.

::

    export uniform float inc(uniform float v) {
        return v+1;
    }

Finally, any function defined with an ``inline`` qualifier will always be
inlined by ``ispc``; ``inline`` is not a hint, but forces inlining.  The
compiler will opportunistically inline short functions depending on their
complexity, but any function that should always be inlined should have the
``inline`` qualifier. Similarly, any function defined with a ``noinline``
qualifier will never be inlined by ``ispc``. ``noinline`` and ``inline``
cannot be used on the same function.


Function Overloading
--------------------

Functions can be overloaded by parameter type. Given multiple definitions
of a function, ``ispc`` uses the following model to choose the best function:
each type conversion has an associated cost. ``ispc`` tries to find the conversion
with the smallest cost. When ``ispc`` cannot find any suitable conversion, the
function is rejected. ``ispc`` then sums the costs for all arguments and
chooses the function with the smallest total cost. If the chosen function
has some arguments whose costs are greater than their costs in another function,
this is treated as ambiguous.
Type conversion costs are ordered from lowest to highest:

1. Parameter types match exactly.
2. Function parameter type is a reference and parameters match when reference-type parameters are considered equivalent to their underlying type.
3. Function parameter type is a const-reference and parameters match when reference-type parameters are considered equivalent to their underlying type, ignoring const attributes.
4. Parameters match exactly, except constant attributes. [NO CONSTANT ATTRIBUTES LATER]
5. Parameters match exactly, except reference attributes. [NO REFERENCES ATTRIBUTES LATER]
6. Parameters match with only type conversions that don't risk losing any information (for example, converting an int16 value to an int32 parameter value.)
7. Parameters match with only promotions from uniform to varying types.
8. Parameters match using arbitrary type conversion, without changing variability from uniform to varying (e.g., int to float, float to int.)
9. Parameters match with widening and promotions from uniform to varying types. (combination of "6" and "7")
10. Parameters match using arbitrary type conversion, including also changing variability from uniform to varying.

* If the function parameter type is a reference and neither "2" nor "3" is suitable, the function is not suitable
* If "10" is not suitable, the function is not suitable


Re-establishing The Execution Mask
----------------------------------

As discussed in `Functions and Function Calls`_, a function that is
declared with an ``unmasked`` qualifier starts execution with all program
instances running, regardless of the execution mask at the site of the
function call.  A block of statements can also be enclosed with
``unmasked`` to have the same effect within a function:

::

    int a = ..., b = ...;
    if (a < b) {
        // only program instances where a < b are executing here
        unmasked {
            // now all program instances are executing
        }
        // and again only the a < b instances
    }

``unmasked`` can be useful in cases where the programmer wants to "change
the axis of parallelism" or use nested parallelism, as shown in the
following code:

::

    uniform WorkItem items[...] = ...;
    foreach (itemNum = 0 ... numItems) {
        // do computation on items[itemNum] to determine if it needs
        // further processing...
        if (/* itemNum needs processing */) {
            foreach_active (i) {
                unmasked {
                    uniform int uItemNum = extract(itemNum, i);
                    // apply entire gang of program instances to uItemNum
                }
            }
        }
    }

The general idea is that we are first using SPMD parallelism to determine
which of the items requires further processing, checking a gang's worth of
them concurrently inside the ``foreach`` loop.  Assuming that only a subset
of them needs further processing, would be wasteful to do this work within
the ``foreach`` loop in the same program instance that made the initial
determination of whether more work as needed; in this case, all of the
program instances corresponding to items that didn't need further
processing would be inactive, with corresponding unused computational
capability in the system.

In the above code, this issue is avoided by working on each of the items
requiring more processing in turn with ``foreach_active`` and then using
``unmasked`` to re-establish execution of all of the program instances.
The entire gang can in turn be applied to the computation to be done for
each ``items[itemNum]``.

The ``unmasked`` statement should be used with care; it can lead to a
number of surprising cases of undefined program behavior.  For example,
consider the following code:

::

    void func(float);
    float a = ...;
    float b;
    if (a < 0) {
        b = 0;
        unmasked {
            if (b == 0)
                func(a);
        }
    }

The variable ``a`` is initialized to some value and ``b`` is declared but
not initialized, and thus has an undefined value.  Within the ``if`` test,
we have assigned zero to ``b``, though only for the program instances
currently executing--i.e. those where ``a < 0``.  After re-establishing the
executing mask with ``unmasked``, we then compare ``b`` to zero--this
comparison is well-defined (and "true") for the program instances where ``a
< 0``, but it is undefined for any program instances where that isn't the
case, since the value of ``b`` is undefined for those program instances.
Similar surprising cases can arise when writing to ``varying`` variables
within ``unmasked`` code.

As a general rule, code within an ``unmasked`` block, or a function with
the ``unmasked`` qualifier should use great care when accessing ``varying``
variables that were declared in an outer scope.


Task Parallel Execution
-----------------------

In addition to the facilities for using SPMD for parallelism across the
SIMD lanes of one processing core, ``ispc`` also provides facilities for
parallel execution across multiple cores though an asynchronous function
call mechanism via the ``launch`` keyword.  A function called with
``launch`` executes as an asynchronous task, often on another core in the
system.

Task Parallelism: "launch" and "sync" Statements
------------------------------------------------

One option for combining task-parallelism with ``ispc`` is to just use
regular task parallelism in the C/C++ application code (be it through
Intel® oneAPI Threading Building Blocks, OpenMP or another task system), and
for tasks to use ``ispc`` for SPMD parallelism across the vector lanes as
appropriate.  Alternatively, ``ispc`` also has support for launching tasks
from ``ispc`` code.  (Check the ``examples/cpu/mandelbrot_tasks`` example to
see how it is used.)

Any function that is launched as a task must be declared with the
``task`` qualifier:

::

    task void func(uniform float a[], uniform int index) {
        ...
        a[index] = ....
    }

Tasks must return ``void``; a compile time error is issued if a
non-``void`` task is defined.

Given a task declaration, a task can be launched with ``launch``:

::

    uniform float a[...] = ...;
    launch func(a, 1);

Program execution continues asynchronously after a ``launch`` statement in
a function; thus, a function shouldn't access values written by a task it
has launched within the function without synchronization.  A function can
use a ``sync`` statement to wait for all launched tasks to finish:

::

    launch func(a, 1);
    sync;
    // now safe to use computed values in a[]...

Alternatively, any function that launches tasks has an automatically-added
implicit ``sync`` statement before it returns, so that functions that call
a function that launches tasks don't have to worry about outstanding
asynchronous computation from that function.

The task generated by a ``launch`` statement is a single gang's worth of
work.  The same program instances are respectively active and inactive at
the start of the task as were active and inactive when their ``launch``
statement executed.  To make all program instances in the launched gang be
active, the ``unmasked`` construct can be used (see `Re-establishing The
Execution Mask`_.)

There are two ways to write code that launches multiple tasks.
First, one task can be launched at a time, with parameters passed to the
task to help it determine what part of the overall computation it's
responsible for:

::

    for (uniform int i = 0; i < 100; ++i)
        launch func(a, i);

This code launches 100 tasks, each of which presumably does some
computation that is keyed off of the given value ``i``.  In general, one
should launch many more tasks than there are processors in the system to
ensure good load-balancing, but not so many that the overhead of scheduling
and running tasks dominates the computation.

Alternatively, a number of tasks may be launched from a single ``launch``
statement.  We might instead write the above example with a single
``launch`` like this:

::

    launch[100] func2(a);

Where an integer value (not necessarily a compile-time constant) is
provided to the ``launch`` keyword in square brackets; this number of tasks
will be enqueued to be run asynchronously.  Within each of the tasks, two
special built-in variables are available--``taskIndex``, and ``taskCount``.
The first, ``taskIndex``, ranges from zero to one minus the number of tasks
provided to ``launch``, and ``taskCount`` equals the number of launched
tasks.  Thus, in this example we might use ``taskIndex`` in the
implementation of ``func2`` to determine which array element to process.

::

    task void func2(uniform float a[]) {
        ...
        a[taskIndex] = ...
    }

Inside functions with the ``task`` qualifier, two additional built-in
variables are provided in addition to ``taskIndex`` and ``taskCount``:
``threadIndex`` and ``threadCount``.  ``threadCount`` gives the total
number of hardware threads that have been launched by the task system.
``threadIndex`` provides an index between zero and ``threadCount-1`` that
gives a unique index that corresponds to the hardware thread that is
executing the current task.  The ``threadIndex`` can be used for accessing
data that is private to the current thread and thus doesn't require
synchronization to access under parallel execution.

The tasking system also supports multi-dimensional partitioning (currently up
to three dimensions). To launch a 3D grid of tasks, for example with ``N0``,
``N1``, and ``N2`` tasks in the x-, y-, and z-dimensions respectively

::

  float data[N2][N1][N0]
  task void foo_task()
  {
     data[taskIndex2][taskIndex1][threadIndex0] = taskIndex;
  }

we use the following ``launch`` expressions:

::

  launch [N2][N1][N0] foo_task()

or

::

  launch [N0,N1,N2] foo_task()

Value of ``taskIndex`` is equal to ``taskIndex0 + taskCount0*(taskIndex1 +
taskCount1*taskIndex2)`` and it ranges from ``0`` to  ``taskCount-1``, where
``taskCount = taskCount0*taskCount1*taskCount2``. If ``N1`` and/or ``N2`` are
not specified in the ``launch`` expression, a value of ``1`` is assumed.
Finally, for a one-dimensional grid of tasks, ``taskIndex`` is equivalent to
``taskIndex0`` and ``taskCount`` is equivalent to ``taskCount0``.


Task Parallelism: Runtime Requirements
--------------------------------------

If you use the task launch feature in ``ispc``, you must provide C/C++
implementations of three specific functions that manage launching and
synchronizing parallel tasks; these functions must be linked into your
executable.  Although these functions may be implemented in any
language, they must have "C" linkage (i.e. their prototypes must be
declared inside an ``extern "C"`` block if they are defined in C++.)

By using user-supplied versions of these functions, ``ispc`` programs can
easily interoperate with software systems that have existing task systems
for managing parallelism.  If you're using ``ispc`` with a system that
isn't otherwise multi-threaded and don't want to write custom
implementations of them, you can use the implementations of these functions
provided in the ``examples/common/tasksys.cpp`` file in the ``ispc``
distributions.

If you are implementing your own task system, the remainder of this section
discusses the requirements for these calls.  You will also likely want to
review the example task systems in ``examples/common/tasksys.cpp`` for reference.
If you are not implementing your own task system, you can skip reading the
remainder of this section.

Here are the declarations of the three functions that must be provided to
manage tasks in ``ispc``:

::

    void *ISPCAlloc(void **handlePtr, int64_t size, int32_t alignment);
    void ISPCLaunch(void **handlePtr, void *f, void *data, int count0, int count1, int count2);
    void ISPCSync(void *handle);

All three of these functions take an opaque handle (or a pointer to an
opaque handle) as their first parameter.  This handle allows the task
system runtime to distinguish between calls to these functions from
different functions in ``ispc`` code.  In this way, the task system
implementation can efficiently wait for completion on just the tasks
launched from a single function.

The first time one of ``ISPCLaunch()`` or ``ISPCAlloc()`` is called in an
``ispc`` function, the ``void *`` pointed to by the ``handlePtr`` parameter
will be ``NULL``.  The implementations of these function should then
initialize ``*handlePtr`` to a unique handle value of some sort.  (For
example, it might allocate a small structure to record which tasks were
launched by the current function.)  In subsequent calls to these functions
in the emitted ``ispc`` code, the same value for ``handlePtr`` will be
passed in, such that loading from ``*handlePtr`` will retrieve the value
stored in the first call.

At function exit (or at an explicit ``sync`` statement), a call to
``ISPCSync()`` will be generated if ``*handlePtr`` is non-``NULL``.
Therefore, the handle value is passed directly to ``ISPCSync()``, rather
than a pointer to it, as in the other functions.

The ``ISPCAlloc()`` function is used to allocate small blocks of memory to
store parameters passed to tasks.  It should return a pointer to memory
with the given size and alignment.  Note that there is no explicit
``ISPCFree()`` call; instead, all memory allocated within an ``ispc``
function should be freed when ``ISPCSync()`` is called.

``ISPCLaunch()`` is called to launch one or more asynchronous
tasks.  Each ``launch`` statement in ``ispc`` code causes a call to
``ISPCLaunch()`` to be emitted in the generated code.  The three parameters
after the handle pointer to the function are relatively straightforward;
the ``void *f`` parameter holds a pointer to a function to call to run the
work for this task, ``data`` holds a pointer to data to pass to this
function, and ``count0``, ``count1`` and ``count2`` are the number of instances
of this function to enqueue for asynchronous execution.  (In other words,
``count0``, ``count1`` and ``count2`` correspond to the value ``n0``, ``n1``
and ``n2`` in a multiple-task launch statement like ``launch[n2][n1][n0]`` or
``launch [n0,n1,n2]`` respectively.)

The signature of the provided function pointer ``f`` is

::

    void (*TaskFuncPtr)(void *data, int threadIndex, int threadCount,
                        int taskIndex, int taskCount,
                        int taskIndex0, int taskIndex1, int taskIndex2,
                        int taskCount0, int taskCount1, int taskCount2);

When this function pointer is called by one of the hardware threads managed
by the task system, the ``data`` pointer passed to ``ISPCLaunch()`` should
be passed to it for its first parameter; ``threadCount`` gives the total
number of hardware threads that have been spawned to run tasks and
``threadIndex`` should be an integer index between zero and ``threadCount``
uniquely identifying the hardware thread that is running the task.  (These
values can be used to index into thread-local storage.)

The value of ``taskCount`` should be the total number of tasks launched in the
``launch`` statement (it must be equal to ``taskCount0*taskCount1*taskCount2``)
that caused the call to ``ISPCLaunch()`` and each of the calls to this function
should be given a unique value of ``taskIndex``, ``taskIndex0``, ``taskIndex1``
and ``taskIndex2`` between zero and ``taskCount``, ``taskCount0``,
``taskCount1`` and ``taskCount2`` respectively,  with ``taskIndex = taskIndex0
+ taskCount0*(taskIndex1 + taskCount1*taskIndex2)``, to distinguish which of
the instances of the set of launched tasks is running.


LLVM Intrinsic Functions
------------------------

``ispc`` programs can call LLVM intrinsics directly. The syntax is similar to
a normal function call, but the name starts with the ``@`` symbol:

::

    uniform int bits = @llvm.ctpop(x);
    float transpose = @llvm.matrix.transpose(matrix, 2, 4);

LLVM intrinsics are useful when ``ispc`` doesn't generate a specific
instruction that is needed for performance, or when there is no higher level
primitive in the language or the standard library, for example for new ISA
extensions (VNNI, AMX and so on). If you find a case where an LLVM intrinsic
is beneficial in your code, please let us know by opening an issue in the
``ispc`` `bug tracker`_.

The set of intrinsics, their names and their signatures are defined by the
LLVM version that ``ispc`` is built with, and may change between ``ispc``
releases. Code that depends on a specific LLVM version should check the
``LLVM_VERSION_MAJOR`` and ``LLVM_VERSION_MINOR`` macros:

::

    int8 masked_load(uniform int8 * uniform ptr, int8 passthru) {
    #if LLVM_VERSION_MAJOR >= 22
        return @llvm.masked.load(ptr, __mask, passthru);
    #else
        // The alignment argument was removed in LLVM 22, 1l is an int32 literal.
        return @llvm.masked.load(ptr, 1l, __mask, passthru);
    #endif
    }

Types of LLVM Intrinsic Arguments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The types of the arguments are mapped to LLVM types in the same way as for
any other ``ispc`` function:

* ``uniform`` values of atomic types are LLVM scalars: ``int8``/``uint8`` to
  ``i8``, ``int16``/``uint16`` to ``i16``, ``int32``/``uint32`` to ``i32``,
  ``int64``/``uint64`` to ``i64``, ``float16`` to ``half``, ``float`` to
  ``float``, ``double`` to ``double`` and ``bool`` to ``i1``. LLVM integer
  types are signless, so signed and unsigned types are passed the same way;
  the intrinsic itself defines how the bits are interpreted (for example,
  ``llvm.smax`` and ``llvm.umax``).
* ``varying`` values are LLVM vectors with the target width, for example
  ``varying float`` is ``<8 x float>`` on ``avx2-i32x8``. ``varying bool`` is
  the mask type of the target, which is ``<N x i1>`` on AVX-512 targets and a
  vector of integers of the target element width on other targets (for
  example ``<8 x i32>`` on ``avx2-i32x8``).
* ``uniform`` short vectors are passed as LLVM vectors with their number of
  elements, for example ``uniform float<4>`` as ``<4 x float>`` and
  ``uniform double<2>`` as ``<2 x double>``, also when the type of an
  overloaded intrinsic is deduced from them (``@llvm.fabs`` of a
  ``uniform float<4>`` calls ``llvm.fabs.v4f32``). In other code ``ispc``
  pads ``uniform`` short vectors: the number of elements is rounded up to a
  power of two and to at least 128 bits counted in ``TARGET_ELEMENT_WIDTH``
  bytes per element. ``ispc`` removes the padding when it calls the intrinsic
  and adds it back to the result, so the intrinsic works on the elements of the
  vector only.
* ``uniform`` pointers are LLVM pointers (``ptr``).

The return type of the call is mapped back to an ``ispc`` type: LLVM scalars
to ``uniform`` types (integers to signed types), vectors with the target width
to ``varying`` types, other fixed-width vectors of atomic types to
``uniform`` short vectors, pointers to ``uniform int8 * uniform`` and
target-width vectors of pointers to ``varying uint64``. A vector with the
target width is always mapped to a ``varying`` type, so a ``uniform`` short
vector with the target width (for example ``uniform float<8>`` on
``avx2-i32x8``) can't be passed to an intrinsic, and such a result is returned
as a ``varying`` value. The result can then be converted to the needed
type, for example to an unsigned type.

Numeric ``@llvm.ispc.bitcast(value, type_value)`` is an ISPC operation with an
explicit destination type: it preserves the ISPC type of ``type_value``,
including signedness and short-vector shape. A uniform short vector therefore
stays uniform even when its element count equals the target width. This rule
also applies during constant evaluation, which uses the ISPC source and
destination types rather than inferring them from LLVM types.

The ISPC aliases ``@llvm.ispc.sadd.sat``, ``@llvm.ispc.ssub.sat``,
``@llvm.ispc.uadd.sat``, and ``@llvm.ispc.usub.sat`` likewise preserve the ISPC
integer type, including uniform short-vector shape. Both arguments must have
the same integer type, ignoring ``const``. The operation name determines
signed or unsigned saturation; the result retains the first argument's type.
These aliases and the corresponding raw LLVM saturation intrinsics support
constant evaluation. Raw LLVM intrinsic spellings retain the canonical type
mapping described above. CPU ``@llvm.ispc.packmask`` also supports constant
evaluation, packing each logical mask lane's low bit in target byte order.

Intrinsics with struct, token, metadata or scalable vector parameters or
results (for example ``llvm.sadd.with.overflow``, the constrained
floating-point intrinsics or the AArch64 SVE intrinsics) and intrinsics with a
variable number of arguments can't be called from ``ispc``.

Overloaded LLVM Intrinsics
^^^^^^^^^^^^^^^^^^^^^^^^^^

Many LLVM intrinsics are overloaded, i.e. they can be used with different
types. ``ispc`` deduces these types from the types of the arguments and
declares the intrinsic accordingly, so the name can be written without the type
suffix. The type suffix in the name is ignored if it's present, so the
following calls are equivalent and call ``llvm.ctpop.v8i32`` on
``avx2-i32x8``:

::

    int popcount1(int x) { return @llvm.ctpop(x); }
    int popcount2(int x) { return @llvm.ctpop.i32(x); }

Omitting the suffix is recommended, especially in function templates, where
the types of the arguments depend on the template parameters:

::

    template <typename T> T popcount(T x) { return @llvm.ctpop(x); }

    uniform int64 a = popcount<uniform int64>(x); // calls llvm.ctpop.i64
    varying int16 b = popcount<varying int16>(y); // calls llvm.ctpop.v8i16 on avx2-i32x8

Each overloaded type has to be the type of one of the arguments (including
the arguments that LLVM declares to have the same type as the result, as in
``llvm.fshl``). Intrinsics whose overloaded types can't be deduced this way,
such as ``llvm.vector.interleave2``, can't be called.

An overloaded type is deduced from the first argument that has it. The other
arguments of the same type are then converted to it like the arguments of any
other function call, which can truncate them. For example, in
``@llvm.umin(a, b)`` with ``uniform int8 a`` and ``uniform int32 b``, the
intrinsic is ``llvm.umin.i8`` and ``b`` is converted to ``int8``. Convert the
arguments explicitly if a different type is needed.

For intrinsics that use a target-width vector of pointers, such as
``llvm.masked.gather`` and ``llvm.masked.scatter``, the addresses are passed as
``varying uint64`` values.

Constant Arguments of LLVM Intrinsics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some parameters of LLVM intrinsics must be immediate values, for example the
``is_zero_poison`` flag of ``llvm.ctlz`` or the dimensions of
``llvm.matrix.transpose``. The arguments of these parameters must be
compile-time constants: literals, constant expressions, ``const`` variables
with constant initializers or non-type template parameters.

::

    template <bool ZeroIsPoison> uniform int clz(uniform int x) {
        return @llvm.ctlz(x, ZeroIsPoison);
    }

Target Checks of LLVM Intrinsics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Target-specific intrinsics are checked against the target:

* ``llvm.x86.*`` intrinsics can be called only on x86 targets, and the CPU
  (set by ``--target`` or ``--cpu``) must support the ISA extension of the
  intrinsic. For example, ``llvm.x86.avx512.vpdpbusd.512`` requires
  ``avx512_vnni``, and the AMX intrinsics require the corresponding AMX
  features.
* ``llvm.arm.*`` intrinsics can be called only when compiling for 32-bit ARM
  and ``llvm.aarch64.*`` intrinsics only when compiling for AArch64. The CPU
  features are not checked for these intrinsics.
* The intrinsics of other targets can be called only when compiling for that
  target architecture, for example ``llvm.wasm.*`` for WebAssembly. Intrinsics
  of targets that ``ispc`` doesn't compile for, such as ``llvm.nvvm.*`` or
  ``llvm.amdgcn.*``, can't be called.


Function Templates
------------------

``ispc`` supports function templates with syntax and semantics similar to C++.
The feature is currently experimental and may change in future versions of
``ispc``. Please report any issues or suggestions about this feature on the
``ispc`` `bug tracker`_ or `GitHub Discussions`_.

What is currently supported:

* Function templates definitions with template type parameters (i.e.
  ``template<typename T> T add(T a, T b) { return a + b;}``).
* Calling template functions through explicit template arguments specification
  syntax (i.e. ``add<int>(1, 2);``).
* Template argument deduction and calling template functions through regular
  function call syntax (i.e. ``add(1, 2);``).
* Explicit template function instantiations (i.e.
  ``template int add<int>(int a, int b);``).
* Explicit template function specializations (i.e.
  ``template<> int add<int>(int a, int b) { return a - b;}``).
* Non-type template parameters (integral, bool and enumeration types).

What is currently not supported, but is planned to be supported:

* Default values for template parameters.
* Template arguments deduction in template function specializations.

While template argument deduction rules generally follow C++, there are some
differences caused by existence of ``uniform``, ``varying`` and ``unbound``
types in ``ispc`` type system.  The template type parameter may resolve only to
``uniform`` and ``varying`` types, but not to ``unbound`` type. Consider the
following example:

::

    template <typename T> T add(T a, T b) { return a + b; }

    void foo() {
        // Note that these two lines call the same function:
        int i1 = add<int>(1, 2);                 // T = varying int
        varying int i2 = add<varying int>(1, 2); // T = varying int

        // And this call a uniform version:
        uniform int i3 = add<uniform int>(1, 2); // T = uniform int
    }

The variability of template type parameter ``T`` may be overwritten by
``uniform`` and ``varying`` keywords, so ``uniform T`` and ``varying T``  are
always valid types. But when ``uniform T`` and ``varying T`` are used to specify
template function parameters it has an effect on template argument deduction
process.  If variability keyword is specified and the type was successfully
deduced, the default variability of type ``T`` is assumed to be the opposite of
the variability keyword.  The logic behind it is that the keyword was specified
"on purpose" to changed the variability of the type ``T``. Consider the
following example:

::

    template <typename T> void foo1(T t);
    template <typename T> void foo2(uniform T t);
    template <typename T> void foo3(varying T t);

    void bar() {
        uniform int ui;
        varying int vi;
        foo1(ui); // T is uniform int
        foo1(vi); // T is varying int
        foo2(ui); // T is varying int!
        foo2(vi); // error: varying type cannot be passed to uniform parameter
        foo3(ui); // T is uniform int!
        foo3(vi); // T is uniform int!
    }

Note, to get the insight of the results of template argument deduction, it might
be useful to specify ``--ast-dump`` flag to ``ispc`` compiler.

ISPC supports template function specializations that can be used to provide alternative
implementations for a specific set of template parameters. To define template function
specialization, the primary template should be already present in the program. If specialization
is defined after it was used, the error will be issued. Template arguments deduction in
template function specializations is not yet supported. Consider the following example:

::

    // primary template
    template <typename T> int goo(T a1, T a2) {
      return a1 + a2;
    }

    // declaration of specialization for int type
    template <> int goo<int>(int a1, int a2);

    // error: no matching function template found for specialization.
    template <> int goo<float, int>(float a1, int a2) {
      return a1 + a2;
    }

    // error: template arguments deduction is not yet supported in template function specialization.
    template <> int goo(float a1, float a2) {
      return a1 + a2;
    }

    float foo(int a1, float a2) {
      float a = goo<int>(a1, (int)a2); //specialization for int type will be called
      double b = goo<double>((double)a1, (double)a2); //primary template will be instantiated for double type
      return a + b;
    }

    // definition of specialization for int type
    template <> int goo<int>(int a1, int a2) {
      return a1 * a2;
    }

    // error: template function specialization was already defined
    template <> int goo<int>(int a1, int a2) {
      return a1 * a2;
    }

For non-type template parameters, the following rules apply:

* Uniform integral (including bool) types and enum types can be used as non-type template parameters. Unbound types are treated as uniform.
  For example:

  ::

      template <int N> int foo(int a) { // N is uniform int
        return a * N;
      }

      int bar() {
        return foo<2>(3); // returns 6
      }

      enum AB { A = 1, B = 2 };
      template <AB ab> int baz(int a) {
        return a * ab;
      }

      int qux() {
        return baz<B>(3); // returns 6
      }

* Varying types are not allowed.
* Integral constants, enumeration constants, constexpr expressions, and template parameters (in the context of
  the nested templates) can be used as non-type template arguments.
* Partial specialization of function templates with non-type template parameters is not allowed.


You can use limited number of function specifiers with function templates:

* The keywords ``export``, ``task``, ``typedef``, ``extern "C"`` and ``extern "SYCL"``
  are not allowed.
* Calling conventions such as ``__vectorcall`` and ``__regcall`` must be used in conjunction
  with ``extern "C"`` or ``extern "SYCL"``, so they are not allowed as well.
* Performance hints like ``inline`` and ``noinline`` are allowed. Primary template, template
  specializations and explicit instantiations may have different ``inline`` hints.
* Storage types ``extern`` and ``static`` are allowed. Template specializations and explicit
  instantiations must share the same storage type as the primary template.
  If not specified, the storage type will be inherited from the primary template.
* ``unmasked`` specifier is allowed. Template specializations and explicit instantiations
  must maintain consistency with the primary template regarding the ``unmasked`` specifier.
  You cannot specify ``unmasked`` for a template specialization if it was not previously
  specified for the primary template. If unspecified, it will be inherited from the
  primary template.

The ISPC Standard Library
=========================

``ispc`` has a standard library that is automatically available when
compiling ``ispc`` programs. (To disable the standard library, pass the
``--nostdlib`` command-line flag to the compiler.)
For a complete list of functions available in the standard library, consult the
`stdlib.isph`_ header file. This file serves as the definitive reference for all
the function declarations provided by the standard library.

.. _stdlib.isph: https://github.com/ispc/ispc/tree/main/stdlib/include/stdlib.isph

Basic Operations On Data
------------------------

Logical and Selection Operations
--------------------------------

Recall from `Expressions`_ that ``ispc`` short-circuits the evaluation of
logical and selection operators: given an expression like ``(index < count
&& array[index] == 0)``, then ``array[index] == 0`` is only evaluated if
``index < count`` is true.  This property is useful for writing expressions
like the preceding one, where the second expression may not be safe to
evaluate in some cases.

This short-circuiting can impose overhead in the generated code; additional
operations are required to test the first value and to conditionally jump
over the code that evaluates the second value.  The ``ispc`` compiler does
try to mitigate this cost by detecting cases where it is both safe and
inexpensive to evaluate both expressions, and skips short-circuiting in the
generated code in this case (without there being any programmer-visible
change in program behavior.)

For cases where the compiler can't detect this case but the programmer
wants to avoid short-circuiting behavior, the standard library provides a
few helper functions.  First, ``and()`` and ``or()`` provide
non-short-circuiting logical AND and OR operations.

::

    bool and(bool a, bool b)
    bool or(bool a, bool b)
    uniform bool and(uniform bool a, uniform bool b)
    uniform bool or(uniform bool a, uniform bool b)

And there are three variants of ``select()`` that select between two values
based on a boolean condition.  If condition ``cond`` is true, ``t`` is selected,
otherwise ``f``. These are the variants of ``select()`` for the ``int8`` type:

::

    int8 select(bool cond, int8 t, int8 f)
    int8 select(uniform bool cond, int8 t, int8 f)
    uniform int8 select(uniform bool cond, uniform int8 t, uniform int8 f)

There are also variants for ``int16``, ``int32``, ``int64``, ``uint8``,
``uint16``, ``uint32``, ``uint64``, ``float``, ``float16`` and ``double`` types.
Uniform short vector types are also supported with the basic types listed above:

::

    template <typename T, uint N>
    uniform T<N> select(uniform bool cond, uniform T<N> t, uniform T<N> f)

    template <typename T, uint N>
    uniform T<N> select(uniform bool<N> cond, uniform T<N> t, uniform T<N> f)

Bit Operations
--------------

The various variants of ``popcnt()`` return the population count--the
number of bits set in the given value.

::

    uniform int popcnt(uniform int v)
    int popcnt(int v)
    uniform int popcnt(bool v)


A few functions determine how many leading bits in the given value are zero
and how many of the trailing bits are zero; there are also ``unsigned``
variants of these functions and variants that take ``int64`` and ``unsigned
int64`` types.

::

    int32 count_leading_zeros(int32 v)
    uniform int32 count_leading_zeros(uniform int32 v)
    int32 count_trailing_zeros(int32 v)
    uniform int32 count_trailing_zeros(uniform int32 v)

The ``pdep32()``, ``pdep64()``, ``pext32()``, and ``pext64()`` functions
perform parallel bit deposit and parallel bit extract operations on 32-bit and
64-bit unsigned values.

::

    uniform uint32 pdep32(uniform uint32 value, uniform uint32 mask)
    uint32 pdep32(uint32 value, uint32 mask)
    uniform uint64 pdep64(uniform uint64 value, uniform uint64 mask)
    uint64 pdep64(uint64 value, uint64 mask)
    uniform uint32 pext32(uniform uint32 value, uniform uint32 mask)
    uint32 pext32(uint32 value, uint32 mask)
    uniform uint64 pext64(uniform uint64 value, uniform uint64 mask)
    uint64 pext64(uint64 value, uint64 mask)

``pdep`` deposits the low bits of ``value`` into the positions of the set bits
of ``mask``, from the least significant to the most significant bit; all other
bits of the result are zero. ``pext`` gathers the bits of ``value`` at the
positions of the set bits of ``mask``, in the same order, into the low bits of
the result; all remaining bits of the result are zero. For example,
``pdep32(5, 0x52)`` is ``0x42``, and ``pext32(0x42, 0x52)`` is ``5``. A zero
mask returns zero, and a mask with all bits set returns ``value``. The bit
mask is separate from the execution mask: the varying versions operate
independently on each active program instance.

The width in the function name determines the operand type. Arguments of other
integer types are converted to it with the usual conversion rules: for
example, a negative ``int32`` passed to ``pdep64()`` is sign-extended, while an
``uint64`` passed to ``pdep32()`` is truncated to its low 32 bits.

These functions are useful, for instance, for computing Morton codes that
interleave the bits of coordinates:

::

    uint32 morton2d(uint32 x, uint32 y) {
        return pdep32(x, 0x55555555) | pdep32(y, 0xAAAAAAAA);
    }
    uint32 morton2d_x(uint32 code) { return pext32(code, 0x55555555); }
    uint32 morton2d_y(uint32 code) { return pext32(code, 0xAAAAAAAA); }

Sometimes it's useful to convert a ``bool`` value to an integer using sign
extension so that the integer's bits are all on if the ``bool`` has the
value ``true`` (rather than just having the value one).  The
``sign_extend()`` functions provide this functionality:

::

    int sign_extend(bool value)
    uniform int sign_extend(uniform bool value)

It is also possible to convert a ``bool`` varying value to an integer using
the ``packmask`` function.

::

    uniform int packmask(bool value)

The ``intbits()``, ``float16bits()``, ``floatbits()`` and ``doublebits()``
functions can be used to implement low-level floating-point bit twiddling.
For example, ``intbits()`` returns an ``unsigned int`` that is a bit-for-bit
copy of the given ``float`` value.  (Note: it is **not** the same as ``(int)a``,
but corresponds to something like ``*((int *)&a)`` in C.

::

    float16 float16bits(unsigned int16 a);
    uniform float16 float16bits(uniform unsigned int16 a);
    float floatbits(unsigned int a);
    uniform float floatbits(uniform unsigned int a);
    double doublebits(unsigned int64 a);
    uniform double doublebits(uniform unsigned int64 a);
    unsigned int16 intbits(float16 a);
    uniform unsigned int16 intbits(uniform float16 a);
    unsigned int intbits(float a);
    uniform unsigned int intbits(uniform float a);
    unsigned int64 intbits(double a);
    uniform unsigned int64 intbits(uniform double a);


The ``intbits()``, ``float16bits()``, ``floatbits()`` and ``doublebits()``
functions have no cost at runtime; they just let the compiler know how to
interpret the bits of the given value.  They make it possible to efficiently
write functions that take advantage of the low-level bit representation of
floating-point values.

For example, the ``abs()`` function in the standard library is implemented
as follows:

::

    float abs(float a) {
        unsigned int i = intbits(a);
        i &= 0x7fffffff;
        return floatbits(i);
    }

This code directly clears the high order bit to ensure that the given
floating-point value is positive.  This compiles down to a single ``andps``
instruction when used with an Intel® SSE target, for example.



Math Functions
--------------

The math functions in the standard library provide a relatively standard
range of mathematical functionality.

A number of different implementations of the transcendental math functions
are available; the math library to use can be selected with the
``--math-lib=`` command line argument.  The following values can be provided
for this argument.

* ``default``: ``ispc``'s default built-in math functions.  These have
  reasonably high precision. (e.g. ``sin`` has a maximum absolute error of
  approximately 1.45e-6 over the range -10pi to 10pi.)
* ``fast``: more efficient but lower accuracy versions of the default ``ispc``
  implementations.
* ``svml``: use Intel "Short Vector Math Library".  This is a proprietary
  library shipped as part of Intel® oneAPI DPC++/C++ Compiler (``icx``/``icpx``)
  and Intel® oneAPI C++ Compiler Classic (``icc``/``icpc``).  Use either of
  them to link your final executable so that the appropriate libraries
  are linked.
* ``system``: use the system's math library.  On many systems, these
  functions are more accurate than both of ``ispc``'s implementations.
  Using these functions may be quite
  inefficient; the system math functions only compute one result at a time
  (i.e. they aren't vectorized), so ``ispc`` has to call them once per
  active program instance.  (This is not the case for the other three
  options.)

Basic Math Functions
--------------------

In addition to an absolute value call, ``abs()``, ``signbits()`` extracts
the sign bit of the given value, returning ``0x80000000`` if the sign bit
is on (i.e. the value is negative) and zero if it is off.

::

    float16 abs(float16 a)
    float abs(float a)
    double abs(double a)
    int8 abs(int8 a)
    int16 abs(int16 a)
    int abs(int a)
    int64 abs(int64 a)

    uniform float16 abs(uniform float16 a)
    uniform float abs(uniform float a)
    uniform double abs(uniform double a)
    uniform int8 abs(uniform int8 a)
    uniform int16 abs(uniform int16 a)
    uniform int abs(uniform int a)
    uniform int64 abs(uniform int64 a)

::

    unsigned int16 signbits(float16 x)
    unsigned int signbits(float x)
    unsigned int64 signbits(double x)

    uniform unsigned int16 signbits(uniform float16 x)
    uniform unsigned int signbits(uniform float x)
    uniform unsigned int64 signbits(uniform double x)

The ``abs`` functions also support short vector types with the basic types
listed above.

::

    template <typename T, uint N> T<N> abs(T<N> a)

The standard library provides four rounding functions: ``round``, ``floor``,
``ceil`` and ``trunc`` for ``float16``, ``float`` and ``double`` data types. On
machines that support Intel®SSE or Intel® AVX, these functions all map to a
single instruction, specifically a variant of the ``roundss`` and ``roundps``
instructions. This offers enhanced performance, despite a minor semantic
difference in the ``round`` function when compared to the ``C`` math library
``round`` function. It computes the nearest integer value, rounding halfway
cases to nearest even integer, i.e., corresponds to the ``C`` math library
``roundeven`` function. These function operate regardless of the current
rounding mode and do not signal precision exceptions.

::

    float16 round(float16 x)
    float round(float x)
    double round(double x)
    float16 floor(float16 x)
    float floor(float x)
    double floor(double x)
    float16 ceil(float16 x)
    float ceil(float x)
    double ceil(double x)
    float16 trunc(float16 x)
    float trunc(float x)
    double trunc(double x)

    uniform float16 round(uniform float16 x)
    uniform float round(uniform float x)
    uniform double round(uniform double x)
    uniform float16 floor(uniform float16 x)
    uniform float floor(uniform float x)
    uniform double floor(uniform double x)
    uniform float16 ceil(uniform float16 x)
    uniform float ceil(uniform float x)
    uniform double ceil(uniform double x)
    uniform float16 trunc(uniform float16 x)
    uniform float trunc(uniform float x)
    uniform double trunc(uniform double x)

These functions also support short vector types with the basic types listed
above.

::

    template <typename T, uint N> T<N> round(T<N> a)
    template <typename T, uint N> T<N> floor(T<N> a)
    template <typename T, uint N> T<N> ceil(T<N> a)
    template <typename T, uint N> T<N> trunc(T<N> a)

``rcp()`` computes an approximation to ``1/v``.  The precision is dependent of
the target CPU architecture. Input/output denormalized numbers may be flushed to
zeros. For regular numbers, the relative error is usually a few ULPs (unit of
least precision). Newton-Raphson iterations can be performed to reach such a
precision.

::

    float16 rcp(float16 v)
    uniform float16 rcp(uniform float16 v)
    float rcp(float v)
    uniform float rcp(uniform float v)
    double rcp(double v)
    uniform double rcp(uniform double v)

ISPC also provides a version of ``rcp()`` with less precision which doesn't
use Newton-Raphson.

::

    float rcp_fast(float v)
    uniform float rcp_fast(uniform float v)
    double rcp_fast(double v)
    uniform double rcp_fast(uniform double v)

``rcp()`` and ``rcp_fast()`` functions also support short vector types with the
basic types listed above.

::

    template <typename T, uint N> T<N> rcp(T<N> a)
    template <typename T, uint N> T<N> rcp_fast(T<N> a)

The ``fmod()`` functions compute the floating-point remainder of the division
operation x/y. It's semantics is equivalent to C/C++ lib functions.

::

    float16 fmod(float16 x, float16 y)
    uniform float16 fmod(uniform float16 x, uniform float16 y)
    float fmod(float x, float y)
    uniform float fmod(uniform float x, uniform float y)
    double fmod(double x, double y)
    uniform double fmod(uniform double x, uniform double y)

``fmod()`` also support short vector types with the basic types listed above.

::

    template <typename T, uint N> T<N> fmod(T<N> x, T<N> y)

A standard set of minimum and maximum functions is available for all ispc
standard types.  These functions also map to corresponding intrinsic functions.

::

    float16 min(float16 a, float16 b);
    float min(float a, float b)
    double min(double a, double b);
    unsigned int8 min(unsigned int8 a, unsigned int8 b);
    int8 min(int8 a, int8 b);
    unsigned int16 min(unsigned int16 a, unsigned int16 b);
    int16 min(int16 a, int16 b);
    unsigned int min(unsigned int a, unsigned int b);
    int min(int a, int b);
    unsigned int64 min(unsigned int64 a, unsigned int64 b);
    int64 min(int64 a, int64 b);

    uniform float16 min(uniform float16 a, uniform float16 b);
    uniform float min(uniform float a, uniform float b)
    uniform double min(uniform double a, uniform double b);
    uniform unsigned int8 min(uniform unsigned int8 a, uniform unsigned int8 b);
    uniform int8 min(uniform int8 a, uniform int8 b);
    uniform unsigned int16 min(uniform unsigned int16 a, uniform unsigned int16 b);
    uniform int16 min(uniform int16 a, uniform int16 b);
    uniform unsigned int min(uniform unsigned int a, uniform unsigned int b);
    uniform int min(uniform int a, uniform int b);
    uniform unsigned int64 min(uniform unsigned int64 a, uniform unsigned int64 b);
    uniform int64 min(uniform int64 a, uniform int64 b);

::

    float16 max(float16 a, float16 b);
    float max(float a, float b)
    double max(double a, double b);
    unsigned int8 max(unsigned int8 a, unsigned int8 b);
    int8 max(int8 a, int8 b);
    unsigned int16 max(unsigned int16 a, unsigned int16 b);
    int16 max(int16 a, int16 b);
    unsigned int max(unsigned int a, unsigned int b);
    int max(int a, int b);
    unsigned int64 max(unsigned int64 a, unsigned int64 b);
    int64 max(int64 a, int64 b);

    uniform float16 max(uniform float16 a, uniform float16 b);
    uniform float max(uniform float a, uniform float b)
    uniform double max(uniform double a, uniform double b);
    uniform unsigned int8 max(uniform unsigned int8 a, uniform unsigned int8 b);
    uniform int8 max(uniform int8 a, uniform int8 b);
    uniform unsigned int16 max(uniform unsigned int16 a, uniform unsigned int16 b);
    uniform int16 max(uniform int16 a, uniform int16 b);
    uniform unsigned int max(uniform unsigned int a, uniform unsigned int b);
    uniform int max(uniform int a, uniform int b);
    uniform unsigned int64 max(uniform unsigned int64 a, uniform unsigned int64 b);
    uniform int64 max(uniform int64 a, uniform int64 b);

The maximum and minimum functions also support short vector types with the
basic types listed above.

::

    template <typename T, uint N> T<N> min(T<N> a, T<N> b)
    template <typename T, uint N> T<N> max(T<N> a, T<N> b)

The ``clamp()`` functions clamp the provided value to the given range.
(Their implementations are based on ``min()`` and ``max()`` and are thus
quite efficient.)

::

    float16 clamp(float16 v, float16 low, float16 high)
    float clamp(float v, float low, float high)
    double clamp(double v, double low, double high)
    unsigned int8 clamp(unsigned int8 v, unsigned int8 low, unsigned int8 high)
    int8 clamp(int8 v, int8 low, int8 high)
    unsigned int16 clamp(unsigned int16 v, unsigned int16 low, unsigned int16 high)
    int16 clamp(int16 v, int16 low, int16 high)
    unsigned int clamp(unsigned int v, unsigned int low, unsigned int high)
    int clamp(int v, int low, int high)
    unsigned int64 clamp(unsigned int64 v, unsigned int64 low, unsigned int64 high)
    int64 clamp(int64 v, int64 low, int64 high)

    uniform float16 clamp(uniform float16 v, uniform float16 low, uniform float16 high)
    uniform float clamp(uniform float v, uniform float low, uniform float high)
    uniform double clamp(uniform double v, uniform double low, uniform double high)
    uniform unsigned int8 clamp(uniform unsigned int8 v, uniform unsigned int8 low,
                                uniform unsigned int8 high)
    uniform int8 clamp(uniform int8 v, uniform int8 low, uniform int8 high)
    uniform unsigned int16 clamp(uniform unsigned int16 v, uniform unsigned int16 low,
                                 uniform unsigned int16 high)
    uniform int16 clamp(uniform int16 v, uniform int16 low, uniform int16 high)
    uniform unsigned int clamp(uniform unsigned int v, uniform unsigned int low,
                               uniform unsigned int high)
    uniform int clamp(uniform int v, uniform int low, uniform int high)
    uniform unsigned int64 clamp(uniform unsigned int64 v, uniform unsigned int64 low,
                                 uniform unsigned int64 high)
    uniform int64 clamp(uniform int64 v, uniform int64 low, uniform int64 high)

``clamp()`` also supports short vector types with the basic types listed above.

::

    template <typename T, uint N> T<N> clamp(T<N> v, T<N> low, T<N> high)

The ``isnan()`` functions test whether the given value is a floating-point
"not a number" value:

::

    bool isnan(float16 v)
    uniform bool isnan(uniform float16 v)
    bool isnan(float v)
    uniform bool isnan(uniform float v)
    bool isnan(double v)
    uniform bool isnan(uniform double v)

``isnan()`` also supports short vector types with the basic types listed above.

::

    template <typename T, uint N> uniform bool<N> isnan(uniform T<N> v)
    template <typename T, uint N> varying bool<N> isnan(varying T<N> v)

The ``isinf()`` and ``isfinite()`` functions test whether the given value is
a floating-point infinity (please note that a "not a number" value is neither
considered finite nor infinite):

::

    bool isinf(float16 v)
    uniform bool isinf(uniform float16 v)
    bool isinf(float v)
    uniform bool isinf(uniform float v)
    bool isinf(double v)
    uniform bool isinf(uniform double v)

::

    bool isfinite(float16 v)
    uniform bool isfinite(uniform float16 v)
    bool isfinite(float v)
    uniform bool isfinite(uniform float v)
    bool isfinite(double v)
    uniform bool isfinite(uniform double v)

The ``isinf()`` and ``isfinite()`` functions also support short vector types
with the basic types listed above.

::

    template <typename T, uint N> uniform bool<N> isinf(uniform T<N> v)
    template <typename T, uint N> varying bool<N> isinf(varying T<N> v)
    template <typename T, uint N> uniform bool<N> isfinite(uniform T<N> v)
    template <typename T, uint N> varying bool<N> isfinite(varying T<N> v)


A number of functions are also available for performing operations on 8- and
16-bit quantities; these map to specialized instructions that perform these
operations on targets that support them.  ``avg_up()`` computes the average
of the two values, rounding up if their average is halfway between two
integers (i.e., it computes ``(a+b+1)/2``).

::

   int8 avg_up(int8 a, int8 b)
   unsigned int8 avg_up(unsigned int8 a, unsigned int8 b)
   int16 avg_up(int16 a, int16 b)
   unsigned int16 avg_up(unsigned int16 a, unsigned int16 b)


``avg_down()`` computes the average of the two values, rounding down (i.e.,
it computes ``(a+b)/2``).

::

   int8 avg_down(int8 a, int8 b)
   unsigned int8 avg_down(unsigned int8 a, unsigned int8 b)
   int16 avg_down(int16 a, int16 b)
   unsigned int16 avg_down(unsigned int16 a, unsigned int16 b)


Transcendental Functions
------------------------

The square root of a given value can be computed with ``sqrt()``, which
maps to hardware square root intrinsics when available.  An approximate
reciprocal square root, ``1/sqrt(v)`` is computed by ``rsqrt()``.  Like
``rcp()``, the error from this call is different on different
architectures.

::

    float16 sqrt(float16 v)
    uniform float16 sqrt(uniform float16 v)
    float sqrt(float v)
    uniform float sqrt(uniform float v)
    double sqrt(double v)
    uniform double sqrt(uniform double v)

::

    float16 rsqrt(float16 v)
    uniform float16 rsqrt(uniform float16 v)
    float rsqrt(float v)
    uniform float rsqrt(uniform float v)
    double rsqrt(double v)
    uniform double rsqrt(uniform double v)

``sqrt()`` and ``rsqrt()`` also supports short vector types with the basic
types listed above:

::

    template <typename T, uint N> T<N> sqrt(T<N> a)
    template <typename T, uint N> T<N> rsqrt(T<N> a)

ISPC also provides a version of ``rsqrt()`` with less precision which doesn't
use Newton-Raphson.

::

    float rsqrt_fast(float v)
    uniform float rsqrt_fast(uniform float v)
    double rsqrt_fast(double v)
    uniform double rsqrt_fast(uniform double v)

``rsqrt_fast()`` also supports short vector types with the basic types listed
above:

::

    template <typename T, uint N> T<N> rsqrt_fast(T<N> v)

``ispc`` provides a standard variety of calls for trigonometric functions:

::

    float16 sin(float16 x)
    uniform float16 sin(uniform float16 x)
    float sin(float x)
    uniform float sin(uniform float x)
    double sin(double x)
    uniform double sin(uniform double x)

::

    float16 cos(float16 x)
    uniform float16 cos(uniform float16 x)
    float cos(float x)
    uniform float cos(uniform float x)
    double cos(double x)
    uniform double cos(uniform double x)

::

    float16 tan(float16 x)
    uniform float16 tan(uniform float16 x)
    float tan(float x)
    uniform float tan(uniform float x)
    double tan(double x)
    uniform double tan(uniform double x)

These functions also supports short vector types with the basic types listed
above:

::

    template <typename T, uint N> T<N> sin(T<N> a)
    template <typename T, uint N> T<N> cos(T<N> a)
    template <typename T, uint N> T<N> tan(T<N> a)

The corresponding inverse functions are also available:

::

    float16 asin(float16 x)
    uniform float16 asin(uniform float16 x)
    float asin(float x)
    uniform float asin(uniform float x)
    double asin(const double x)
    uniform double asin(uniform double x)

::

    float16 acos(float16 x)
    uniform float16 acos(uniform float16 x)
    float acos(float x)
    uniform float acos(uniform float x)
    double acos(const double x)
    uniform double acos(const uniform double x)

::

    float16 atan(float16 x)
    uniform float16 atan(uniform float16 x)
    float atan(float x)
    uniform float atan(uniform float x)
    double atan(double x)
    uniform double atan(uniform double x)

::

    float16 atan2(float16 y, float16 x)
    uniform float16 atan2(uniform float16 y, uniform float16 x)
    float atan2(float y, float x)
    uniform float atan2(uniform float y, uniform float x)
    double atan2(double y, double x)
    uniform double atan2(uniform double y, uniform double x)

The inverse functions also support short vector types with the basic types
listed above:

::

  template <typename T, uint N> T<N> asin(T<N> a)
  template <typename T, uint N> T<N> acos(T<N> a)
  template <typename T, uint N> T<N> atan(T<N> a)
  template <typename T, uint N> T<N> atan2(T<N> a, T<N> b)

If both sine and cosine are needed, then the ``sincos()`` call computes
both more efficiently than two calls to the respective individual
functions:

::

    void sincos(float16 x, varying float16 * uniform s, varying float16 * uniform c)
    void sincos(uniform float16 x, uniform float16 * uniform s,
                uniform float16 * uniform c)
    void sincos(float x, varying float * uniform s, varying float * uniform c)
    void sincos(uniform float x, uniform float * uniform s,
                uniform float * uniform c)
    void sincos(double x, varying double * uniform s, varying double * uniform c)
    void sincos(uniform double x, uniform double * uniform s,
                uniform double * uniform c)


``ispc`` provides a standard variety of calls for hyperbolic functions:

::

    float16 sinh(float16 x)
    uniform float16 sinh(uniform float16 x)
    float sinh(float x)
    uniform float sinh(uniform float x)
    double sinh(double x)
    uniform double sinh(uniform double x)

::

    float16 cosh(float16 x)
    uniform float16 cosh(uniform float16 x)
    float cosh(float x)
    uniform float cosh(uniform float x)
    double cosh(double x)
    uniform double cosh(uniform double x)

::

    float16 tanh(float16 x)
    uniform float16 tanh(uniform float16 x)
    float tanh(float x)
    uniform float tanh(uniform float x)
    double tanh(double x)
    uniform double tanh(uniform double x)

The hyperbolic functions also support short vector types with the basic types
listed above:

::

  template <typename T, uint N> T<N> sinh(T<N> a)
  template <typename T, uint N> T<N> cosh(T<N> a)
  template <typename T, uint N> T<N> tanh(T<N> a)


The usual exponential and logarithmic functions are provided. The functions 
``expm1`` and ``log1p`` are designed to compute ``exp(x)-1`` and ``log(1+x)``
respectively, ensuring precision where standard implementations may suffer from
catastrophic cancellation.

::

    float16 exp(float16 x)
    uniform float16 exp(uniform float16 x)
    float exp(float x)
    uniform float exp(uniform float x)
    double exp(double x)
    uniform double exp(uniform double x)

::

    float16 expm1(float16 x)
    uniform float16 expm1(uniform float16 x)
    float expm1(float x)
    uniform float expm1(uniform float x)
    double expm1(double x)
    uniform double expm1(uniform double x)

::

    float16 log(float16 x)
    uniform float16 log(uniform float16 x)
    float log(float x)
    uniform float log(uniform float x)
    double log(double x)
    uniform double log(uniform double x)

::

    float16 log1p(float16 x)
    uniform float16 log1p(uniform float16 x)
    float log1p(float x)
    uniform float log1p(uniform float x)
    double log1p(double x)
    uniform double log1p(uniform double x)

::

    float16 pow(float16 a, float16 b)
    uniform float16 pow(uniform float16 a, uniform float16 b)
    float pow(float a, float b)
    uniform float pow(uniform float a, uniform float b)
    double pow(double a, double b)
    uniform double pow(uniform double a, uniform double b)

These functions also support short vector types with the basic types listed
above:

::

    template <typename T, uint N> T<N> exp(T<N> a)
    template <typename T, uint N> T<N> expm1(T<N> a)
    template <typename T, uint N> T<N> log(T<N> a)
    template <typename T, uint N> T<N> log1p(T<N> a)
    template <typename T, uint N> T<N> pow(T<N> a, T<N> b)

The cube root function ``cbrt`` is provided for ``float``, ``double`` types and
for short vector of these types:

::

    float cbrt(float x)
    uniform float cbrt(uniform float x)
    double cbrt(double x)
    uniform double cbrt(uniform double x)
    template <typename T, uint N> T<N> cbrt(T<N> a)

The Gauss error function ``erf`` is available:

::

    float16 erf(float16 x)
    uniform float16 erf(uniform float16 x)
    float erf(float x)
    uniform float erf(uniform float x)
    double erf(double x)
    uniform double erf(uniform double x)
    template <typename T, uint N> T<N> erf(T<N> a)

The complementary error function ``erfc`` is also provided:

::

    float16 erfc(float16 x)
    uniform float16 erfc(uniform float16 x)
    float erfc(float x)
    uniform float erfc(uniform float x)
    double erfc(double x)
    uniform double erfc(uniform double x)
    template <typename T, uint N> T<N> erfc(T<N> a)

A few functions that end up doing low-level manipulation of the
floating-point representation in memory are available.  As in the standard
math library, ``ldexp()`` multiplies the value ``x`` by 2^n, and
``frexp()`` directly returns the normalized mantissa and returns the
normalized exponent as a power of two in the ``pw2`` parameter.

::

    float16 ldexp(float16 x, int n)
    uniform float16 ldexp(uniform float16 x, uniform int n)
    float ldexp(float x, int n)
    uniform float ldexp(uniform float x, uniform int n)
    double ldexp(double x, int n)
    uniform double ldexp(uniform double x, uniform int n)

::

    float16 frexp(float16 x, varying int *uniform pw2)
    uniform float16 frexp(uniform float16 x, uniform int *uniform pw2)
    float frexp(float x, varying int *uniform pw2)
    uniform float frexp(uniform float x, uniform int *uniform pw2)
    double frexp(double x, varying int *uniform pw2)
    uniform double frexp(uniform double x, uniform int *uniform pw2)


Saturating Arithmetic
---------------------
A saturation (no overflow possible) addition, subtraction, multiplication and
division of all integer types are provided by the ``ispc`` standard library.

::

     int8 saturating_add(uniform int8 a, uniform int8 b)
     int8 saturating_add(varying int8 a, varying int8 b)
     unsigned int8 saturating_add(uniform unsigned int8 a, uniform unsigned int8 b)
     unsigned int8 saturating_add(varying unsigned int8 a, varying unsigned int8 b)

     int8 saturating_sub(uniform int8 a, uniform int8 b)
     int8 saturating_sub(varying int8 a, varying int8 b)
     unsigned int8 saturating_sub(uniform unsigned int8 a, uniform unsigned int8 b)
     unsigned int8 saturating_sub(varying unsigned int8 a, varying unsigned int8 b)

     int8 saturating_mul(uniform int8 a, uniform int8 b)
     int8 saturating_mul(varying int8 a, varying int8 b)
     unsigned int8 saturating_mul(uniform unsigned int8 a, uniform unsigned int8 b)
     unsigned int8 saturating_mul(varying unsigned int8 a, varying unsigned int8 b)

     int8 saturating_div(uniform int8 a, uniform int8 b)
     int8 saturating_div(varying int8 a, varying int8 b)
     unsigned int8 saturating_div(uniform unsigned int8 a, uniform unsigned int8 b)
     unsigned int8 saturating_div(varying unsigned int8 a,varying unsigned int8 b)


In addition to the ``int8`` variants of saturating arithmetic functions listed
above, there are versions that supports ``int16``, ``int32`` and ``int64``
values as well.


Dot product
-----------

ISPC supports dot product operations for both unsigned and signed int8 and int16 data types,
utilizing the AVX-VNNI, AVX512-VNNI, AVX10.2 and Arm dot product instruction sets. The ISPC targets
that include native dot product instruction support are ``avx2vnni-i32x*``, ``avx512icl-x*``,
``avx512spr-x*`` and newer targets on x86, as well as the ``neon-*`` targets on ARM when the CPU
they are compiled for has the dot product extension. That is the CPU given with ``--cpu``, or the
default CPU when ``--cpu`` is not given. The choice is made at compile time, so the native
instructions are used only if the selected target or CPU has them.

Not all combinations of signed and unsigned data types are supported natively on these targets.
AVX-VNNI and AVX512-VNNI provide the mixed-sign int8 forms and the signed int16 forms, and the
AVX10.2 targets provide all of them. On ARM, the dot product extension provides the plain
signed/signed and unsigned/unsigned int8 forms, and the I8MM extension adds the plain mixed-sign
int8 form.

If the selected target or platform lacks native dot product support, these operations are emulated.

These dot product operations are specifically designed to operate on *packed* input vectors,
necessitating proper packing or casting of input vectors by the programmer before use. For example:

::

    uniform uint8 a[4] = {1, 2, 3, 4};
    uniform int8 b[4] = {4, 3, 2, 1};
    int accumulator = 1;
    int result = dot4add_u8i8packed(*((uniform uint*)&a[0]), *((uniform uint*)&b[0]), accumulator);


For 8-bit Integer Vectors:

The functions below multiply groups of four unsigned 8-bit integers packed in ``a`` with corresponding
four signed 8-bit integers packed in ``b``, resulting in four intermediate signed 16-bit values.
The sum of these values, in combination with the ``acc`` accumulator, is then returned as the final result.

::

    varying int32 dot4add_u8i8packed(varying uint32 a, varying uint32 b,
                                     varying int32 acc)
    varying int32 dot4add_u8i8packed_sat(varying uint32 a, varying uint32 b,
                                         varying int32 acc) // saturate the result

The functions below multiply groups of four unsigned 8-bit integers packed in ``a`` with corresponding
four unsigned 8-bit integers packed in ``b``, resulting in four intermediate unsigned 16-bit values.
The sum of these values, in combination with the ``acc`` accumulator, is then returned as the final result.

::

    varying uint32 dot4add_u8u8packed(varying uint32 a, varying uint32 b,
                                     varying uint32 acc)
    varying uint32 dot4add_u8u8packed_sat(varying uint32 a, varying uint32 b,
                                         varying uint32 acc) // saturate the result

The functions below multiply groups of four signed 8-bit integers packed in ``a`` with corresponding
four signed 8-bit integers packed in ``b``, resulting in four intermediate signed 16-bit values.
The sum of these values, in combination with the ``acc`` accumulator, is then returned as the final result.

::

    varying int32 dot4add_i8i8packed(varying uint32 a, varying uint32 b,
                                     varying int32 acc)
    varying int32 dot4add_i8i8packed_sat(varying uint32 a, varying uint32 b,
                                         varying int32 acc) // saturate the result


For 16-bit Integer Vectors:

The functions below multiply groups of two unsigned 16-bit integers packed in ``a`` with corresponding
two signed 16-bit integers packed in ``b``, resulting in two intermediate signed 32-bit values.
The sum of these values, in combination with the ``acc`` accumulator, is then returned as the final result.

::

    varying int32 dot2add_u16i16packed(varying uint32 a, varying uint32 b,
                                      varying int32 acc)
    varying int32 dot2add_u16i16packed_sat(varying uint32 a, varying uint32 b,
                                          varying int32 acc) // saturate the result

The functions below multiply groups of two unsigned 16-bit integers packed in ``a`` with corresponding
two unsigned 16-bit integers packed in ``b``, resulting in two intermediate unsigned 32-bit values.
The sum of these values, in combination with the ``acc`` accumulator, is then returned as the final result.

::

    varying uint32 dot2add_u16u16packed(varying uint32 a, varying uint32 b,
                                       varying uint32 acc)
    varying uint32 dot2add_u16u16packed_sat(varying uint32 a, varying uint32 b,
                                           varying uint32 acc) // saturate the result

The functions below multiply groups of two signed 16-bit integers packed in ``a`` with corresponding
two signed 16-bit integers packed in ``b``, yielding two intermediate signed 32-bit results.
The sum of these results, combined with the ``acc`` accumulator, is then returned as the final result.

::

    varying int32 dot2add_i16i16packed(varying uint32 a, varying uint32 b,
                                    varying int32 acc)
    varying int32 dot2add_i16i16packed_sat(varying uint32 a, varying uint32 b,
                                        varying int32 acc) // saturate the result


Intel AMX (Advanced Matrix Extensions)
--------------------------------------

Intel AMX provides hardware acceleration for matrix operations, particularly
useful for machine learning workloads. ISPC provides access to AMX instructions
through the ``<amx.isph>`` header.

AMX is supported on different targets with varying feature sets:

=============  ========  ========  ========  ========
Target         amx-tile  amx-int8  amx-bf16  amx-fp16
=============  ========  ========  ========  ========
avx512spr      Yes       Yes       Yes       No
avx512gnr      Yes       Yes       Yes       Yes
avx10.2dmr     Yes       Yes       Yes       Yes
=============  ========  ========  ========  ========

Using AMX functions on unsupported targets will result in a compile-time error.

**Important**: The application is responsible for ensuring that the operating
system supports AMX and has granted the process permission to use it before
any AMX function is executed. On Linux (kernel 5.16 or newer), request
permission with ``arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)``; see
``examples/cpu/amx/amx_matmul.cpp`` for an example. Neither explicit target
selection nor the multi-target runtime dispatcher checks this: the dispatcher
selects ``avx512spr``, ``avx512gnr``, and ``avx10.2dmr`` variants based on the
CPU's AMX hardware support only, regardless of whether AMX is enabled in the
operating system. Executing AMX instructions without operating system support
or permission results in a fault.

**Important**: All tile arguments must be compile-time constants in the range 0-7.

Tile Configuration and Control:

::

    #include <amx.isph>

    // Load/store tile configuration (64-byte structure)
    void amx_tile_loadconfig(const uniform int8 *uniform config)
    void amx_tile_storeconfig(uniform int8 *uniform config)

    // Release AMX tile resources
    void amx_tile_release()

    // Zero a tile
    void amx_tile_zero(uniform uint8 tile)

    // Load/store tile data
    void amx_tile_load(uniform uint8 tile, const uniform int8 *uniform data,
                       uniform int64 stride)
    void amx_tile_load_t1(uniform uint8 tile, const uniform int8 *uniform data,
                          uniform int64 stride)  // with cache hint
    void amx_tile_store(uniform uint8 tile, uniform int8 *uniform data,
                        uniform int64 stride)

INT8 Dot Products (requires amx-int8):

::

    // dst += src1 x src2 with various signedness combinations
    void amx_dpbssd(uniform uint8 dst, uniform uint8 src1, uniform uint8 src2)  // signed x signed
    void amx_dpbsud(uniform uint8 dst, uniform uint8 src1, uniform uint8 src2)  // signed x unsigned
    void amx_dpbusd(uniform uint8 dst, uniform uint8 src1, uniform uint8 src2)  // unsigned x signed
    void amx_dpbuud(uniform uint8 dst, uniform uint8 src1, uniform uint8 src2)  // unsigned x unsigned

BF16/FP16 Dot Products:

::

    // BF16 dot product (requires amx-bf16)
    void amx_dpbf16ps(uniform uint8 dst, uniform uint8 src1, uniform uint8 src2)

    // FP16 dot product (requires amx-fp16, avx512gnr or newer)
    void amx_dpfp16ps(uniform uint8 dst, uniform uint8 src1, uniform uint8 src2)


Pseudo-Random Numbers
---------------------

A simple random number generator is provided by the ``ispc`` standard
library.  State for the RNG is maintained in an instance of the
``RNGState`` structure, which is seeded with ``seed_rng()``.

::

    struct RNGState;
    void seed_rng(varying RNGState * uniform state, varying int seed)
    void seed_rng(uniform RNGState * uniform state, uniform int seed)

Note that if the same ``varying`` seed value is used for all of the program
instances (e.g. ``RNGState state; seed_rng(&state, 1);``), then all of the
program instances in the gang will see the same sequence of pseudo-random
numbers.  If this behavior isn't desired, you may want to add the
``programIndex`` value to the provided seed or otherwise ensure that the
seed has a unique value for each program instance.

After the RNG is seeded, the ``random()`` function can be used to get a
pseudo-random ``unsigned int32`` value and the ``frandom()`` function can
be used to get a pseudo-random ``float`` value.

::

    unsigned int32 random(varying RNGState * uniform state)
    float frandom(varying RNGState * uniform state)
    uniform unsigned int32 random(RNGState * uniform state)
    uniform float frandom(uniform RNGState * uniform state)


Random Numbers
--------------

Some recent CPUs (including those based on the Intel® Ivy Bridge
micro-architecture), provide support for generating true random numbers.  A
few standard library functions make this functionality available:

::

    bool rdrand(uniform int32 * uniform ptr)
    bool rdrand(varying int32 * uniform ptr)
    bool rdrand(uniform int32 * varying ptr)

If the processor doesn't have sufficient entropy to generate a random
number, then this function fails and returns ``false``.  Otherwise, if the
processor is successful, the random value is stored in the given pointer
and ``true`` is returned.  Therefore, this function should generally be
used as follows, called repeatedly until it is successful:

::

    int r;
    while (rdrand(&r) == false)
        ; // empty loop body


In addition to the ``int32`` variants of ``rdrand()`` listed above, there
are versions that return ``int16``, ``float``, and ``int64`` values as
well.

Note that when compiling to targets older than ``avx2``, the
``rdrand()`` functions always return ``false``.

Output Functions
----------------

``ispc`` has a simple ``print`` statement for printing values during
program execution.  In the following short ``ispc`` program, there are
three uses of the ``print`` statement:

::

    export void foo(uniform float f[4], uniform int i) {
        float x = f[programIndex];
        print("i = %, x = %\n", i, x);
        if (x < 2) {
            ++x;
            print("added to x = %\n", x);
        }
        print("last print of x = %\n", x);
    }

There are a few things to note.  First, the function is called ``print``,
not ``printf`` (unlike C).  Second, the formatting string passed to this
function only uses a single percent sign to denote where the corresponding
value should be printed.  You don't need to match the types of formatting
operators with the types being passed.  However, you can't currently use
the rich data formatting options that ``printf`` provides (e.g. constructs
like ``%.10f``.).

If this function is called with the array of floats (0,1,2,3) passed in for
the ``f`` parameter and the value ``10`` for the ``i`` parameter, it
generates the following output on a four-wide compilation target:

::

    i = 10, x = [0.000000,1.000000,2.000000,3.000000]
    added to x = [1.000000,2.000000,((2.000000)),((3.000000))]
    last print of x = [1.000000,2.000000,2.000000,3.000000]

When a varying variable is printed, the values for program instances that
aren't currently executing are printed inside double parenthesis,
indicating inactive program instances.  The elements for inactive program
instances may have garbage values, though in some circumstances it can be
useful to see their values.

Assertions
----------

The ``ispc`` standard library includes a mechanism for adding ``assert()``
statements to ``ispc`` program code.  Like ``assert()`` in C, the
``assert()`` function takes a single boolean expression as an argument.  If
the expression evaluates to false at runtime, then a diagnostic error
message printed and the ``abort()`` function is called.

When called with a ``varying`` quantity, an assertion triggers if the
expression evaluates to false for any of the executing program instances
at the point where it is called.  Thus, given code like:

::

    int x = programIndex - 2;  // (-2, -1, 0, ... )
    if (x > 0)
        assert(x > 0);

The ``assert()`` statement will not trigger, since the condition isn't true
for any of the executing program instances at that point.  (If this
``assert()`` statement was outside of this ``if``, then it would of course
trigger.)

To disable all of the assertions in a file that is being compiled (e.g.,
for an optimized release build), use the ``--opt=disable-assertions``
command-line argument.


Compiler Optimization Hints
---------------------------

The ``ispc`` standard library includes a mechanism for adding ``assume()``
statements to ``ispc`` program code. The ``assume()`` function takes a
single uniform boolean expression as an argument. This expression is
assumed to be ``true`` and this information will be used for optimization
when possible.

The condition used in an ``assume()`` statement will not generate code and
does not imply runtime checks. It will be used solely as an optimization hint
if the compiler is able to use this information.

Below are some basic examples of this functionality.

::

    inline uniform int bar1(uniform int a, uniform int b) {
        if (a < b)
            return 2;
        return 5;
    }
    uniform int foo1(uniform int a, uniform int b) {
        assume(a < b);
        return bar1(a, b);
    }

The ``assume()`` hint allows the compiler to resolve ``a < b`` during compile
time in ``bar1()`` and return ``2`` thus removing the additional branch.


::

    inline void bar2(uniform int * uniform a) {
        if (a != NULL) {
            a[2] = 9;
        }
     }
     void foo2(uniform int a[]) {
        assume(a != NULL);
        bar2(a);
     }

The ``assume()`` hint allows the compiler to remove ``a != NULL`` during compile
time in ``bar2()`` thus removing the additional check.

::

    int foo3(uniform int a[], uniform int count) {
        int ret = 0;
        assume(count % programCount == 0);
        foreach (i = 0 ... count) {
            ret += a[i];
        }
        return ret;
    }

The ``assume()`` hint informs the compiler that ``count`` is a multiple of
``programCount`` at compile time. This results in removal of the remainder
loop usually required for ``foreach``.


::

   typedef float<TARGET_WIDTH> AlignedFloat;
   unmasked void foo4(uniform float Result[], const uniform float Source1[], const uniform unsigned int Iterations)
   {
        assume(((uniform uint64)((void*)Source1) & (32 * TARGET_WIDTH)-1) == 0);
        assume(((uniform uint64)((void*)Result) & (32 * TARGET_WIDTH)-1) == 0);
        uniform AlignedFloat S1;
        S1[programIndex] = Source1[programIndex];
        const uniform AlignedFloat R = S1;
        Result[programIndex] = R[programIndex];
   }

The ``assume()`` hint informs the compiler that memory locations used by
loads and stores are aligned. This results in aligned instructions instead
of unaligned instructions.

The ``ispc`` preprocessor ``#pragma unroll`` and ``#pragma nounroll`` directives provide loop unrolling optimization hints to the compiler.
The pragma is placed immediately before a loop statement.
Currently, this functionality is limited to ``foreach`` and uniform ``for`` and ``do-while``.
Varying ``for`` is also supported, but generates sub-optimal code compared to ``foreach`` and outputs a performance warning.

.. list-table:: ``#pragma unroll`` and ``#pragma nounroll`` directives and their functions:

  * - ``#pragma`` name
    - Use
  * - ``#pragma unroll COUNT``
    - Directs the loop unroller to unroll the loop ``COUNT`` times.
      The parameter may optionally be enclosed in parentheses:  ``#pragma unroll (COUNT)``.
  * - ``#pragma unroll``
    - Directs the loop unroller to fully unroll the loop if possible.
  * - ``#pragma nounroll``
    - Directs the loop unroller to not unroll the loop.


Cross-Program Instance Operations
---------------------------------

``ispc`` programs are often used to express independently-executing
programs performing computation on separate data elements (i.e., pure
data-parallelism). However, it's often useful for the
program instances to cooperate in computing results.  The
cross-lane operations described in this section provide primitives for
communication between the running program instances in the gang.

The ``lanemask()`` function returns an integer that encodes which of the
current SPMD program instances are currently executing.  The i'th bit is
set if the i'th program instance lane is currently active.

::

    uniform unsigned int64 lanemask()

To broadcast a value from one program instance to all of the others, a
``broadcast()`` function is available.  It broadcasts the value of the
``value`` parameter for the program instance given by ``index`` to all of
the running program instances.

::

    int8 broadcast(int8 value, uniform int index)
    unsigned int8 broadcast(unsigned int8 value, uniform int index)
    int16 broadcast(int16 value, uniform int index)
    unsigned int16 broadcast(unsigned int16 value, uniform int index)
    int32 broadcast(int32 value, uniform int index)
    unsigned int32 broadcast(unsigned int32 value, uniform int index)
    int64 broadcast(int64 value, uniform int index)
    unsigned int64 broadcast(unsigned int64 value, uniform int index)
    float16 broadcast(float16 value, uniform int index)
    float broadcast(float value, uniform int index)
    double broadcast(double value, uniform int index)

The ``rotate()`` function allows each program instance to find the value of
the given value that their neighbor ``offset`` steps away has.  For
example, on an 8-wide target, if ``value`` has the value (1, 2, 3, 4, 5,
6, 7, 8) across the gang of running program instances, then ``rotate(value,
-1)`` causes the first program instance to get the value 8, the second
program instance to get the value 1, the third 2, and so forth.  The
provided offset value can be positive or negative, and may be greater than
the size of the gang (it is masked to ensure valid offsets).

::

    unsigned int8 rotate(unsigned int8 value, uniform int offset)
    int8 rotate(int8 value, uniform int offset)
    unsigned int16 rotate(unsigned int16 value, uniform int offset)
    int16 rotate(int16 value, uniform int offset)
    unsigned int32 rotate(unsigned int32 value, uniform int offset)
    int32 rotate(int32 value, uniform int offset)
    unsigned int64 rotate(unsigned int64 value, uniform int offset)
    int64 rotate(int64 value, uniform int offset)
    float16 rotate(float16 value, uniform int offset)
    float rotate(float value, uniform int offset)
    double rotate(double value, uniform int offset)


The ``shift()`` function allows each program instance to find the value of
the given value that their neighbor ``offset`` steps away has.  This is similar
to ``rotate()`` with the exception that values are not circularly shifted.
Instead, zeroes are shifted in where appropriate.


::

    int8 shift(int8 value, uniform int offset)
    unsigned int8 shift(unsigned int8 value, uniform int offset)
    int16 shift(int16 value, uniform int offset)
    unsigned int16 shift(unsigned int16 value, uniform int offset)
    int32 shift(int32 value, uniform int offset)
    unsigned int32 shift(unsigned int32 value, uniform int offset)
    int64 shift(int64 value, uniform int offset)
    unsigned int64 shift(unsigned int64 value, uniform int offset)
    float16 shift(float16 value, uniform int offset)
    float shift(float value, uniform int offset)
    double shift(double value, uniform int offset)


Finally, the ``shuffle()`` functions allow two variants of fully general
shuffling of values among the program instances.  For the first version,
each program instance's value of permutation gives the program instance
from which to get the value of ``value``.  The provided values for
``permutation`` must all be between 0 and the gang size.

::

    int8 shuffle(int8 value, int permutation)
    unsigned int8 shuffle(unsigned int8 value, int permutation)
    int16 shuffle(int16 value, int permutation)
    unsigned int16 shuffle(unsigned int16 value, int permutation)
    int32 shuffle(int32 value, int permutation)
    unsigned int32 shuffle(unsigned int32 value, int permutation)
    int64 shuffle(int64 value, int permutation)
    unsigned int64 shuffle(unsigned int64 value, int permutation)
    float16 shuffle(float16 value, int permutation)
    float shuffle(float value, int permutation)
    double shuffle(double value, int permutation)


The second variant of ``shuffle()`` permutes over the extended vector that
is the concatenation of the two provided values.  In other words, a value
of 0 in an element of ``permutation`` corresponds to the first element of
``value0``, the value of two times the gang size, minus one corresponds to
the last element of ``value1``, etc.)

::

    int8 shuffle(int8 value0, int8 value1, int permutation)
    unsigned int8 shuffle(unsigned int8 value0, unsigned int8 value1, int permutation)
    int16 shuffle(int16 value0, int16 value1, int permutation)
    unsigned int16 shuffle(unsigned int16 value0, unsigned int16 value1, int permutation)
    int32 shuffle(int32 value0, int32 value1, int permutation)
    unsigned int32 shuffle(unsigned int32 value0, unsigned int32 value1, int permutation)
    int64 shuffle(int64 value0, int64 value1, int permutation)
    unsigned int64 shuffle(unsigned int64 value0, unsigned int64 value1, int permutation)
    float16 shuffle(float16 value0, float16 value1, int permutation)
    float shuffle(float value0, float value1, int permutation)
    double shuffle(double value0, double value1, int permutation)

Finally, there are primitive operations that extract and set values in the
SIMD lanes.  You can implement all of the broadcast, rotate, shift, and shuffle
operations described above in this section from these routines, though in
general, not as efficiently.  These routines are useful for implementing
other reductions and cross-lane communication that isn't included in the
above, though.  Given a ``varying`` value, ``extract()`` returns the i'th
element of it as a single ``uniform`` value.

::

    uniform bool extract(bool x, uniform int i)
    uniform int8 extract(int8 x, uniform int i)
    uniform unsigned int8 extract(unsigned int8 x, uniform int i)
    uniform int16 extract(int16 x, uniform int i)
    uniform unsigned int16 extract(unsigned int16 x, uniform int i)
    uniform int32 extract(int32 x, uniform int i)
    uniform unsigned int32 extract(unsigned int32 x, uniform int i)
    uniform int64 extract(int64 x, uniform int i)
    uniform unsigned int64 extract(unsigned int64 x, uniform int i)
    uniform float16 extract(float16 x, uniform int i)
    uniform float extract(float x, uniform int i)
    uniform double extract(double x, uniform int i)

Similarly, ``insert`` returns a new value
where the ``i``th element of ``x`` has been replaced with the value ``v``.

::

    bool insert(bool x, uniform int i, uniform bool v)
    int8 insert(int8 x, uniform int i, uniform int8 v)
    unsigned int8 insert(unsigned int8 x, uniform int i, uniform unsigned int8 v)
    int16 insert(int16 x, uniform int i, uniform int16 v)
    unsigned int16 insert(unsigned int16 x, uniform int i, uniform unsigned int16 v)
    int32 insert(int32 x, uniform int i, uniform int32 v)
    unsigned int32 insert(unsigned int32 x, uniform int i, uniform unsigned int32 v)
    int64 insert(int64 x, uniform int i, uniform int64 v)
    unsigned int64 insert(unsigned int64 x, uniform int i, uniform unsigned int64 v)
    float16 insert(float16 x, uniform int i, uniform float16 v)
    float insert(float x, uniform int i, uniform float v)
    double insert(double x, uniform int i, uniform double v)


Reductions
----------

A number of routines are available to evaluate conditions across the
running program instances.  For example, ``any()`` returns ``true`` if
the given value ``v`` is ``true`` for any of the SPMD program
instances currently running, ``all()`` returns ``true`` if it is true
for all of them, and ``none()`` returns ``true`` if ``v`` is always
``false``.

::

    uniform bool any(bool v)
    uniform bool all(bool v)
    uniform bool none(bool v)

You can also compute a variety of reductions across the program instances.
For example, the values of the given value in each of the active program
instances are added together by the ``reduce_add()`` function.

::

    uniform int8 reduce_add(int8 x)
    uniform unsigned int8 reduce_add(unsigned int8 x)
    uniform int16 reduce_add(int16 x)
    uniform unsigned int16 reduce_add(unsigned int16 x)
    uniform int32 reduce_add(int32 x)
    uniform unsigned int32 reduce_add(unsigned int32 x)
    uniform int64 reduce_add(int64 x)
    uniform unsigned int64 reduce_add(unsigned int64 x)

    uniform float16 reduce_add(float16 x)
    uniform float reduce_add(float x)
    uniform double reduce_add(double x)

You can also use functions to compute the minimum value of the given value
across all of the currently-executing program instances.

::

    uniform int8 reduce_min(int8 a)
    uniform unsigned int8 reduce_min(unsigned int8 a)
    uniform int16 reduce_min(int16 a)
    uniform unsigned int16 reduce_min(unsigned int16 a)
    uniform int32 reduce_min(int32 a)
    uniform unsigned int32 reduce_min(unsigned int32 a)
    uniform int64 reduce_min(int64 a)
    uniform unsigned int64 reduce_min(unsigned int64 a)

    uniform float16 reduce_min(float16 a)
    uniform float reduce_min(float a)
    uniform double reduce_min(double a)

Equivalent functions are available to compute the maximum of the given
varying variable over the active program instances.

::

    uniform int8 reduce_max(int8 a)
    uniform unsigned int8 reduce_max(unsigned int8 a)
    uniform int16 reduce_max(int16 a)
    uniform unsigned int16 reduce_max(unsigned int16 a)
    uniform int32 reduce_max(int32 a)
    uniform unsigned int32 reduce_max(unsigned int32 a)
    uniform int64 reduce_max(int64 a)
    uniform unsigned int64 reduce_max(unsigned int64 a)

    uniform float16 reduce_max(float16 a)
    uniform float reduce_max(float a)
    uniform double reduce_max(double a)

Finally, you can check to see if a particular value has the same value in
all of the currently-running program instances:

::

    uniform bool reduce_equal(int8 v)
    uniform bool reduce_equal(unsigned int8 v)
    uniform bool reduce_equal(int16 v)
    uniform bool reduce_equal(unsigned int16 v)
    uniform bool reduce_equal(int32 v)
    uniform bool reduce_equal(unsigned int32 v)
    uniform bool reduce_equal(int64 v)
    uniform bool reduce_equal(unsigned int64 v)

    uniform bool reduce_equal(float16 v)
    uniform bool reduce_equal(float v)
    uniform bool reduce_equal(double)

There are also variants of these functions that return the value as a
``uniform`` in the case where the values are all the same.  (There is
discussion of an application of this variant to improve memory access
performance in the `Performance Guide`_.

.. _Performance Guide: perfguide.html#understanding-gather-and-scatter

::

    uniform bool reduce_equal(int8 v, uniform int8 * uniform sameval)
    uniform bool reduce_equal(unsigned int8 v,
                              uniform unsigned int8 * uniform sameval)
    uniform bool reduce_equal(int16 v, uniform int16 * uniform sameval)
    uniform bool reduce_equal(unsigned int16 v,
                              uniform unsigned int16 * uniform sameval)
    uniform bool reduce_equal(int32 v, uniform int32 * uniform sameval)
    uniform bool reduce_equal(unsigned int32 v,
                              uniform unsigned int32 * uniform sameval)
    uniform bool reduce_equal(int64 v, uniform int64 * uniform sameval)
    uniform bool reduce_equal(unsigned int64 v,
                              uniform unsigned int64 * uniform sameval)

    uniform bool reduce_equal(float16 v, uniform float16 * uniform sameval)
    uniform bool reduce_equal(float v, uniform float * uniform sameval)
    uniform bool reduce_equal(double, uniform double * uniform sameval)

If called when none of the program instances are running,
``reduce_equal()`` will return ``false``.

There are also a number of functions to compute "scan"s of values across
the program instances.  For example, the ``exclusive_scan_add()`` function
computes, for each program instance, the sum of the given value over all of
the preceding program instances.  (The scans currently available in
``ispc`` are all so-called "exclusive" scans, meaning that the value
computed for a given element does not include the value provided for that
element.)  In C code, an exclusive add scan over an array might be
implemented as:

::

    void scan_add(int *in_array, int *result_array, int count) {
        result_array[0] = 0;
        for (int i = 1; i < count; ++i)
            result_array[i] = result_array[i-1] + in_array[i-1];
    }

``ispc`` provides the following scan functions--addition, bitwise-and, and
bitwise-or are available:

::

    int8 exclusive_scan_add(int8 v)
    unsigned int8 exclusive_scan_add(unsigned int8 v)
    int16 exclusive_scan_add(int16 v)
    unsigned int16 exclusive_scan_add(unsigned int16 v)
    int32 exclusive_scan_add(int32 v)
    unsigned int32 exclusive_scan_add(unsigned int32 v)
    float16 exclusive_scan_add(float16 v)
    float exclusive_scan_add(float v)
    int64 exclusive_scan_add(int64 v)
    unsigned int64 exclusive_scan_add(unsigned int64 v)
    double exclusive_scan_add(double v)
    int8 exclusive_scan_and(int8 v)
    unsigned int8 exclusive_scan_and(unsigned int8 v)
    int16 exclusive_scan_and(int16 v)
    unsigned int16 exclusive_scan_and(unsigned int16 v)
    int32 exclusive_scan_and(int32 v)
    unsigned int32 exclusive_scan_and(unsigned int32 v)
    int64 exclusive_scan_and(int64 v)
    unsigned int64 exclusive_scan_and(unsigned int64 v)
    int8 exclusive_scan_or(int8 v)
    unsigned int8 exclusive_scan_or(unsigned int8 v)
    int16 exclusive_scan_or(int16 v)
    unsigned int16 exclusive_scan_or(unsigned int16 v)
    int32 exclusive_scan_or(int32 v)
    unsigned int32 exclusive_scan_or(unsigned int32 v)
    int64 exclusive_scan_or(int64 v)
    unsigned int64 exclusive_scan_or(unsigned int64 v)

The returned value for the first program instance will be ``0`` for
``exclusive_scan_add`` and ``exclusive_scan_or``, and have all bits set to
``1`` for ``exclusive_scan_and``.

The use of exclusive scan to generate variable amounts of output from
program instances into a compact output buffer is `discussed in the FAQ`_.

.. _discussed in the FAQ: faq.html#how-can-a-gang-of-program-instances-generate-variable-amounts-of-output-efficiently


Stack Memory Allocation
-----------------------

The ``ispc`` standard library includes an ``alloca()`` function that can be
used to allocate memory on the stack.

::

    void * uniform alloca(uniform size_t size);

The ``alloca()`` function allocates ``size`` bytes of space in the stack
frame of the caller.  This temporary space is automatically freed
when the function that called ``alloca()`` returns to its caller.


Data Movement
-------------

Setting and Copying Values In Memory
------------------------------------

There are a few functions for copying blocks of memory and initializing
values in memory.  Along the lines of the equivalently-named routines in
the C Standard library, ``memcpy`` copies a given number of bytes starting
from a source location in memory to a destination location, where the two
regions of memory are guaranteed by the caller to be non-overlapping.
Alternatively, ``memmove`` can be used to copy data if the buffers may
overlap.

::

    void memcpy(void * uniform dst, void * uniform src, uniform int32 count)
    void memmove(void * uniform dst, void * uniform src, uniform int32 count)
    void memcpy(void * varying dst, void * varying src, int32 count)
    void memmove(void * varying dst, void * varying src, int32 count)

Note that there are variants of these functions that take both ``uniform``
and ``varying`` pointers.  Also note that ``sizeof(float)`` and
``sizeof(uniform float)`` return different values, so programmers should
take care when calculating ``count``.

To initialize values in memory, the ``memset`` routine can be used.  (It
also behaves like the function of the same name in the C Standard Library.)
It sets the given number of bytes of memory starting at the given location
to the value provided.

::

    void memset(void * uniform ptr, uniform int8 val, uniform int32 count)
    void memset(void * varying ptr, int8 val, int32 count)

There are also variants of all of these functions that take 64-bit values
for the number of bytes of memory to operate on:

::

    void memcpy64(void * uniform dst, void * uniform src, uniform int64 count)
    void memcpy64(void * varying dst, void * varying src, int64 count)
    void memmove64(void * uniform dst, void * uniform src, uniform int64 count)
    void memmove64(void * varying dst, void * varying src, int64 count)
    void memset64(void * uniform ptr, uniform int8 val, uniform int64 count)
    void memset64(void * varying ptr, int8 val, int64 count)


Packed Load and Store Operations
--------------------------------

The standard library also offers routines for writing out and reading in
values from linear memory locations for the active program instances.  The
``packed_load_active()`` functions load consecutive values starting at the
given location, loading one consecutive value for each currently-executing
program instance and storing it into that program instance's ``val``
variable.  They return the total number of values loaded.

::

    uniform int packed_load_active(uniform int8 * uniform base,
                                   varying int8 * uniform val)
    uniform int packed_load_active(uniform unsigned int8 * uniform base,
                                   varying unsigned int8 * uniform val)
    uniform int packed_load_active(uniform int16 * uniform base,
                                   varying int16 * uniform val)
    uniform int packed_load_active(uniform unsigned int16 * uniform base,
                                   varying unsigned int16 * uniform val)
    uniform int packed_load_active(uniform int * uniform base,
                                   varying int * uniform val)
    uniform int packed_load_active(uniform unsigned int * uniform base,
                                   varying unsigned int * uniform val)
    uniform int packed_load_active(uniform int64 * uniform base,
                                   varying int64 * uniform val)
    uniform int packed_load_active(uniform unsigned int64 * uniform base,
                                   varying unsigned int64 * uniform val)
    uniform int packed_load_active(uniform float16 * uniform base,
                                   varying float16 * uniform val)
    uniform int packed_load_active(uniform float * uniform base,
                                   varying float * uniform val)
    uniform int packed_load_active(uniform double * uniform base,
                                   varying double * uniform val)

Similarly, the ``packed_store_active()`` functions store the ``val`` values
for each program instances that executed the ``packed_store_active()``
call, storing the results consecutively starting at the given location.
They return the total number of values stored.

::

    uniform int packed_store_active(uniform int8 * uniform base,
                                    int8 val)
    uniform int packed_store_active(uniform unsigned int8* uniform base,
                                    unsigned int8 val)
    uniform int packed_store_active(uniform int16 * uniform base,
                                    int16 val)
    uniform int packed_store_active(uniform unsigned int16 * uniform base,
                                    unsigned int16 val)
    uniform int packed_store_active(uniform int * uniform base,
                                    int val)
    uniform int packed_store_active(uniform unsigned int * uniform base,
                                    unsigned int val)
    uniform int packed_store_active(uniform int64 * uniform base,
                                    int64 val)
    uniform int packed_store_active(uniform unsigned int64 * uniform base,
                                    unsigned int64 val)
    uniform int packed_store_active(uniform float16 * uniform base,
                                    float16 val)
    uniform int packed_store_active(uniform float * uniform base,
                                    float val)
    uniform int packed_store_active(uniform double * uniform base,
                                    double val)

There are also ``packed_store_active2()`` functions with exactly the same
signatures and the same semantic except that they may write one extra
element to the output array (but still returning the same value as
``packed_store_active()``). These functions suggest different branch free
implementation on most of supported targets, which usually (but not always)
performs better than ``packed_store_active()``. It's advised to test function
performance on user's scenarios on particular target hardware before using it.

As an example of how these functions can be used, the following code shows
the use of ``packed_store_active()``.

::

    uniform int negative_indices(uniform float a[], uniform int length,
                                 uniform int indices[]) {
        uniform int numNeg = 0;
        foreach (i = 0 ... length) {
            if (a[i] < 0.)
                numNeg += packed_store_active(&indices[numNeg], i);
        }
        return numNeg;
    }

The function takes an array of floating point values ``a``, with length
given by the ``length`` parameter.  This function also takes an output
array, ``indices``, which is assumed to be at least as long as ``length``.
It then loops over all of the elements of ``a`` and, for each element that
is less than zero, stores that element's offset into the ``indices`` array.
It returns the total number of negative values.  For example, given an
input array ``a[8] = { 10, -20, 30, -40, -50, -60, 70, 80 }``, it returns a count
of four negative values, and initializes the first four elements of
``indices[]`` to the values ``{ 1, 3, 4, 5 }`` corresponding to the array
indices where ``a[i]`` was less than zero.

Streaming Load and Store Operations
-----------------------------------

The standard library offers routines for streaming load and streaming store
operations. The implementation serves as both a streaming as well as a non-temporal
operation. There are separate routines to be used depending on whether you are
loading from and storing to a uniform variable or a varying variable.

The different available variants of streaming store are given below.

For storing to array from varying variable:

::

    void streaming_store(uniform unsigned int8 a[], unsigned int8 vals)
    void streaming_store(uniform int8 a[], int8 vals)
    void streaming_store(uniform unsigned int16 a[], unsigned int16 vals)
    void streaming_store(uniform int16 a[], int16 vals)
    void streaming_store(uniform unsigned int a[], unsigned int vals)
    void streaming_store(uniform int a[], int vals)
    void streaming_store(uniform unsigned int64 a[], unsigned int64 vals)
    void streaming_store(uniform int64 a[], int64 vals)
    void streaming_store(uniform float16 a[], float16 vals)
    void streaming_store(uniform float a[], float vals)
    void streaming_store(uniform double a[], double vals)

For storing to array from uniform variable:

::

    void streaming_store(uniform unsigned int8 a[], uniform unsigned int8 vals)
    void streaming_store(uniform int8 a[], uniform int8 vals)
    void streaming_store(uniform unsigned int16 a[], uniform unsigned int16 vals)
    void streaming_store(uniform int16 a[], uniform int16 vals)
    void streaming_store(uniform unsigned int a[], uniform unsigned int vals)
    void streaming_store(uniform int a[], uniform int vals)
    void streaming_store(uniform unsigned int64 a[], uniform unsigned int64 vals)
    void streaming_store(uniform int64 a[], uniform int64 vals)
    void streaming_store(uniform float16 a[], uniform float16 vals)
    void streaming_store(uniform float a[], uniform float vals)
    void streaming_store(uniform double a[], uniform double vals)

The different available variants of streaming load are given below.

For loading as varying from array:

::

    varying unsigned int8 streaming_load(uniform unsigned int8 a[])
    varying int8 streaming_load(uniform int8 a[])
    varying unsigned int16 streaming_load(uniform unsigned int16 a[])
    varying int16 streaming_load(uniform int16 a[])
    varying unsigned int streaming_load(uniform unsigned int a[])
    varying int streaming_load(uniform int a[])
    varying unsigned int64 streaming_load(uniform unsigned int64 a[])
    varying int64 streaming_load(uniform int64 a[])
    varying float16 streaming_load(uniform float16 a[])
    varying float streaming_load(uniform float a[])
    varying double streaming_load(uniform double a[])

For loading as uniform from array:

::

    uniform unsigned int8 streaming_load_uniform(uniform unsigned int8 a[])
    uniform int8 streaming_load_uniform(uniform int8 a[])
    uniform unsigned int16 streaming_load_uniform(uniform unsigned int16 a[])
    uniform int16 streaming_load_uniform(uniform int16 a[])
    uniform unsigned int streaming_load_uniform(uniform unsigned int a[])
    uniform int streaming_load_uniform(uniform int a[])
    uniform unsigned int64 streaming_load_uniform(uniform unsigned int64 a[])
    uniform int64 streaming_load_uniform(uniform int64 a[])
    uniform float16 streaming_load_uniform(uniform float16 a[])
    uniform float streaming_load_uniform(uniform float a[])
    uniform double streaming_load_uniform(uniform double a[])


Data Conversions
----------------

Converting Between Array-of-Structures and Structure-of-Arrays Layout
---------------------------------------------------------------------

Applications often lay data out in memory in "array of structures" form.
Though convenient in C/C++ code, this layout can make ``ispc`` programs
less efficient than they would be if the data was laid out in "structure of
arrays" form.  (See the section `Use "Structure of Arrays" Layout When
Possible`_ in the performance guide for extended discussion of this topic.)


The standard library does provide a few functions that efficiently convert
between these two formats, for cases where it's not possible to change the
application to use "structure of arrays layout".  Consider an array of 3D
(x,y,z) position data laid out in a C array like:

::

    // C++ code
    float pos[] = { x0, y0, z0, x1, y1, z1, x2, ... };


In an ``ispc`` program, we might want to load a set of (x,y,z) values and
do a computation based on them.  The natural expression of this:

::

    extern uniform float pos[];
    uniform int base = ...;
    float x = pos[base + 3 * programIndex];     // x = { x0 x1 x2 ... }
    float y = pos[base + 1 + 3 * programIndex]; // y = { y0 y1 y2 ... }
    float z = pos[base + 2 + 3 * programIndex]; // z = { z0 z1 z2 ... }

leads to irregular memory accesses and reduced performance.  Alternatively,
the ``aos_to_soa3()`` standard library function could be used:

::

    extern uniform float pos[];
    uniform int base = ...;
    float x, y, z;
    aos_to_soa3(&pos[base], &x, &y, &z);

This routine loads three times the gang size values from the given array
starting at the given offset, returning three ``varying`` results.  There
are ``int32``, ``int64``, ``float`` and ``double`` variants of this function:

::

    void aos_to_soa3(uniform float a[], varying float * uniform v0,
                     varying float * uniform v1, varying float * uniform v2)
    void aos_to_soa3(uniform int32 a[], varying int32 * uniform v0,
                     varying int32 * uniform v1, varying int32 * uniform v2)
    void aos_to_soa3(uniform double a[], varying double * uniform v0,
                     varying double * uniform v1, varying double * uniform v2)
    void aos_to_soa3(uniform int64 a[], varying int64 * uniform v0,
                     varying int64 * uniform v1, varying int64 * uniform v2)

After computation is done, corresponding functions convert back from the
SoA values in ``ispc`` ``varying`` variables and write the values back to
the given array, starting at the given offset.

::

    extern uniform float pos[];
    uniform int base = ...;
    float x, y, z;
    aos_to_soa3(&pos[base], &x, &y, &z);
    // do computation with x, y, z
    soa_to_aos3(x, y, z, &pos[base]);

::

    void soa_to_aos3(float v0, float v1, float v2, uniform float a[])
    void soa_to_aos3(int32 v0, int32 v1, int32 v2, uniform int32 a[])
    void soa_to_aos3(double v0, double v1, double v2, uniform double a[])
    void soa_to_aos3(int64 v0, int64 v1, int64 v2, uniform int64 a[])

Note that these functions do not take the current program execution mask into account; they
unconditionally read and write three times the gang size. Hence, if the iteration count
is not an integer multiple of the program count, ``aos_to_soa3()`` will read past the end of
the input data and ``soa_to_aos3()`` will write past the end of the output data. To avoid memory
corruption in this case, one of the following approaches can be taken:

* Ensure that the data buffers have a size that is a multiple of ``programCount``, so that
  the read/write overflow does not cause memory corruption
* For the main loop, mask the iteration count to be a multiple of ``programCount`` and add
  a manual "remainder" loop (which will probably use a gather/scatter) for the remaining
  iterations

There are also variants of these functions that convert 4-wide values
and 2-wide values between AoS and SoA layouts.
In other words, ``aos_to_soa4()`` converts AoS data in memory laid out like
``r0 g0 b0 a0 r1 g1 b1 a1 ...`` to four ``varying`` variables with values
``r0 r1...``, ``g0 g1...``, ``b0 b1...``, and ``a0 a1...``, reading a total
of four times the gang size values from the given array, starting at the given offset.

::

    void aos_to_soa4(uniform float a[], varying float * uniform v0,
                     varying float * uniform v1, varying float * uniform v2,
                     varying float * uniform v3)
    void aos_to_soa4(uniform int32 a[], varying int32 * uniform v0,
                     varying int32 * uniform v1, varying int32 * uniform v2,
                     varying int32 * uniform v3)
    void soa_to_aos4(float v0, float v1, float v2, float v3, uniform float a[])
    void soa_to_aos4(int32 v0, int32 v1, int32 v2, int32 v3, uniform int32 a[])

The following 2-wide variant of these functions are also supported.

::

    void aos_to_soa2(uniform float a[], varying float * uniform v0,
                     varying float * uniform v1)
    void aos_to_soa2(uniform int32 a[], varying int32 * uniform v0,
                     varying int32 * uniform v1)
    void soa_to_aos2(float v0, float v1, uniform float a[])
    void soa_to_aos2(int32 v0, int32 v1, uniform int32 a[])


Conversions To and From Half-Precision Floats
---------------------------------------------

There are functions to convert to and from the IEEE 16-bit floating-point
format.  Note that there is a ``float16`` data-type in ``ispc``, which has
full language and standard library support, but only on the targets with
hardware support for this type.
The following functions facilitate converting to and from half-format
data in memory and are primarily targeted for the use on the targets
without native support for ``float16`` in the hardware.

To use them, half-format data should be loaded into an ``int16`` and the
``half_to_float()`` function used to convert it to a 32-bit floating point
value.  To store a value to memory in half format, the ``float_to_half()``
function returns the 16 bits that are the closest match to the given
``float``, in half format.

::

    float half_to_float(unsigned int16 h)
    uniform float half_to_float(uniform unsigned int16 h)
    int16 float_to_half(float f)
    uniform int16 float_to_half(uniform float f)

There are also faster versions of these functions that don't worry about
handling floating point infinity, "not a number" and denormalized numbers
correctly.  These are faster than the above functions, but are less
precise.

::

    float half_to_float_fast(unsigned int16 h)
    uniform float half_to_float_fast(uniform unsigned int16 h)
    int16 float_to_half_fast(float f)
    uniform int16 float_to_half_fast(uniform float f)


Converting from/to sRGB8
------------------------

The sRGB color space is used in many applications in graphics and imaging;
see the `Wikipedia page on sRGB`_ for more information.  The ``ispc``
standard library provides four conversions functions: two for converting
floating-point color values to 8-bit values in the sRGB space, and 2 for the
reverse operation.

.. _Wikipedia page on sRGB: http://en.wikipedia.org/wiki/SRGB

::

    int float_to_srgb8(float v)
    uniform int float_to_srgb8(uniform float v)

::

    float srgb8_to_float(int v)
    uniform float srgb8_to_float(uniform int v)


Systems Programming Support
---------------------------

Atomic Operations and Memory Fences
-----------------------------------

The standard set of atomic memory operations are provided by the standard
library, including variants to handle both uniform and varying
types as well as "local" and "global" atomics.

Local atomics provide atomic behavior across the program instances in a
gang, but not across multiple gangs or memory operations in different
hardware threads.  To see why they are needed, consider a histogram
calculation where each program instance in the gang computes which bucket a
value lies in and then increments a corresponding counter.  If the code is
written like this:

::

    uniform int count[N_BUCKETS] = ...;
    float value = ...;
    int bucket = clamp(value / N_BUCKETS, 0, N_BUCKETS);
    ++count[bucket];  // ERROR: undefined behavior if collisions

then the program's behavior is undefined: whenever multiple program
instances have values that map to the same value of ``bucket``, then the
effect of the increment is undefined.  (See the discussion in the `Data
Races Within a Gang`_ section; in the case here, there isn't a sequence
point between one program instance updating ``count[bucket]`` and the other
program instance reading its value.)

The ``atomic_add_local()`` function can be used in this case; as a local
atomic it is atomic across the gang of program instances, such that the
expected result is computed.

::

    ...
    int bucket = clamp(value / N_BUCKETS, 0, N_BUCKETS);
    atomic_add_local(&count[bucket], 1);

It uses this variant of the 32-bit integer atomic add routine:

::

  int32 atomic_add_local(uniform int32 * uniform ptr, int32 delta)

The semantics of this routine are typical for an atomic add function: the
pointer here points to a single location in memory (the same one for all
program instances), and for each executing program instance, the value
stored in the location that ``ptr`` points to has that program instance's
value "delta" added to it atomically, and the old value at that location is
returned from the function.

One thing to note is that the type of the value being added to is a
``uniform`` integer, while the increment amount and the return value are
``varying``.  In other words, the semantics of this call are that each
running program instance individually issues the atomic operation with its
own ``delta`` value and gets the previous value back in return.  The
atomics for the running program instances may be issued in arbitrary order;
it's not guaranteed that they will be issued in ``programIndex`` order, for
example.

Global atomics are more powerful than local atomics; they are atomic across
both the program instances in the gang as well as atomic across different
gangs and different hardware threads.  For example, for the global variant
of the atomic used above,

::

  int32 atomic_add_global(uniform int32 * uniform ptr, int32 delta)

if multiple processors simultaneously issue atomic adds to the same memory
location, the adds will be serialized by the hardware so that the correct
result is computed in the end.

Here are the declarations of the ``int32`` variants of these functions.
There are also ``int64`` equivalents as well as variants that take
``unsigned`` ``int32`` and ``int64`` values.

::

  int32 atomic_add_{local,global}(uniform int32 * uniform ptr, int32 value)
  int32 atomic_subtract_{local,global}(uniform int32 * uniform ptr, int32 value)
  int32 atomic_min_{local,global}(uniform int32 * uniform ptr, int32 value)
  int32 atomic_max_{local,global}(uniform int32 * uniform ptr, int32 value)
  int32 atomic_and_{local,global}(uniform int32 * uniform ptr, int32 value)
  int32 atomic_or_{local,global}(uniform int32 * uniform ptr, int32 value)
  int32 atomic_xor_{local,global}(uniform int32 * uniform ptr, int32 value)
  int32 atomic_swap_{local,global}(uniform int32 * uniform ptr, int32 value)

Support for ``float`` and ``double`` types is also available.  For local
and global atomics, all but the logical operations are available.  (There are
corresponding ``double`` variants of these, not listed here.)

::

  float atomic_add_{local,global}(uniform float * uniform ptr, float value)
  float atomic_subtract_{local,global}(uniform float * uniform ptr, float value)
  float atomic_min_{local,global}(uniform float * uniform ptr, float value)
  float atomic_max_{local,global}(uniform float * uniform ptr, float value)
  float atomic_swap_{local,global}(uniform float * uniform ptr, float value)

Finally, "swap" (but none of these other atomics) is available for pointer
types:

::

  void *atomic_swap_{local,global}(void * * uniform ptr, void * value)

There are also variants of the atomic that take ``uniform`` values for the
operand and return a ``uniform`` result.  These correspond to a single
atomic operation being performed for the entire gang of program instances,
rather than one per program instance.

::

  uniform int32 atomic_add_{local,global}(uniform int32 * uniform ptr,
                                          uniform int32 value)
  uniform int32 atomic_subtract_{local,global}(uniform int32 * uniform ptr,
                                               uniform int32 value)
  uniform int32 atomic_min_{local,global}(uniform int32 * uniform ptr,
                                          uniform int32 value)
  uniform int32 atomic_max_{local,global}(uniform int32 * uniform ptr,
                                          uniform int32 value)
  uniform int32 atomic_and_{local,global}(uniform int32 * uniform ptr,
                                          uniform int32 value)
  uniform int32 atomic_or_{local,global}(uniform int32 * uniform ptr,
                                          uniform int32 value)
  uniform int32 atomic_xor_{local,global}(uniform int32 * uniform ptr,
                                          uniform int32 value)
  uniform int32 atomic_swap_{local,global}(uniform int32 * uniform ptr,
                                           uniform int32 newval)

And similarly for pointers:

::

  uniform void *atomic_swap_{local,global}(void * * uniform ptr,
                                           void *newval)

Be careful that you use the atomic function that you mean to; consider the
following code:

::

    extern uniform int32 counter;
    int32 myCounter = atomic_add_global(&counter, 1);

One might write code like this with the intent that each running program
instance increments the counter by one and gets the old value of the
counter (for example, to store results into unique locations in an array).
However, the above code calls the second variant of
``atomic_add_global()``, which takes a ``uniform int`` value to add to the
counter and only performs one atomic operation.  The counter will be
increased by just one, and all program instances will receive the same
value back (thanks to the ``uniform int32`` return value being silently
converted to a ``varying int32``.)  Writing the code this way, for example,
will cause the desired atomic add function to be called.

::

    extern uniform int32 counter;
    int32 myCounter = atomic_add_global(&counter, (varying int32)1);

There is a third variant of each of these atomic functions that takes a
``varying`` pointer; this allows each program instance to issue an atomic
operation to a possibly-different location in memory.  (Of course, the
proper result is still returned if some or all of them happen to point to
the same location in memory!)

::

  int32 atomic_add_{local,global}(uniform int32 * varying ptr, int32 value)
  int32 atomic_subtract_{local,global}(uniform int32 * varying ptr, int32 value)
  int32 atomic_min_{local,global}(uniform int32 * varying ptr, int32 value)
  int32 atomic_max_{local,global}(uniform int32 * varying ptr, int32 value)
  int32 atomic_and_{local,global}(uniform int32 * varying ptr, int32 value)
  int32 atomic_or_{local,global}(uniform int32 * varying ptr, int32 value)
  int32 atomic_xor_{local,global}(uniform int32 * varying ptr, int32 value)
  int32 atomic_swap_{local,global}(uniform int32 * varying ptr, int32 value)

And:

::

  void *atomic_swap_{local,global}(void * * ptr, void *value)

There are also atomic "compare and exchange" functions.  Compare and
exchange atomically compares the value in "val" to "compare"--if they
match, it assigns "newval" to "val".  In either case, the old value of
"val" is returned.  (As with the other atomic operations, there are also
``unsigned`` and 64-bit variants of this function.  Furthermore, there are
``float``, ``double``, and ``void *`` variants as well.)

::

  int32 atomic_compare_exchange_{local,global}(uniform int32 * uniform ptr,
                                               int32 compare, int32 newval)
  uniform int32 atomic_compare_exchange_{local,global}(uniform int32 * uniform ptr,
                                  uniform int32 compare, uniform int32 newval)

``ispc`` also has a standard library routine that inserts a memory barrier
into the code; it ensures that all memory reads and writes prior to the
barrier complete before any reads or writes after the barrier are issued.
See the `Linux kernel documentation on memory barriers`_ for an excellent
writeup on the need for and the use of memory barriers in multi-threaded
code.

.. _Linux kernel documentation on memory barriers: http://www.kernel.org/doc/Documentation/memory-barriers.txt

::

    void memory_barrier();

Note that this barrier is *not* needed for coordinating reads and writes
among the program instances in a gang; it's only needed for coordinating
between multiple hardware threads running on different cores.  See the
section `Data Races Within a Gang`_ for the guarantees provided about
memory read/write ordering across a gang.

Prefetches
----------

The standard library has a variety of functions to prefetch data into the
processor's cache.  While modern CPUs have automatic prefetchers that do a
reasonable job of prefetching data to the cache before its needed, high
performance applications may find it helpful to prefetch data before it's
needed.

For example, this code shows how to prefetch data to the processor's L1
cache while iterating over the items in an array.

::

   uniform int32 array[...];
   for (uniform int i = 0; i < count; ++i) {
       // do computation with array[i]
       prefetch_l1(&array[i+32]);
   }

The standard library has routines to prefetch to the L1, L2, and L3
caches.  It also has a variant, ``prefetch_nt()``, that indicates that the
value being prefetched isn't expected to be used more than once (so should
be high priority to be evicted from the cache).  Furthermore, it has
versions of these functions that take both ``uniform`` and ``varying``
pointer types.

::

    void prefetch_{l1,l2,l3,nt}(void * uniform ptr)
    void prefetch_{l1,l2,l3,nt}(void * varying ptr)

The standard library also has routines to prefetch to the L1, L2, and L3
caches in anticipation of a write:

::

    void prefetchw_{l1,l2,l3}(void * uniform ptr)
    void prefetchw_{l1,l2,l3}(void * varying ptr)

On GPU prefetches are supported on some targets, including Intel Xe HPC and
Intel Xe HPG architectures.  It is required to pass the size of data being
prefetched. The valid values are: 1 (for int8), 2 (for int16), 4 (for int32,
float) and 8 (for int64, double).  If data size argument is not passed, the
standard library will use 4 by default.  There is no L2 cache on GPU so
``prefetch_l2()`` is mapped to ``prefetch_l3()`` and ``prefetch_nt()``
reads-invalidates on L1 loads and caches in L3.

::

    void prefetch_{l1,l2,l3,nt}(void * uniform ptr, uniform int8 datasize)
    void prefetch_{l1,l2,l3,nt}(void * varying ptr, uniform int8 datasize)

System Information
------------------

The value of a  high-precision hardware clock counter is returned by the
``clock()`` routine; its value increments by one each processor cycle.
Thus, taking the difference between the values returned by ``clock()`` at
different points in program execution gives the number of cycles between
those points in the program.

::

    uniform int64 clock()

Note that ``clock()`` flushes the processor pipeline.  It has an overhead
of a hundred or so cycles, so for very fine-grained measurements, it may be
worthwhile to measure the cost of calling ``clock()`` and subtracting that
value from reported results.

A routine is also available to find the number of CPU cores available in
the system:

::

    uniform int num_cores()

This value can be useful for adapting the granularity of parallel task
decomposition depending on the number of processors in the system.


Interoperability with the Application
=====================================

One of ``ispc``'s key goals is to make it easy to interoperate between the
C/C++ application code and parallel code written in ``ispc``.  This
section describes the details of how this works and describes a number of
the pitfalls.

Interoperability Overview
-------------------------

As described in `Compiling and Running a Simple ISPC Program`_ it's
relatively straightforward to call ``ispc`` code from C/C++.  First, any
``ispc`` functions to be called should be defined with the ``export``
keyword:

::

    export void foo(uniform float a[]) {
        ...
    }


This function corresponds to the following C-callable function:

::

   void foo(float a[]);


(Recall from the `"uniform" and "varying" Qualifiers`_ section
that ``uniform`` types correspond to a single instances of the
corresponding type in C/C++.)

In addition to variables passed from the application to ``ispc`` in the
function call, you can also share global variables between the application
and ``ispc``.  To do so, just declare the global variable as usual (in
either ``ispc`` or application code), and add an ``extern`` declaration on
the other side.

For example, given this ``ispc`` code:

::

    // ispc code
    uniform float foo;
    extern uniform float bar[10];

And this C++ code:

::

   // C++ code
   extern "C" {
     extern float foo;
     float bar[10];
   }

Both the ``foo`` and ``bar`` global variables can be accessed on each
side.  Note that the ``extern "C"`` declaration is necessary from C++,
since ``ispc`` uses C linkage for functions and global variables.

``ispc`` code can also call back to C/C++.  On the ``ispc`` side, any
application functions to be called must be declared with the ``extern "C"``
qualifier.

::

   extern "C" void foo(uniform float f, uniform float g);

Unlike in C++, ``extern "C"`` does not use braces to delineate
multiple function declarations; therefore, multiple C functions to be called
from ``ispc`` must be declared individually as follows:

::

   extern "C" void foo(uniform float f, uniform float g);
   extern "C" uniform int bar(uniform int a);

It is illegal to overload functions declared with ``extern "C"`` linkage;
``ispc`` issues an error in this case.

Functions declared with ``extern "C"`` linkage can be made to follow
``__vectorcall`` calling convention on Windows by using ``__vectorcall``
qualifier.

::

   extern "C" __vectorcall void foo(uniform float f, uniform float g);

``__vectorcall`` can only be used for ``extern "C"`` function declarations and
on Windows OS.

``extern "C"`` functions can also be marked with the ``__regcall`` calling convention.
This calling convention causes return values and function arguments to be passed through
registers in most cases. Note that a ``__regcall3__`` prefix will be added to the
function name.

**Only a single function call is made back to C++ for the entire gang of
running program instances**. Furthermore, function calls back to C/C++ are not
made if none of the program instances need to make the call.  For example,
given code like:

::

    uniform float foo = ...;
    float x = ...;
    if (x != 0)
        foo = appFunc(foo);


``appFunc()`` will only be called if one or more of the running program
instances evaluates ``true`` for ``x != 0``.  If the application code would
like to determine which of the running program instances want to make the
call, a mask representing the active SIMD lanes can be passed to the
function.

::

   extern "C" float appFunc(uniform float x,
                            uniform int activeLanes);

If the function is then called as:

::

   ...
   x = appFunc(x, lanemask());

The ``activeLanes`` parameter will have the value one in the 0th bit if the
first program instance is running at this point in the code, one in the
first bit for the second instance, and so forth.  (The ``lanemask()``
function is documented in `Cross-Program Instance Operations`_.)
Application code can thus be written as:

::

    float appFunc(float x, int activeLanes) {
        for (int i = 0; i < programCount; ++i)
            if ((activeLanes & (1 << i)) != 0) {
                // do computation for i'th SIMD lane
            }
    }

In some cases, it can be desirable to generate a single call for each
executing program instance, rather than one call for a gang.  For example,
the code below shows how one might call an existing math library routine
that takes a scalar parameter.

::

    extern "C" uniform double erf(uniform double);
    double v = ...;
    double result;
    foreach_active (instance) {
        uniform double r = erf(extract(v, instance));
        result = insert(result, instance, r);
    }

This code calls ``erf()`` once for each active program instance, passing it
the program instance's value of ``v`` and storing the result in the
instance's ``result`` value.

``extern "C"`` function may also have a definition. On GPU it is intended to make
a function (not a kernel!) callable from a different module. On CPU it is not
advised to have ``extern "C"`` functions with definitions and to use ``export``
functions instead, which are designed to be entry points from C/C++.

On GPU ISPC experimentally supports calls to SYCL/DPC++ device functions using
`invoke_sycl` construct. `invoke_sycl` accepts only functions declared as ``extern "SYCL"``.
``extern "SYCL"`` declaration is similar to ``extern "C"``, but in addition it means
that function signature will be modified if needed to align with SYCL/DPC++ backend (IGC) ABI.

Below is a comparison between ``export``, ``extern``, ``extern "C"`` and ``extern "SYCL"`` functions.

=============================================== ============= =============== ================== ============
Feature                                          ``export``   ``extern "C"``  ``extern "SYCL"``  ``extern``
----------------------------------------------- ------------- --------------- ------------------ ------------
Varying parameters support                      No            Yes             Yes                Yes
Dispatch function for multi-target compilation  Yes           Yes             Yes                No
Mangled name                                    No            No              No                 Yes
Mask parameter                                  No            No              No                 Yes
Calling convention specifier support            No            Yes             Yes                No
Declaration in header file                      Yes           No              No                 No
SYCL/DPC++ backend ABI compliance               No            No              Yes                No
=============================================== ============= =============== ================== ============

Data Layout
-----------

In general, ``ispc`` tries to ensure that ``struct`` types and other
complex data types are laid out in the same way in memory as they are in
C/C++.  Matching structure layout is important for easy interoperability
between C/C++ code and ``ispc`` code.

The main complexity in sharing data between ``ispc`` and C/C++ often comes
from reconciling data structures between ``ispc`` code and application
code; it can be useful to declare the shared structures in ``ispc`` code
and then examine the generated header file (which will have the C/C++
equivalents of them.)  For example, given a structure in ``ispc``:

::

  // ispc code
  struct Node {
     int count;
     float pos[3];
  };

If a ``uniform Node`` structure is used in the parameters to an ``export``
ed function, then the header file generated by the ``ispc`` compiler will
have a declaration like:

::

  // C/C++ code
  struct Node {
     int count;
     float pos[3];
  };

Because ``varying`` types have size that depends on the size of the gang of
program instances, ``ispc`` has restrictions on using varying types in
parameters to functions with the ``export`` qualifier.  ``ispc`` prohibits
parameters to exported functions to have varying type unless the parameter is
of pointer type.  (That is, ``varying float`` isn't allowed, but ``varying float * uniform``
(uniform pointer to varying float) is permitted.)  Care must be taken
by the programmer to ensure that the data being accessed through any
pointers to varying data has the correct organization.

Similarly, ``struct`` types shared with the application can also have
embedded pointers.

::

  // C code
  struct Foo {
      float *foo, *bar;
  };

On the ``ispc`` side, the corresponding ``struct`` declaration is:

::

  // ispc
  struct Foo {
      float * uniform foo, * uniform bar;
  };

If a pointer to a varying ``struct`` type appears in an exported function,
the generated header file will have a definition like (for 8-wide SIMD):

::

  // C/C++ code
  struct Node {
    int count[8];
    float pos[3][8];
  };


In the case of multiple target compilation, ``ispc`` will generate multiple
header files and a "general" header file with definitions for multiple sizes.
Any pointers to varying variables in exported functions will be rewritten as ``void *``.
At runtime, the ``ispc`` dispatch mechanism will cast these pointers to the appropriate
types.  Programmers can
provide C/C++ code with a mechanism to determine the gang width used
at runtime by ``ispc`` by creating an exported function that simply
returns the value of ``programCount``.


There is one subtlety related to data layout to be aware of: ``ispc``
stores ``uniform`` short-vector types in memory with their first element at
the machine's natural vector alignment (i.e., 16 bytes for a target that is
using Intel® SSE, and so forth.)  This implies that these types will have
different layout on different compilation targets.  As such, applications
should in general avoid accessing ``uniform`` short vector types from C/C++
application code if possible.

Exporting Types to the Header File
----------------------------------

The header file generated with the ``-h`` option only includes the types
that are used by ``export`` and ``extern "C"`` functions.  Other types that
are shared with the application can be added to it with a type export
declaration at global scope, which lists the names of the types to export:

::

  // ispc code
  struct Point {
      float x, y;
  };

  enum Color { RED, GREEN, BLUE };

  typedef float<3> float3;

  export { Point, Color, float3 };

The generated header file then has declarations of these types, even if no
exported function uses them.  In C++ they are declared in the ``ispc``
namespace; in C they are declared at global scope, without the namespace.
For the ``avx2-i32x8`` target, a C++ program sees:

::

  // C++ code
  namespace ispc {
  struct float3 { float v[3]; } __attribute__ ((aligned(16)));

  enum Color {
      RED = 0,
      GREEN = 1,
      BLUE = 2
  };

  struct Point {
      float x;
      float y;
  };
  }

A single type can also be exported without the braces, and a ``struct`` or
``enum`` type can be defined and exported in one declaration:

::

  export Point;
  export enum Color;
  export struct Pair {
      int a, b;
  };

Only ``struct``, ``enum`` and short vector types may be exported.  A
``struct`` type must be defined before it is exported, and anonymous
``struct`` types can't be exported, though a ``typedef`` name for one can.
An exported type itself is always declared in the header with ``uniform``
variability: a ``uniform`` or ``varying`` qualifier carried by a ``typedef``
name is ignored.  Members that are declared ``varying`` stay varying,
though.  A short vector type is declared under a name made of the C type of
its elements and its size, such as ``float3`` for ``float<3>`` or
``int32_t4`` for ``int<4>``, rather than under its ``typedef`` name.  Its
alignment depends on the compilation target, as described in `Data Layout`_.

As for the types used by exported functions, the header also declares the
types that an exported type uses, such as the ``struct``, ``enum`` and short
vector types of its members and the types that its members point to, so
they don't need to be exported separately:

::

  // ispc code
  typedef float<3> float3;

  enum Kind { A, B };

  struct Node {
      Kind kind;
      float3 pos;
  };

  export Node;    // also declares Kind and float3 in the header

Data Alignment and Aliasing
---------------------------

There are two important constraints that must be adhered to when
passing pointers from the application to ``ispc`` programs.

The first is that it is required that it be valid to read memory at the
first element of any array that is passed to ``ispc``.  In practice, this
should just happen naturally, but it does mean that it is illegal to pass a
``NULL`` pointer as a parameter to an ``ispc`` function called from the
application.

The second constraint is that pointers and references in ``ispc`` programs
must not alias.  The ``ispc`` compiler assumes that different pointers
can't end up pointing to the same memory location, either due to having the
same initial value, or through array indexing in the program as it
executed.

This aliasing constraint also applies to ``reference`` parameters to
functions.  Given a function like:

::

    void func(int &a, int &b) {
        a = 0;
        if (b == 0) { ... }
    }

Then the same variable must not be passed to ``func()``.  This is
another case of aliasing, and if the caller calls the function as ``func(x,
x)``, it's not guaranteed that the ``if`` test will evaluate to true, due
to the compiler's requirement of no aliasing.

(In the future, ``ispc`` will have a mechanism to indicate that pointers
may alias.)

Restructuring Existing Programs to Use ISPC
-------------------------------------------

``ispc`` is designed to enable you to incorporate
SPMD parallelism into existing code with minimal modification; features
like the ability to share memory and data structures between C/C++ and
``ispc`` code and the ability to directly call back and forth between
``ispc`` and C/C++ are motivated by this.  These features also make it
easy to incrementally transform a program to use ``ispc``; the most
computationally-intensive localized parts of the computation can be
transformed into ``ispc`` code while the remainder of the system is left
as is.

For a given section of code to be transitioned to run in ``ispc``, the
next question is how to parallelize the computation.  Generally, there will
be obvious loops inside which a large amount of computation is done ("for
each ray", "for each pixel", etc.)  Mapping these to the SPMD computational
style is often effective.

Carefully choose how to do the exact mapping of computation to SPMD program
instances.  This choice can impact the mix of gather/scatter memory access
versus coherent memory access, for example.  (See more on this topic in the
`ispc Performance Tuning Guide`_.)  This decision can also impact the
coherence of control flow across the running SPMD program instances, which
can also have a significant effect on performance; in general, creating
groups of work that will tend to do similar computation across the SPMD
program instances improves performance.

.. _ispc Performance Tuning Guide: http://ispc.github.io/perfguide.html


Notices & Disclaimers
=====================

Performance varies by use, configuration and other factors. Learn more at
www.intel.com/PerformanceIndex.
