window.BENCHMARK_DATA = {
  "lastUpdate": 1798337111589,
  "repoUrl": "https://github.com/ispc/ispc",
  "entries": {
    "dispatch (sse4-i32x4,avx2-i32x8,avx512gnr-x8)": [
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "9d7bbd11079a39a22bce083a700f85c8dddc5eec",
          "message": "Show the output of failed CTest tests in CI builds\n\nCTest only printed that a benchmark failed, without the cases that\nreported incorrect results.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-22T20:44:30Z",
          "url": "https://github.com/ispc/ispc/commit/9d7bbd11079a39a22bce083a700f85c8dddc5eec"
        },
        "date": 1792777796105,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 225630807.02093428,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 223106449.99999994 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1422903418.0170856,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 210653213.00000006 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "9d7bbd11079a39a22bce083a700f85c8dddc5eec",
          "message": "Show the output of failed CTest tests in CI builds\n\nCTest only printed that a benchmark failed, without the cases that\nreported incorrect results.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-22T20:44:30Z",
          "url": "https://github.com/ispc/ispc/commit/9d7bbd11079a39a22bce083a700f85c8dddc5eec"
        },
        "date": 1792781798513,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224715963.99554983,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222620252 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1423401746.986201,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 209813555.0000002 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "29c07f332af1d56d0ce7eac9b2675679ed52edc8",
          "message": "Declare structs named by typedef names in their own scope\n\nThe \"struct B;\" declaration and struct definitions handled a typedef name\nB of a struct A differently: \"struct B;\" declared nothing, while a\ndefinition of struct B in a function body declared a local struct A, which\nhid the global A, and B still referred to the global A.\n\nBoth now go through lDeclareStructInCurrentScope().  If the typedef is in\nan outer scope, they declare a new struct B in the current scope, as C does\nfor the struct tag, and leave A unchanged.  If the typedef is in the current\nscope, \"struct B;\" still refers to A, and a definition still defines A if A\nis declared in the current scope; otherwise it is now reported as a\nredefinition of B instead of declaring a local A.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-22T18:45:56Z",
          "url": "https://github.com/ispc/ispc/commit/29c07f332af1d56d0ce7eac9b2675679ed52edc8"
        },
        "date": 1792894432296,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 225719359.99440032,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222903289 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1422835856.96714,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 210017656.0000002 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "aa0734e76853fba56e037b77032e653cc5074a49",
          "message": "ci: don't source ~/.cargo/env for ispc-downsampler\n\nOn macos-15 rustup is preinstalled by the system package manager, so\ndtolnay/rust-toolchain doesn't run rustup-init and ~/.cargo/env doesn't\nexist; sourcing it failed the job. cargo is already on PATH.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-30T19:30:39Z",
          "url": "https://github.com/ispc/ispc/commit/aa0734e76853fba56e037b77032e653cc5074a49"
        },
        "date": 1793498290447,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 225359939.0387535,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 223114770 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1429526071.9954967,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 209496833.0000002 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "ded7463f4926d2fdca9562f712e68292349f5ed2",
          "message": "Fix #3983 (3/3): mark x86 gather and scatter calls nocapture\n\nLLVM's AVX2 and AVX-512 gather intrinsics don't mark their base pointer\ncaptures(none), and the AVX-512 scatters have no memory attributes at all.\nAdd nocapture to the base pointer at the calls and memory(write) to the\nscatters. They aren't marked argmem-only: ISPC can pick a base from\ninteger arithmetic whose offsets reach another object.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-02T22:11:26Z",
          "url": "https://github.com/ispc/ispc/commit/ded7463f4926d2fdca9562f712e68292349f5ed2"
        },
        "date": 1793729739102,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224344895.00301424,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 221992164.99999985 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1426737628.0040479,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 213357236.99999985 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "e1d896f50606570ab5b75114136f471f8ebd3b36",
          "message": "Add XFAIL reproducers for the known address gaps\n\nGuard-page runtime tests and IR tests for the gather, scatter and vector\nload/store address gaps that remain after #3985: lane 0 off with a signed\noffset that overflows, offsets that wrap at 2^32 between lanes, a signed\nconstant split without nsw, a struct member at 2 GB through a varying\npointer, new[] sign extending an unsigned count, an unfolded +2^31\ndisplacement, nneg copied to split or rescaled operands, a nested-index\nsum of two signed-i32 byte offsets that reaches 2^31, an explicit int64\nsum converted to a varying pointer, and the integer-to-pointer provenance\nloss of #3983. Each XFAIL test runs only the configurations that fail\ntoday; address-gaps-ok.ispc, address-nested-sum.ispc and\naddress-provenance.ispc run the passing ones as regression gates, with\nthe kernels and drivers shared in address-gaps.inc and\naddress-provenance.inc.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nCo-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>",
          "timestamp": "2026-11-03T21:55:02Z",
          "url": "https://github.com/ispc/ispc/commit/e1d896f50606570ab5b75114136f471f8ebd3b36"
        },
        "date": 1793754771174,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224530723.99366647,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222499169 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1428095562.994713,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 207280917.0000003 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "claude[bot]",
            "username": "claude[bot]",
            "email": "209825114+claude[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "ae2ae73ba80eccc3b5b989188a8d8124c51663ff",
          "message": "Fix #4008: Renumber metadata before printing final IR on LLVM 24\n\nLLVM trunk now gives each metadata node a persistent print ID\n(\"[IR] Use persistent metadata IDs for printing\"), so printed IR only\ngets the canonical !0, !1, ... numbering when the caller asks for it.\nispc-opt did not ask, which broke the keeps_metadata check in\nmemory-access-materialize.ll, and --emit-llvm-text output had the same\nnon-canonical numbering.\n\nAsk ispc-opt's PrintModulePass to renumber, as upstream opt does, and\ncall Module::renumberMetadataForAssembly() before printing for\n--emit-llvm-text. Both are guarded by ISPC_LLVM_24_0. Intermediate\ndebug dumps (--debug-phase, debug module prints) are not renumbered,\nbecause LLVM says renumbering is only for final output.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-06T11:59:41Z",
          "url": "https://github.com/ispc/ispc/commit/ae2ae73ba80eccc3b5b989188a8d8124c51663ff"
        },
        "date": 1793988264012,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224261433.99206918,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222007134.00000006 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1425856543.9959056,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 211639769.99999967 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "claude[bot]",
            "username": "claude[bot]",
            "email": "209825114+claude[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "ac76e18a47ceb33c6b0d21dc25a42256b0352833",
          "message": "Fix #4012: Pass LLVMContext to getInlineParamsFromOptLevel on LLVM 24\n\nLLVM commit e509cc7 (\"[Analysis] Port inliner threshold options to\nAnalysisOptions\", llvm/llvm-project#239650) made the inliner parameter\nfunctions take the LLVMContext as their first argument. On LLVM 24+,\npass the context of the module being optimized.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-07T11:13:22Z",
          "url": "https://github.com/ispc/ispc/commit/ac76e18a47ceb33c6b0d21dc25a42256b0352833"
        },
        "date": 1794103534089,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 223918767.00567085,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 221953072.00000006 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1426462445.0006523,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 206457361 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arkadiusz Lachowicz",
            "username": "AnastaZIuk",
            "email": "areklachowicz@gmail.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "31f1679ad9cbc1c727a129dc4c6166fcb3ba410f",
          "message": "Fix generic targets reporting ISPC_TARGET_SSE2",
          "timestamp": "2026-11-10T09:38:17Z",
          "url": "https://github.com/ispc/ispc/commit/31f1679ad9cbc1c727a129dc4c6166fcb3ba410f"
        },
        "date": 1794708313503,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224295243.1552112,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222255318 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1430503939.045593,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 212538850.00000006 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "03a7daa8055b4cddd614002810a3c6bdb2a61bd6",
          "message": "Add --dump-memory-plans to print the decisions of the memory passes\n\nWith the new developer option, ImproveMemoryOps prints one line for every\ngather, scatter or masked load/store it looks at, the rule and the plan it\nreturned or keep; in the bodies of the memory builtins only the rewrites\nare printed. GatherCoalescePass prints the loads it chose for each group of\ngathers and the lane offsets they serve, or why a gather was kept. Each\nline names the pipeline stage of the pass, the function, the source\nposition, the id of the access, the step in the chain of plans of one\naccess, and the builtin called. The frontend gives every gather, scatter\nand masked store an id in metadata, which the replacements of an access\ninherit; a call that lost its id when LLVM merged two calls, or that is a\ncopy of another access, gets an id of its own from the first pass that\nprints it.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-19T23:06:59Z",
          "url": "https://github.com/ispc/ispc/commit/03a7daa8055b4cddd614002810a3c6bdb2a61bd6"
        },
        "date": 1795313122082,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 223960879.95730343,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 221917493.99999994 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1429691728.9029806,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 214317374.00000018 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "dependabot[bot]",
            "username": "dependabot[bot]",
            "email": "49699333+dependabot[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "dd8bf9a4fc7b34604cccc02198e08294ca971b58",
          "message": "ci: bump the ga-dependencies group with 2 updates\n\nBumps the ga-dependencies group with 2 updates: [ossf/scorecard-action](https://github.com/ossf/scorecard-action) and [zizmorcore/zizmor-action](https://github.com/zizmorcore/zizmor-action).\n\n\nUpdates `ossf/scorecard-action` from 2.5.0 to 2.6.0\n- [Release notes](https://github.com/ossf/scorecard-action/releases)\n- [Changelog](https://github.com/ossf/scorecard-action/blob/main/RELEASE.md)\n- [Commits](https://github.com/ossf/scorecard-action/compare/fa7117db83c52d787ae5a89f350999701505d78e...23f22cd43608bae7a1f1fa2603d7314dee9538a5)\n\nUpdates `zizmorcore/zizmor-action` from 0.8.0 to 0.9.1\n- [Release notes](https://github.com/zizmorcore/zizmor-action/releases)\n- [Commits](https://github.com/zizmorcore/zizmor-action/compare/53290badfa369cb0bf7ad16342cb62c2fa47ac7b...a818f16177a5395fc11d3c73577caabaa7119391)\n\n---\nupdated-dependencies:\n- dependency-name: ossf/scorecard-action\n  dependency-version: 2.6.0\n  dependency-type: direct:production\n  update-type: version-update:semver-minor\n  dependency-group: ga-dependencies\n- dependency-name: zizmorcore/zizmor-action\n  dependency-version: 0.9.1\n  dependency-type: direct:production\n  update-type: version-update:semver-minor\n  dependency-group: ga-dependencies\n...\n\nSigned-off-by: dependabot[bot] <support@github.com>",
          "timestamp": "2026-11-25T22:27:07Z",
          "url": "https://github.com/ispc/ispc/commit/dd8bf9a4fc7b34604cccc02198e08294ca971b58"
        },
        "date": 1795918149285,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224131877.99975276,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222004493.9999999 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1435756117.105484,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 212990690.9999999 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "3faea6a883ac773ca7d420c81320c99009c9e60e",
          "message": "Fix #3984: Sign extend the 32-bit constant offsets of coalesced gathers\n\nThe coalescer read the constant offsets of a factored gather zero extended,\nso a negative 32-bit offset like the -8 of p[-2 * programIndex] became\n2^32 - 8 and the coalesced loads read 4 GiB past the array. The offsets are\nnow sign extended from their width, as the lowering extends them.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-04T17:17:02Z",
          "url": "https://github.com/ispc/ispc/commit/3faea6a883ac773ca7d420c81320c99009c9e60e"
        },
        "date": 1796522690569,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224461266.3052976,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222411421.9999999 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1435033312.998712,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 210380198.00000018 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Arina Neshlyaeva",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "634838a72842e6715d1da6f3c9fc2ff0850f381b",
          "message": "Unpack Windows examples with 7-Zip instead of unzip\n\nThe windows-2022 runner image no longer has unzip on the PATH seen by cmd,\nso win-examples failed before running any test. 7z.exe is already used in\nthis job to unpack SDE.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-11T20:52:36Z",
          "url": "https://github.com/ispc/ispc/commit/634838a72842e6715d1da6f3c9fc2ff0850f381b"
        },
        "date": 1797127892377,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224729136.03996858,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222673920.0000001 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1429111532.9833703,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 210189279.99999982 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "claude[bot]",
            "username": "claude[bot]",
            "email": "209825114+claude[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "e6503aec5dc57552ff919338c7fbfa7d7a8a4b4c",
          "message": "Fix #1293: Reuse task group memory buffers instead of leaking them\n\nA task group from the pool is reused after Reset(), but AllocMemory()\nallocated a new memBuffers[] entry each time the inline 256-byte buffer\noverflowed, dropping the pointer to the buffer from the previous use.\nEvery launch whose arguments exceeded 256 bytes leaked 8 KB. Keep the\nold buffer if it is large enough and free it otherwise. Also free the\ntaskInfo chunks in ~TaskGroupBase.\n\nCo-authored-by: aneshlya <2833813+aneshlya@users.noreply.github.com>\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-17T18:21:47Z",
          "url": "https://github.com/ispc/ispc/commit/e6503aec5dc57552ff919338c7fbfa7d7a8a4b4c"
        },
        "date": 1797732347531,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224981355.94651103,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222503561.9999999 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1423377701.0813355,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 207532785.99999982 ns\nthreads: 1"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "claude[bot]",
            "username": "claude[bot]",
            "email": "209825114+claude[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "aneshlya",
            "username": "aneshlya",
            "email": "arina.neshlyaeva@intel.com"
          },
          "id": "e6503aec5dc57552ff919338c7fbfa7d7a8a4b4c",
          "message": "Fix #1293: Reuse task group memory buffers instead of leaking them\n\nA task group from the pool is reused after Reset(), but AllocMemory()\nallocated a new memBuffers[] entry each time the inline 256-byte buffer\noverflowed, dropping the pointer to the buffer from the previous use.\nEvery launch whose arguments exceeded 256 bytes leaked 8 KB. Keep the\nold buffer if it is large enough and free it otherwise. Also free the\ntaskInfo chunks in ~TaskGroupBase.\n\nCo-authored-by: aneshlya <2833813+aneshlya@users.noreply.github.com>\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-17T18:21:47Z",
          "url": "https://github.com/ispc/ispc/commit/e6503aec5dc57552ff919338c7fbfa7d7a8a4b4c"
        },
        "date": 1798337109666,
        "tool": "googlecpp",
        "benches": [
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test/4096",
            "value": 224546378.01274657,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 222348506.0000001 ns\nthreads: 1"
          },
          {
            "name": "16_dispatcher_overhead/dispatcher_overhead_test_multithread/10000",
            "value": 1427429063.944146,
            "unit": "ns/iter",
            "extra": "iterations: 5\ncpu: 207381159.99999973 ns\nthreads: 1"
          }
        ]
      }
    ]
  }
}