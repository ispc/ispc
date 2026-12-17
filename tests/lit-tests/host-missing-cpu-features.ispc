// When the target is detected from the host, code does not use the features of
// the selected CPU model that the host lacks. qemu-x86_64 emulates a Nehalem
// host without POPCNT: the host ISA is SSE4.2, whose CPU model corei7 implies
// POPCNT, so --target=host disables it. An explicit target and a mocked host
// keep the features of the CPU model.

// RUN: qemu-x86_64 -cpu Nehalem,-popcnt %{ispc_exe} %s --target=host --print-target --nowrap -o /dev/null 2>&1 | FileCheck %s --check-prefix=HOST
// RUN: qemu-x86_64 -cpu Nehalem,-popcnt %{ispc_exe} %s --print-target --nowrap -o /dev/null 2>&1 | FileCheck %s --check-prefix=HOST
// RUN: qemu-x86_64 -cpu Nehalem,-popcnt %{ispc_exe} %s --target=host --nowrap --emit-asm -o - | FileCheck %s --check-prefix=HOST-ASM
// RUN: qemu-x86_64 -cpu Nehalem,-popcnt %{ispc_exe} %s --target=sse4-i32x4 --print-target --nowrap -o /dev/null | FileCheck %s --check-prefix=MODEL
// RUN: qemu-x86_64 -cpu Nehalem,-popcnt %{ispc_exe} %s --target=host --mock-host-target=sse4-i32x4 --print-target --nowrap -o /dev/null | FileCheck %s --check-prefix=MODEL
// RUN: qemu-x86_64 -cpu Nehalem,-popcnt %{ispc_exe} %s --target=sse4-i32x4 --nowrap --emit-asm -o - | FileCheck %s --check-prefix=MODEL-ASM

// REQUIRES: X86_ENABLED && X86_64_HOST && LINUX_HOST && QEMU_X86_64_INSTALLED

// HOST: Target CPU: corei7
// HOST-NEXT: Target Feature String: -popcnt{{$}}

// HOST-ASM-LABEL: count_bits:
// HOST-ASM-NOT: popcnt
// HOST-ASM: ret

// MODEL: Target CPU: corei7
// MODEL-NEXT: Target Feature String: {{$}}

// MODEL-ASM-LABEL: count_bits:
// MODEL-ASM: popcnt
// MODEL-ASM: ret

export uniform int count_bits(uniform int i) { return popcnt(i); }
