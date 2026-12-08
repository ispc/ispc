// #3983 on the generic targets: ImproveMemoryOps recovers origin as the base
// of a pointer that integer arithmetic moved to destination. After the
// scatter becomes a masked store, LLVM reuses the load of destination across
// it, in a full foreach iteration.
//
// address-provenance.inc has the kernels and the runtime oracle; the
// passing configurations are in address-provenance.ispc. Each failing case
// has its own file, so that a fix of one is not hidden by another.
// Remove XFAIL when the reload survives the store.

// RUN: %{ispc} --pic --target=generic-i32x4 -O2 --woff -h %t.h %S/address-provenance.inc -o %t.o
// RUN: %{cc} -O2 -x c -c %S/address-provenance.inc --include %t.h -o %t.c.o
// RUN: %{cc} %t.o %t.c.o -o %t.bin
// RUN: %t.bin full_block
// Like 3985-1.ispc, the execution assumes an x86-64 host.
// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST
// XFAIL: *
