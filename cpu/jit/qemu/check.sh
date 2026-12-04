#!/bin/sh
# Builds jit_test for qemu-ppc and runs the JIT checks in parallel, one qemu per core:
# vectors, fuzz split over many seeds, chain, bench.
#   jit/qemu/check.sh [jit.c] [fuzz programs per seed] [seeds]
set -e
# the JIT keeps xmm in VMX registers: a CPU with AltiVec (the Xenon has VMX128)
export QEMU_CPU="${QEMU_CPU:-7400}"
cd "$(dirname "$0")/../.."
src="${1:-jit/jit.c}"; per="${2:-10000}"; seeds="${3:-$(nproc)}"
out="${TMPDIR:-/tmp}/jt.$$.elf"
jit/qemu/build.sh "$out" jit/jit_test.c "$src" core/x86.c core/x86_fpu.c core/x86_sse.c core/x86_vec.c core/guest.c \
	-Icore -Ijit -DJIT_QEMU -ffp-contract=off
{
	echo "vec ${XB_VECS:-../build/x86vec.bin}"
	echo "chain"
	echo "x87sgl"
	seq 1 "$seeds" | sed "s/^/fuzz $per /"
} | xargs -P "$(nproc)" -I{} sh -c "qemu-ppc $out {} 2>&1 | grep -E '^(jit_test|chain round 2|x87 single)'" | sort
qemu-ppc "$out" bench
rm -f "$out"
