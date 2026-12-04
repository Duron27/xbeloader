#!/bin/sh
# Builds a test program for qemu-ppc: plain 32-bit PowerPC (gcc750) against
# the -mcpu=750 newlib and libgcc in 360_OS/tmp/ppc750 (see README.md).
#   ./build.sh out.elf file.c... [-DFOO ...]
set -e
here="$(cd "$(dirname "$0")" && pwd)"
P="$here/../../../../tmp/ppc750/sysroot"
inc="-nostdinc -isystem $here/include -isystem $P/powerpc-xsdk-elf/include -isystem $HOME/xsdk-gcc/lib/gcc/powerpc-xsdk-elf/15.3.0/include"
out="$1"; shift
objs=""
flags=""
for a in "$@"; do case "$a" in -*) flags="$flags $a";; esac; done
for a in "$@" "$here/linux_sys.c"; do
	case "$a" in -*) continue;; esac
	o="$(mktemp --suffix=.o)"
	"$here/gcc750" -mcpu=750 -O2 $inc $flags -c "$a" -o "$o"
	objs="$objs $o"
done
"$HOME/xsdk-gcc/bin/powerpc-xsdk-elf-gcc" -static -nostdlib -Wl,-Ttext=0x10000000 -o "$out" $objs \
	"$P/powerpc-xsdk-elf/lib/libc.a" "$P/powerpc-xsdk-elf/lib/libm.a" "$P/libgcc750.a" "$P/powerpc-xsdk-elf/lib/libc.a"
rm -f $objs
