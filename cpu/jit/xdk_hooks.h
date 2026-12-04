/* Byte-signature-matched native replacements for hot shared Xbox XDK library
 * routines (wmadec.lib audio decoder, xgraphics.lib texture swizzle).
 *
 * Strictly generic: scans executable sections of any loaded XBE for exact
 * XDK code signatures (with relocation/address immediates wildcarded), never
 * hardcoding game addresses. Any edge case (packet buffer refill, unaligned
 * buffers, non-power-of-two sizes) falls back cleanly to the JIT'd x86 code. */
#ifndef XB360_XDK_HOOKS_H
#define XB360_XDK_HOOKS_H

#include <stdint.h>
#include "x86.h"
#include "jit.h"

/* Scan the loaded XBE in guest memory (header at 0x00010000) for known XDK
 * routines and register native hooks via add_hook (typically jit_hook_add).
 * Returns the number of hooks installed. */
int xdk_hooks_scan_xbe(const Guest *g, int (*add_hook)(uint32_t eip, JitHookFn fn, void *user));

#endif
