/* Xbox kernel exports: what the kernel-call dispatcher needs to know about
 * each ordinal before any handler exists for it. */
#ifndef XB360_XK_ORDINALS_H
#define XB360_XK_ORDINALS_H
#include <stdint.h>

enum {
    XK_MAX_ORDINAL = 400,
    XK_DATA = 1,          /* a variable, not a function: the thunk holds its address */
    XK_CDECL = 2,         /* caller pops (DbgPrint, sprintf...) */
    XK_ARGS_UNKNOWN = 4,  /* stack size not known yet */
};

typedef struct XkOrdinal {
    const char *name;     /* NULL: no such export */
    uint8_t stack_bytes;  /* argument bytes the callee pops (stdcall) */
    uint8_t flags;
} XkOrdinal;

extern const XkOrdinal xk_ordinals[XK_MAX_ORDINAL];
#endif
