#ifndef XB360_XBE_REPORT_H
#define XB360_XBE_REPORT_H

#include <stddef.h>
#include <stdint.h>

#include "guest.h"
#include "xbe.h"

/* FNV-1a of the image as loaded in guest RAM; equal on PC and 360 if the load is right. */
uint32_t xbe_image_hash(const Xbe *x, const Guest *g);

/* Human-readable summary (multi-line). g may be NULL before loading. Returns the length. */
size_t xbe_report(const Xbe *x, const Guest *g, char *buf, size_t size);

#endif
