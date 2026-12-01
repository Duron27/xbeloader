#!/usr/bin/env python3
"""Screenshot of the 360's front buffer over xbdm (port 730), untiled to a PNG.
  shot360.py [out.png]      default tmp/console/shot.png
xbdm's header says 640x480, but the xsdk front buffer is 1280 wide (720p,
32x32-tiled) and xbdm sends only the header's byte count: the top 240 rows."""
import os, re, socket, sys, time
from PIL import Image

HOST = os.environ.get("XENON_HOST", "192.168.1.65")

def tiled(x, y, aw, lb):
    """XGAddress2DTiledOffset: byte offset of (x, y) in a 32x32-tiled surface"""
    macro = ((x >> 5) + (y >> 5) * (aw >> 5)) << (lb + 7)
    micro = ((x & 7) + ((y & 0xE) << 2)) << lb
    off = macro + ((micro & ~0xF) << 1) + (micro & 0xF) + ((y & 1) << 4)
    return (((off & ~0x1FF) << 3) + ((y & 16) << 7) + ((off & 0x1C0) << 2)
            + (((((y & 8) >> 2) + (x >> 3)) & 3) << 6) + (off & 0x3F))

s = socket.create_connection((HOST, 730), 5)
buf = b""
def line():
    global buf
    while b"\r\n" not in buf:
        buf += s.recv(65536)
    l, buf = buf.split(b"\r\n", 1)
    return l.decode(errors="replace")
line()
s.sendall(b"screenshot\r\n")
if not line().startswith("203"):
    sys.exit("no screenshot")
hdr = dict((k, int(v, 16)) for k, v in re.findall(r"(\w+)=0x([0-9a-fA-F]+)", line()))
size = hdr["framebuffersize"]
w = 1280                                  # the real surface width (see above)
h = size // (w * 4) // 32 * 32
while len(buf) < size:
    d = s.recv(1 << 20)
    if not d:
        break
    buf += d
fb = buf[:size]
aw = (w + 31) & ~31
img = Image.new("RGB", (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        o = tiled(x, y, aw, 2)
        b = fb[o:o + 4]
        if len(b) == 4:
            px[x, y] = (b[3], b[2], b[1])    # B G R A in memory
out = sys.argv[1] if len(sys.argv) > 1 else "tmp/console/shot.png"
img.save(out)
print(out, w, h, hex(hdr["format"]))
