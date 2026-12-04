#!/usr/bin/env python3
"""Screenshot of the 360's front buffer over xbdm (port 730), untiled to a PNG.
  shot360.py [out.png]      default tmp/console/shot.png

Whole frame: reads xsdk's `present` state (symbol from xbeloader/bin/xeloader.elf)
with getmem, picks the front buffer flipped last and reads all of it (1280x720,
or 1280x960 letterboxed; 32x32-tiled, B G R A).
Fallback (no symbol, other title): xbdm's own `screenshot`, whose header says
640x480, so it sends only the top ~240 rows of the 1280-wide buffer.
XENON_HOST overrides the console, XELOADER_ELF the ELF (must match the running XEX)."""
import os, re, socket, subprocess, sys
import numpy as np
from PIL import Image

HOST = os.environ.get("XENON_HOST", "192.168.1.65")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ELF = os.environ.get("XELOADER_ELF", os.path.join(ROOT, "xbeloader/bin/xeloader.elf"))
NM = os.path.expanduser("~/xsdk-gcc/bin/powerpc-xsdk-elf-gcc-nm")
# Present (xsdk src/present.c), offsets from the cross compiler:
# buffers[4] +0, addresses[4] +16, buffer_count +32, swap_interval +36, width +40,
# height +44, frame_offset_bytes +48, shown[4] +136 (60 bytes each, address first),
# flipped +384.
P_ADDR, P_COUNT, P_W, P_H, P_SHOWN, SHOWN_SZ, P_FLIPPED = 16, 32, 40, 44, 136, 60, 384
QUEUE_SLOTS = 4


def tiled(x, y, aw, lb):
    """XGAddress2DTiledOffset: byte offset of (x, y) in a 32x32-tiled surface (numpy arrays ok)"""
    macro = ((x >> 5) + (y >> 5) * (aw >> 5)) << (lb + 7)
    micro = ((x & 7) + ((y & 0xE) << 2)) << lb
    off = macro + ((micro & ~0xF) << 1) + (micro & 0xF) + ((y & 1) << 4)
    return (((off & ~0x1FF) << 3) + ((y & 16) << 7) + ((off & 0x1C0) << 2)
            + (((((y & 8) >> 2) + (x >> 3)) & 3) << 6) + (off & 0x3F))


class Conn:
    def __init__(self):
        self.s = socket.create_connection((HOST, 730), 5)
        self.buf = b""
        self.line()

    def line(self):
        while b"\r\n" not in self.buf:
            d = self.s.recv(1 << 20)
            if not d:
                raise EOFError("xbdm closed")
            self.buf += d
        l, self.buf = self.buf.split(b"\r\n", 1)
        return l.decode(errors="replace")

    def getmem(self, addr, length):
        out = bytearray()
        for a in range(addr, addr + length, 0x10000):
            n = min(0x10000, addr + length - a)
            self.s.sendall(b"getmem addr=0x%X length=0x%X\r\n" % (a, n))
            if not self.line().startswith("202"):
                raise RuntimeError("getmem refused at 0x%X" % a)
            hexs = []
            while True:
                l = self.line()
                if l == ".":
                    break
                hexs.append(l)
            h = "".join(hexs)
            if "?" in h:
                raise RuntimeError("unreadable memory at 0x%X" % a)
            out += bytes.fromhex(h)
        return bytes(out)


def untile(fb, w, h):
    aw = (w + 31) & ~31
    y, x = np.mgrid[0:h, 0:w]
    off = tiled(x, y, aw, 2)
    raw = np.frombuffer(fb, dtype=np.uint8)
    off = np.clip(off, 0, len(raw) - 4)
    return np.stack([raw[off + 2], raw[off + 1], raw[off]], axis=-1)   # B G R A in memory


def whole_frame(c):
    sym = subprocess.run([NM, ELF], capture_output=True, text=True).stdout
    m = re.search(r"^([0-9a-f]{8}) [bBdD] present$", sym, re.M)
    if not m:
        raise RuntimeError("no `present` symbol in " + ELF)
    st = c.getmem(int(m.group(1), 16), P_FLIPPED + 4)
    u32 = lambda o: int.from_bytes(st[o:o + 4], "big")
    count, w, h, flipped = u32(P_COUNT), u32(P_W), u32(P_H), u32(P_FLIPPED)
    if not (1 <= count <= 4 and 0 < w <= 1920 and 0 < h <= 1080):
        raise RuntimeError("present not open (count %d, %dx%d)" % (count, w, h))
    virt = [u32(4 * i) for i in range(count)]
    phys = [u32(P_ADDR + 4 * i) for i in range(count)]
    i = (count - 1)                       # before the first flip the last buffer is on screen
    if flipped:
        shown = u32(P_SHOWN + SHOWN_SZ * ((flipped - 1) % QUEUE_SLOTS))
        i = phys.index(shown) if shown in phys else (flipped - 1) % count
    hp = (h + 31) & ~31
    fb = c.getmem(virt[i], ((w + 31) & ~31) * hp * 4)
    return Image.fromarray(untile(fb, w, h).astype(np.uint8), "RGB"), "buffer %d of %d, flip %d" % (i, count, flipped)


def xbdm_screenshot(c):
    c.s.sendall(b"screenshot\r\n")
    if not c.line().startswith("203"):
        sys.exit("no screenshot")
    hdr = dict((k, int(v, 16)) for k, v in re.findall(r"(\w+)=0x([0-9a-fA-F]+)", c.line()))
    size = hdr["framebuffersize"]
    w = 1280
    h = size // (w * 4) // 32 * 32
    while len(c.buf) < size:
        d = c.s.recv(1 << 20)
        if not d:
            break
        c.buf += d
    return Image.fromarray(untile(c.buf[:size], w, h).astype(np.uint8), "RGB"), "xbdm screenshot (top rows only)"


out = sys.argv[1] if len(sys.argv) > 1 else "tmp/console/shot.png"
c = Conn()
try:
    img, how = whole_frame(c)
except Exception as e:
    print("whole frame failed (%s); falling back to xbdm screenshot" % e, file=sys.stderr)
    c = Conn()
    img, how = xbdm_screenshot(c)
img.save(out)
print(out, img.width, img.height, how)
