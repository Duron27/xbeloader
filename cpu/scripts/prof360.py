#!/usr/bin/env python3
"""Poor man's sampling profiler for the 360 over xbdm.
  prof360.py [--proc N] [--samples 300] [--threads]
--threads lists the title's threads (id, hardware thread, priority, start).
Otherwise every title thread on hardware thread N (default: all) is sampled:
suspend, getcontext (Iar, Lr), resume. Addresses are mapped to functions with
xbeloader/bin/xeloader.elf (XELOADER_ELF overrides; must match the running
XEX). Prints the hottest functions per thread, and their callers (Lr).
XENON_HOST overrides the console."""
import argparse, bisect, collections, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xbdm import Xbdm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ELF = os.environ.get("XELOADER_ELF", os.path.join(ROOT, "xbeloader/bin/xeloader.elf"))
NM = os.path.expanduser("~/xsdk-gcc/bin/powerpc-xsdk-elf-gcc-nm")


def symbols():
    out = subprocess.run([NM, "-n", "-C", ELF], capture_output=True, text=True).stdout
    addrs, names = [], []
    for l in out.splitlines():
        m = re.match(r"([0-9a-f]{8}) [tTwW] (.*)", l)
        if m:
            addrs.append(int(m.group(1), 16))
            names.append(m.group(2))
    return addrs, names


def name_of(syms, a):
    addrs, names = syms
    if a < 0x82000000:
        return "kernel/xam %08X" % a if a else "?"
    i = bisect.bisect_right(addrs, a) - 1
    return names[i] if i >= 0 else "%08X" % a


def kv(lines):
    d = {}
    for l in lines:
        for k, v in re.findall(r"(\w+)=0[xq]([0-9a-fA-F]+)", l):
            d[k] = int(v, 16)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", type=int, default=-1)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--threads", action="store_true")
    a = ap.parse_args()
    x = Xbdm()
    syms = symbols()
    tids = [int(t) & 0xFFFFFFFF for t in x.cmd("threads")[1:]]
    info = {t: kv(x.cmd("threadinfo thread=0x%X" % t)[1:]) for t in tids}
    # the title's threads: started inside the XEX
    mine = [t for t in tids if info[t].get("start", 0) >= 0x82000000]
    if a.threads:
        for t in mine:
            i = info[t]
            print("%08X proc %d prio %2d start %s" % (t, i.get("proc", -1), i.get("priority", -1),
                                                    name_of(syms, i.get("start", 0))))
        return
    sel = [t for t in mine if a.proc < 0 or info[t].get("proc") == a.proc]
    hits = {t: collections.Counter() for t in sel}
    calls = {t: collections.Counter() for t in sel}
    for _ in range(a.samples):
        for t in sel:
            x.cmd("suspend thread=0x%X" % t)
            c = kv(x.cmd("getcontext thread=0x%X control" % t)[1:])
            x.cmd("resume thread=0x%X" % t)
            f = name_of(syms, c.get("Iar", 0))
            hits[t][f] += 1
            calls[t][(f, name_of(syms, c.get("Lr", 0)))] += 1
    for t in sel:
        n = sum(hits[t].values())
        print("== thread %08X (hw %d, prio %d), %d samples" % (t, info[t].get("proc", -1),
                                                              info[t].get("priority", -1), n))
        for f, k in hits[t].most_common(25):
            print("  %5.1f%%  %s" % (100.0 * k / n, f))
        print("  -- with caller (Lr):")
        for (f, lr), k in calls[t].most_common(15):
            print("  %5.1f%%  %s  <-  %s" % (100.0 * k / n, f, lr))


if __name__ == "__main__":
    main()
