#!/usr/bin/env python3
"""Minimal openxbdm (port 730) client.
  xbdm.py cmd "<command>"          send one command, print the reply
  xbdm.py run [name.xex]           magicboot Hdd1\\Games\\OG XboX\\<name> (default xeloader.xex)
  xbdm.py reboot                   magicboot with no title: back to the dashboard (Aurora)
XENON_HOST overrides the console address (default 192.168.1.65)."""
import os, socket, sys

HOST = os.environ.get("XENON_HOST", "192.168.1.65")
DIR = r"Hdd:\Games\OG XboX"

class Xbdm:
    def __init__(self, host=HOST, port=730):
        self.sock = socket.create_connection((host, port), 5)
        self.buf = b""
        self.line()                     # 201- connected
    def line(self):
        while b"\r\n" not in self.buf:
            data = self.sock.recv(65536)
            if not data:
                raise EOFError("connection closed")
            self.buf += data
        l, self.buf = self.buf.split(b"\r\n", 1)
        return l.decode(errors="replace")
    def cmd(self, text):
        self.sock.sendall(text.encode() + b"\r\n")
        first = self.line()
        lines = [first]
        if first.startswith("202"):     # multiline, ends with "."
            while True:
                l = self.line()
                if l == ".":
                    break
                lines.append(l)
        return lines

if __name__ == "__main__":
    x = Xbdm()
    if sys.argv[1] == "cmd":
        print("\n".join(x.cmd(sys.argv[2])))
    elif sys.argv[1] == "reboot":
        print("\n".join(x.cmd("magicboot")))
    elif sys.argv[1] == "run":
        print("\n".join(x.cmd(f'magicboot title="{DIR}\\{sys.argv[2] if len(sys.argv) > 2 else "xeloader.xex"}" directory="{DIR}\\"')))
