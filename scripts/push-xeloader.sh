#!/usr/bin/env bash
# Sends the xbeloader 360 build (xeloader.xex) to the console over Aurora's FTP,
# into Hdd1\Games\OG XboX, with a xeloader.cfg naming the game to run.
#   scripts/push-xeloader.sh <game> [--with-game]
#     <game>        folder under 360_OS/OG XboX/Games (e.g. urquan), XBE in <game>/game
#                   or a console path to an XBE already there, e.g.
#                   'hdd:\Games\Morrowind Game of the Year\Default.xbe' (nothing uploaded for it)
#     --with-game   also upload <game>/game to Hdd1\Games\OG XboX\Games\<game>\game;
#                   needed once per game
# The console's OG XboX folder is the loader's RECOMP_XBOX_ROOT (game:), as
# on the PC: Games, C/E/F/G disk folders, System state.
# Nothing outside Hdd1\Games\OG XboX is touched. Launch: scripts/xbdm.py run xeloader.xex
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
host="${XENON_FTP:-192.168.1.65}"
login="${XENON_FTP_LOGIN:-xboxftp:xboxftp}"
remote="ftp://$host/Hdd1/Games/OG%20XboX"
xex="$root/xbeloader/bin/xbeloader-interp.xex"
game="${1:?usage: push-xeloader.sh <game> [--with-game]}"
src="$root/OG XboX/Games/$game"
[ -f "$xex" ] || { echo "no $xex: cmake --build xbeloader/build-xsdk first"; exit 1; }
case "$game" in
*:*) xbe_line="$game" ;;    # already on the console
*)
	[ -d "$src" ] || { echo "no $src"; exit 1; }
	xbe="$(find "$src/game" -maxdepth 1 -iname default.xbe -printf '%f\n' | head -1)"
	[ -n "$xbe" ] || { echo "no game/default.xbe in $src"; exit 1; }
	xbe_line="game:\\Games\\$game\\game\\$xbe" ;;
esac

send() { curl -s -S --retry 2 --ftp-create-dirs --user "$login" -T "$1" "$2"; }
enc() { python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$1"; }

cfg="$(mktemp)"; trap 'rm -f "$cfg"' EXIT
{
	printf '# xeloader: the XBE to run, then KEY=VALUE options (as the PC environment)\r\n'
	printf '%s\r\n' "$xbe_line"
	printf '%s\r\n' RECOMP_XBOX_ROOT=game: RECOMP_FB_WINDOW=1 RECOMP_VULKAN=1 RECOMP_PB_EXEC=1 \
		RECOMP_VK_SCALE=1 RECOMP_FXAA=0 RECOMP_USB=1 RECOMP_GUEST_CPUS=one RECOMP_EXIT_AFTER=${XELOADER_SECONDS:-90} ${XELOADER_ENV:-}
} > "$cfg"
echo "xeloader.xex md5 $(md5sum "$xex" | cut -c1-8)"
# A running title keeps the XEX open and the upload hangs: back to the
# dashboard first (XENON_NO_REBOOT=1 skips it), then wait for FTP.
if [ -z "${XENON_NO_REBOOT:-}" ]; then
	python3 "$root/xbeloader/scripts/xbdm.py" reboot >/dev/null 2>&1 || true
	for i in $(seq 1 30); do
		sleep 2
		curl -s -m 3 --user "$login" "ftp://$host/" >/dev/null && break
	done
fi
send "$xex" "$remote/xeloader.xex"
send "$cfg" "$remote/xeloader.cfg"
# The log over UDP as it is written (xsdk tools/net_log.py on this PC, port 7371).
pc="$(ip -4 route get "$host" | sed -n 's/.* src \([0-9.]*\).*/\1/p')"
printf '%s 7371\r\n' "$pc" > "$cfg"
send "$cfg" "$remote/net_log.txt"
if [ "${2:-}" = "--with-game" ]; then
	( cd "$src/game" && find . -type f -printf '%P\n' ) | while IFS= read -r f; do
		echo "  $f"
		send "$src/game/$f" "$remote/Games/$(enc "$game")/game/$(enc "$f" | sed 's|%2F|/|g')"
	done
fi
echo "done: scripts/xbdm.py run xeloader.xex (log: xeloader.log / xsdk log beside it)"
