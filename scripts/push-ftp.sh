#!/usr/bin/env bash
# Sends the 360 build to the console over Aurora's FTP, into Hdd1\Games\OG XboX:
#   xbox360.xex, and games\<name>\default.xbe for each game in 360_OS/games (only the XBE: milestone 0 runs no code).
#   scripts/push-ftp.sh [--no-games]
# Nothing outside Hdd1\Games\OG XboX is touched. XENON_FTP / XENON_FTP_LOGIN override host and login.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
host="${XENON_FTP:-192.168.1.65}"
login="${XENON_FTP_LOGIN:-xboxftp:xboxftp}"
remote="ftp://$host/Hdd1/Games/OG%20XboX"
xex="$root/build-xenon/xbox360.xex"
[ -f "$xex" ] || { echo "no $xex: build first"; exit 1; }

send() { curl -s -S --retry 2 --ftp-create-dirs --user "$login" -T "$1" "$2"; }

echo "xbox360.xex md5 $(md5sum "$xex" | cut -c1-8)"
send "$xex" "$remote/xbox360.xex"
if [ "${1:-}" != "--no-games" ]; then
	for dir in "$root"/../games/*/; do
		name="$(basename "$dir")"
		xbe="$(find "$dir/game" -maxdepth 1 -iname default.xbe | head -1)"
		[ -n "$xbe" ] || continue
		echo "  $name"
		send "$xbe" "$remote/games/$name/default.xbe"
	done
fi
echo "done: launch Hdd1\\Games\\OG XboX\\xbox360.xex from Aurora; log is xbox360.log beside it"
