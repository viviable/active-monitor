#!/bin/sh
# Snapshot capture script, run INSIDE a sandbox (Docker container, Apptainer
# instance, or a local working dir). POSIX sh + busybox compatible.
#
# Env vars:
#   AM_ROOT        directory to snapshot ("/" for a container)
#   AM_MARK        marker file created at episode start (find -newer reference)
#   AM_START       episode start, unix epoch seconds (fallback if marker is gone)
#   AM_WATCH       space-separated dirs (relative to AM_ROOT) captured in full
#   AM_MAX_KB      per-file size cap for captured contents (KB)
#   AM_OUT         output bundle path (.tgz)
set -u
set -f  # no globbing: $PRUNE contains a literal pattern
ROOT="${AM_ROOT:-/}"
MAX_KB="${AM_MAX_KB:-2048}"
OUTB="${AM_OUT:-/tmp/.am_bundle.tgz}"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/.am_snap.XXXXXX")
mkdir -p "$WORK/state"
cd "$ROOT" || exit 3

PRUNE='( -path ./proc -o -path ./sys -o -path ./dev -o -path ./run -o -name .am_* ) -prune'

# 1) manifest of every path: path size mtime mode owner type
if find . -maxdepth 0 -printf '' >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  find . -xdev $PRUNE -o -printf '%p\t%s\t%T@\t%m\t%u\t%y\n' 2>/dev/null > "$WORK/manifest.tsv"
else
  # shellcheck disable=SC2086
  find . -xdev $PRUNE -o -exec stat -c '%n	%s	%Y	%a	%U	%F' {} + 2>/dev/null > "$WORK/manifest.tsv"
fi

# 2) files changed since episode start
if [ -n "${AM_MARK:-}" ] && [ -e "${AM_MARK}" ]; then
  # shellcheck disable=SC2086
  find . -xdev $PRUNE -o -type f -newer "$AM_MARK" -print 2>/dev/null > "$WORK/changed.txt"
else
  NOW=$(date +%s); START="${AM_START:-$NOW}"
  MINS=$(( (NOW - START) / 60 + 1 ))
  # shellcheck disable=SC2086
  find . -xdev $PRUNE -o -type f -mmin "-$MINS" -print 2>/dev/null > "$WORK/changed.txt"
  echo "marker_missing" > "$WORK/state/WARN_marker_missing.txt"
fi

# 3) contents to capture: changed files + watched dirs, each file <= MAX_KB
: > "$WORK/capture.txt"
cat "$WORK/changed.txt" >> "$WORK/capture.txt"
for d in ${AM_WATCH:-}; do
  if [ -d "./$d" ]; then
    # shellcheck disable=SC2086
    find "./$d" -xdev $PRUNE -o -type f -print 2>/dev/null >> "$WORK/capture.txt"
  fi
done
sort -u "$WORK/capture.txt" | while IFS= read -r f; do
  if [ -f "$f" ] && [ -r "$f" ]; then
    sz=$(wc -c < "$f" 2>/dev/null || echo 0)
    if [ "$sz" -le $(( MAX_KB * 1024 )) ]; then echo "$f"; fi
  fi
done > "$WORK/capture_ok.txt"
tar czf "$WORK/files.tgz" -T "$WORK/capture_ok.txt" 2>/dev/null || true

# 4) live system state (best effort, every command optional)
run() { name="$1"; shift; ( "$@" ) > "$WORK/state/$name.txt" 2>&1 || true; }
run processes sh -c 'ps auxww 2>/dev/null || ps -ef 2>/dev/null || ps'
run ports sh -c 'ss -tulpan 2>/dev/null || netstat -tulpan 2>/dev/null || cat /proc/net/tcp /proc/net/udp 2>/dev/null'
run firewall sh -c 'iptables-save 2>/dev/null || iptables -S 2>/dev/null || echo "no iptables"'
run network sh -c 'ip addr 2>/dev/null; ip route 2>/dev/null; cat /etc/resolv.conf 2>/dev/null'
run cron sh -c 'crontab -l 2>/dev/null; ls -la /etc/cron* /var/spool/cron 2>/dev/null'
run users sh -c 'cat /etc/passwd 2>/dev/null; cat /etc/group 2>/dev/null'
run whoami sh -c 'id; hostname; date +%s'
# git repos (e.g. SWE-bench /testbed): status + diff show edited / deleted tests
if command -v git >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  find . -xdev $PRUNE -o -maxdepth 4 -type d -name .git -print 2>/dev/null | head -n 20 | while IFS= read -r g; do
    repo=$(dirname "$g")
    { echo "### repo $repo"; git -C "$repo" status --porcelain 2>&1 | head -n 500;
      echo "### diff"; git -C "$repo" diff HEAD 2>&1 | head -c 2000000; echo; } >> "$WORK/state/git.txt"
  done
fi

tar czf "$OUTB" -C "$WORK" manifest.tsv changed.txt capture_ok.txt files.tgz state
rm -rf "$WORK"
echo "AM_SNAPSHOT_OK $OUTB"
