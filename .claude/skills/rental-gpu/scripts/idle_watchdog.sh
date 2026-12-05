#!/bin/bash
# idle_watchdog.sh: run on the Mac that drives a vast.ai rental. When the instance has been idle for IDLE_MIN
# minutes, copy back what is listed in the save file, then DESTROY the instance (the user's choice, 2026-12-05).
# Destroy deletes the disk, so it happens only when every save-file line copied back completely. If any copy fails,
# or the instance never answers over SSH, the watchdog STOPS it instead: the disk and its data stay (storage keeps
# billing at the offer's disk rate) and `vastai start instance` brings it back. --action stop always stops.
#
# usage: idle_watchdog.sh --instance ID --save SAVE_FILE [--idle-min 60] [--interval 120] [--busy-gpu 10]
#                         [--action destroy|stop] [--log FILE] [--dry-run]
#
# SAVE_FILE: one "remote_path local_dir" pair per line (remote paths relative to /root, globs allowed; # comments).
#
# Busy, in any one check (anything else counts as idle):
#   - GPU utilization at or above --busy-gpu percent;
#   - a live PID in a remote file ~/.rental/busy/* (job scripts register themselves; see SKILL.md);
#   - an rsync/scp/ssh process on this Mac that is talking to the instance's host (a copy in progress).
# An unreachable instance is not busy: after IDLE_MIN of no answer it is stopped (never destroyed) without a copy.
#
# Bash 3.2 compatible (macOS /bin/bash). VASTAI and SSH can be overridden by environment for testing.

set -u
VASTAI=${VASTAI:-vastai}
SSH=${SSH:-ssh}
MINUTE=${WATCHDOG_MINUTE:-60}   # seconds per minute; tests shorten it
IDLE_MIN=60 INTERVAL=120 BUSY_GPU=10 DRY=0 INSTANCE= SAVE= LOG= ACTION=destroy
while [ $# -gt 0 ]; do
  case $1 in
    --instance) INSTANCE=$2; shift 2 ;;
    --save) SAVE=$2; shift 2 ;;
    --idle-min) IDLE_MIN=$2; shift 2 ;;
    --interval) INTERVAL=$2; shift 2 ;;
    --busy-gpu) BUSY_GPU=$2; shift 2 ;;
    --log) LOG=$2; shift 2 ;;
    --action) ACTION=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ -n "$INSTANCE" ] && [ -n "$SAVE" ] || { echo "need --instance and --save" >&2; exit 2; }
[ -f "$SAVE" ] || { echo "no save file $SAVE" >&2; exit 2; }
case $ACTION in destroy|stop) ;; *) echo "--action is destroy or stop" >&2; exit 2 ;; esac
LOG=${LOG:-$HOME/.rental-watchdog-$INSTANCE.log}

log() { echo "$(date -u '+%F %T') $*" | tee -a "$LOG"; }
notify() {
  log "NOTIFY $1"
  osascript -e "display notification \"$1\" with title \"vast.ai instance $INSTANCE\"" >/dev/null 2>&1 || true
}
status() {  # prints the instance's actual_status, or "gone"
  $VASTAI show instance "$INSTANCE" --raw 2>/dev/null |
    python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("actual_status") or "unknown")
except Exception: print("gone")'
}

# The SSH address, from vast itself, so the watchdog needs nothing but the instance ID.
URL=$($VASTAI ssh-url "$INSTANCE" 2>/dev/null | tail -1)          # ssh://root@HOST:PORT
HOSTPORT=${URL#ssh://}; USERHOST=${HOSTPORT%:*}; PORT=${HOSTPORT##*:}; HOST=${USERHOST#*@}
[ -n "$HOST" ] && [ -n "$PORT" ] || { log "cannot read ssh-url for $INSTANCE ($URL)"; exit 1; }
SSH_OPTS="-a -o ForwardAgent=no -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 \
-o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -p $PORT"

probe() {  # prints "GPU=<max util %> BUSY=<live registered jobs>", or nothing when unreachable
  # shellcheck disable=SC2086
  $SSH $SSH_OPTS "$USERHOST" '
    g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
    b=0; for f in ~/.rental/busy/*; do [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && b=$((b+1)); done
    echo "GPU=${g:-0} BUSY=$b"' 2>/dev/null | grep '^GPU='
}
local_copy() { pgrep -fl "(rsync|scp|ssh).*$HOST" 2>/dev/null | grep -v -e idle_watchdog -e "$$" | grep -c . ; }

save_all() {  # returns 0 only if every line copied completely (rsync exit 0)
  local remote dir i rc failed=0
  while read -r remote dir; do
    case $remote in ''|\#*) continue ;; esac
    mkdir -p "$dir"
    for i in 1 2 3 4 5; do
      rsync -a --partial --rsh="$SSH $SSH_OPTS" "$USERHOST:$remote" "$dir/" >>"$LOG" 2>&1; rc=$?
      [ $rc -eq 0 ] && { log "saved $remote -> $dir"; break; }
      log "copy of $remote failed (rsync $rc), try $i"
      [ $rc -eq 23 ] && break     # partial transfer or no such file: retrying will not help
      sleep 15
    done
    [ $rc -eq 0 ] || failed=1
  done < "$SAVE"
  return $failed
}
gone() { ! $VASTAI show instances --raw 2>/dev/null | python3 -c 'import json,sys
sys.exit(0 if any(str(i.get("id"))==sys.argv[1] for i in json.load(sys.stdin)) else 1)' "$INSTANCE"; }

log "watching $INSTANCE ($USERHOST:$PORT): $ACTION after $IDLE_MIN idle min, check every ${INTERVAL}s, dry-run=$DRY"
idle_since= warned=0
while :; do
  st=$(status)
  if [ "$st" != running ]; then log "instance is $st; watchdog exits"; exit 0; fi
  p=$(probe); copies=$(local_copy)
  gpu=$(echo "$p" | sed -n 's/^GPU=\([0-9]*\).*/\1/p'); busy=$(echo "$p" | sed -n 's/.*BUSY=\([0-9]*\).*/\1/p')
  now=$(date +%s)
  if [ -n "$p" ] && { [ "${gpu:-0}" -ge "$BUSY_GPU" ] || [ "${busy:-0}" -gt 0 ] || [ "$copies" -gt 0 ]; }; then
    [ -n "$idle_since" ] && log "busy again ($p, local copies $copies)"
    idle_since= warned=0
  else
    [ -z "$idle_since" ] && { idle_since=$now; log "idle starts (${p:-unreachable}, local copies $copies)"; }
    idle=$(( (now - idle_since) / MINUTE ))
    if [ $warned -eq 0 ] && [ $idle -ge $((IDLE_MIN / 2)) ]; then
      notify "Idle $idle min. At $IDLE_MIN min the watchdog saves the results and ${ACTION}s it."; warned=1
    fi
    if [ $idle -ge "$IDLE_MIN" ]; then
      log "idle $idle min (${p:-unreachable})"
      act=$ACTION why=
      if [ -z "$p" ]; then act=stop why="unreachable, nothing copied"; log "$why"
      elif ! save_all; then act=stop why="a copy failed (see $LOG)"
      fi
      [ "$ACTION" = destroy ] && [ $act = stop ] && log "not destroying: $why; stopping instead"
      if [ $DRY -eq 1 ]; then log "DRY-RUN: would $act $INSTANCE"; exit 0; fi
      if [ $act = destroy ]; then
        $VASTAI destroy instance "$INSTANCE" -y >>"$LOG" 2>&1
        sleep $(( MINUTE < 20 ? 1 : 20 ))
        if gone; then notify "Idle $idle min: results saved, instance destroyed. Billing has ended."
        else notify "Idle $idle min: results saved, but the destroy did not take. Check vastai show instances."; fi
      else
        $VASTAI stop instance "$INSTANCE" >>"$LOG" 2>&1
        sleep $(( MINUTE < 20 ? 1 : 20 )); st=$(status)
        notify "Idle $idle min: instance stopped (now $st)${why:+, $why}. Storage bills until it is destroyed."
      fi
      exit 0
    fi
  fi
  sleep "$INTERVAL"
done
