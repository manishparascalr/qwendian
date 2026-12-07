#!/usr/bin/env bash
# Qwen4-35B keep-warm + Spark C swap gate (q4k-keepwarm.sh)
# Managed by q4k-serve.sh (systemd unit: q4k-keepwarm.service), runs on Spark A.
#
# Mirrors q3k-keepwarm.sh (read that header for the full stall story) with
# q4k-specific addresses:
#  - engines answer on :8000, served name re-probed from
#    /v1/models every cycle so a renamed/reloaded engine is still warmed.
#  - swap gate talks to the SECOND HAProxy instance's admin socket
#    (/run/haproxy-q4k/admin.sock) and gates server qwen4k_inference/spark_c
#    only - the q3k pool on :4000 is never touched from here.
#  - swap thresholds start at q3k's values on purpose, but note the q4k
#    profile is different in kind: the ~20 GiB PLE table (fp8 in the fp8
#    checkpoint) sits in PINNED host RAM (not reclaimable page cache like
#    q3k's mmap'd PLE), so there is simply less reclaimable slack - if the
#    gate starts flapping, RAISE the thresholds (or lower KV_BYTES in the
#    profile) rather than disabling it.
#    gemma-style aux routes do not exist in q4k; nothing else needs gating.
#
# Tunables (env): KEEPWARM_INTERVAL (45 s), SWAP_GATE_INTERVAL (300 s),
# SWAP_GATE_HIGH_MIB (12288), SWAP_GATE_LOW_MIB (10240), STATE_FILE.

set -u

KEEPWARM_INTERVAL="${KEEPWARM_INTERVAL:-45}"
SWAP_GATE_INTERVAL="${SWAP_GATE_INTERVAL:-300}"
SWAP_GATE_HIGH_MIB="${SWAP_GATE_HIGH_MIB:-12288}"
SWAP_GATE_LOW_MIB="${SWAP_GATE_LOW_MIB:-10240}"
STATE_FILE="${STATE_FILE:-/tmp/q4k-keepwarm-gate.state}"

INFERENCE_PORT=8000
SPARK_C_MGMT="<SPARK_C_MGMT>"
ADMIN_SOCK="/run/haproxy-q4k/admin.sock"
SPARKS=("spark_a <SPARK_A_DATA>" "spark_b <SPARK_B_DATA>" "spark_c <SPARK_C_DATA>")

log() { echo "[$(date +'%H:%M:%S')] $*"; }

hap_cmd() {
    # One admin-socket command; socket is root-owned, so via sudo (same
    # pattern as q3k-keepwarm.sh).
    sudo -n python3 - "$ADMIN_SOCK" "$1" <<'PYEOF' 2>/dev/null || true
import socket, sys
s = socket.socket(socket.AF_UNIX)
s.settimeout(2)
s.connect(sys.argv[1])
s.sendall((sys.argv[2] + "\n").encode())
try:
    sys.stdout.write(s.recv(4096).decode(errors="replace"))
except Exception:
    pass
PYEOF
}

warm_cycle() {
    local entry name host served
    for entry in "${SPARKS[@]}"; do
        read -r name host <<< "$entry"
        served=$(curl -s --connect-timeout 2 -m 5 \
            "http://$host:$INFERENCE_PORT/v1/models" 2>/dev/null \
            | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 \
            | sed 's/.*"\([^"]*\)"$/\1/')
        # No answer = engine still loading or down; nothing to warm, no spam.
        [[ -z "$served" ]] && continue
        curl -s -o /dev/null --connect-timeout 2 -m 20 \
            -X POST "http://$host:$INFERENCE_PORT/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "{\"model\":\"$served\",\"messages\":[{\"role\":\"user\",\"content\":\"warm\"}],\"max_tokens\":1}" \
            >/dev/null 2>&1 || true
    done
}

gate_cycle() {
    local used_mib cur desired
    used_mib=$(ssh -o ConnectTimeout=3 -o BatchMode=yes "$SPARK_C_MGMT" \
        'awk "!/^Filename/{print int(\$4/1024)}" /proc/swaps' 2>/dev/null) || {
        log "swap gate: Spark C unreachable, state unchanged"
        return 0
    }
    [[ "$used_mib" =~ ^[0-9]+$ ]] || return 0

    cur=$(cat "$STATE_FILE" 2>/dev/null || echo ready)
    desired="$cur"
    if (( used_mib >= SWAP_GATE_HIGH_MIB )); then
        desired="drain"
    elif (( used_mib <= SWAP_GATE_LOW_MIB )); then
        desired="ready"
    fi
    [[ "$desired" != "$cur" ]] && \
        log "swap gate: Spark C swap ${used_mib} MiB (high ${SWAP_GATE_HIGH_MIB} / low ${SWAP_GATE_LOW_MIB}) -> spark_c $desired"

    # Re-issued every cycle even when unchanged: idempotent, and reasserts the
    # gate after a (q4k-)HAProxy restart reset it to ready.
    hap_cmd "set server qwen4k_inference/spark_c state $desired" >/dev/null
    echo "$desired" > "$STATE_FILE"
}

gate_every=$(( SWAP_GATE_INTERVAL / KEEPWARM_INTERVAL ))
(( gate_every < 1 )) && gate_every=1

log "q4k keep-warm up: ping every ${KEEPWARM_INTERVAL}s, swap gate every $(( gate_every * KEEPWARM_INTERVAL ))s (drain >= ${SWAP_GATE_HIGH_MIB} MiB / ready <= ${SWAP_GATE_LOW_MIB} MiB)"

i=0
while true; do
    warm_cycle
    (( i % gate_every == 0 )) && gate_cycle
    i=$(( i + 1 ))
    sleep "$KEEPWARM_INTERVAL"
done
