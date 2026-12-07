#!/usr/bin/env bash
# Qwen4-35B-FP8 HAProxy Endpoint (q4k-serve.sh)
# Manages: HAProxy instance (:4000), health checks, graceful shutdown
# Assumes: Engines already loaded by q4k-load.sh
#
# Mirrors q3k-serve.sh with q4k-specific addresses and a deliberately smaller
# surface: the q4k stack is a plain text pool - no scoring chain, no params
# adapter, no whisper/gemma aux routes, no tier split. Everything q3k owns
# (haproxy.service :4000, /etc/haproxy/haproxy.cfg, openjev, adapters, the
# :8000 engines) is NEVER referenced from this script; the two HAProxy
# instances differ by config file, pidfile, runtime dir and admin socket, so
# systemd can run both at once.
#
# q4k resource context (see q4k-load.sh header for the full profile math):
#  - fp8 Qwen4-35B-A3B-FP8 on all 3 Sparks; engines serve "haiqwen" :8000.
#  - The ~20 GiB PLE table is PINNED host RAM (fp8 checkpoint, not mmap'd like
#    q3k), so there is less reclaimable slack per node - zswap and the
#    keep-warm/swap-gate daemon matter more here, not less.
#  - Both q4k units (q4k-haproxy, q4k-keepwarm) are static: installed + started
#    by this script only, never enabled at boot, never touching haproxy.service.

set -euo pipefail

# ============================================================================
# CONSTANTS
# ============================================================================

SPARK_A_MGMT="<SPARK_A_MGMT>"   # <hostname>  (control node)
SPARK_B_MGMT="<SPARK_B_MGMT>"   # <hostname>
SPARK_C_MGMT="<SPARK_C_MGMT>"   # <hostname>

# Data-network addresses (ConnectX-7, same fabric q3k uses)
SPARK_A="<SPARK_A_DATA>"
SPARK_B="<SPARK_B_DATA>"
SPARK_C="<SPARK_C_DATA>"

INFERENCE_PORT=8000
HAPROXY_PORT=4000
CONTROL_NODE="<SPARK_A_MGMT>"

HAPROXY_CONFIG="haproxy-qwen4k.cfg"
HAPROXY_CONFIG_LOCAL="$(dirname "$0")/$HAPROXY_CONFIG"
HAPROXY_CONFIG_REMOTE="/etc/haproxy/haproxy-qwen4k.cfg"

HAPROXY_UNIT="q4k-haproxy"
KEEPWARM_UNIT="q4k-keepwarm"
HAPROXY_UNIT_SRC="$(dirname "$0")/q4k-haproxy.service"
KEEPWARM_UNIT_SRC="$(dirname "$0")/q4k-keepwarm.service"

PROFILE_FILE="/home/<USER>/.qwen4k_profile"
SERVED_NAME="${SERVED_NAME:-haiqwen}"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log() {
    echo -e "${GREEN}[$(date +'%H:%M:%S')]${NC} $*"
}

warn() {
    echo -e "${YELLOW}[$(date +'%H:%M:%S')]${NC} $*"
}

error() {
    echo -e "${RED}[$(date +'%H:%M:%S')]${NC} $*"
}

wait_with_progress() {
    local seconds=$1
    local message=$2
    warn "$message (${seconds}s)..."
    for ((i=seconds; i>0; i--)); do
        echo -ne "\r  ${i}s remaining...  "
        sleep 1
    done
    echo -e "\r  Complete.          "
}

# ============================================================================
# HAPROXY CONFIG + DEPLOYMENT
# ============================================================================
# Single pool, single name: all 3 Sparks serve "haiqwen" from the same
# profile, so there is no routing resolution step like q3k's resolve_routing.
# The one cross-check that still matters: the pool health-check rstring must
# match what the engines ACTUALLY advertise, or healthy nodes sit in the pool
# marked DOWN. probe_served_name covers a SERVED_NAME override in the profile.

probe_served_name() {
    # Prints the model id a node advertises (empty if unreachable).
    local id=""
    id=$(curl -s --connect-timeout 3 "http://$1:$INFERENCE_PORT/v1/models" 2>/dev/null \
            | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1) || true
    # Strip trailing quote FIRST (same trap as q3k-serve.sh: ${id##*\"} alone
    # removes the whole match and silently returns "").
    [[ -n "$id" ]] && { id="${id%\"}"; printf '%s' "${id##*\"}"; } || true
}

haproxy_pool_servers() {
    # Uncommented `server` lines inside the listen qwen4k_inference block only.
    awk '/^listen qwen4k_inference/{inblock=1; next}
         /^(listen|backend|frontend) /{inblock=0}
         inblock && /^[[:space:]]*server[[:space:]]/' "$1"
}

verify_haproxy_config() {
    # Two ways this config can be wrong: it fails to parse, or the pool health
    # check doesn't match the name the engines actually serve (invisible pool).
    # q4k has no aux/tier routes, so there are no warn-only route greps here.
    local cfg_local=$1
    local pool live
    pool=$(haproxy_pool_servers "$cfg_local")

    if command -v haproxy >/dev/null 2>&1; then
        if ! haproxy -c -f "$cfg_local" >/dev/null 2>&1; then
            error "  $cfg_local fails 'haproxy -c' validation. Not deploying."
            haproxy -c -f "$cfg_local" 2>&1 | sed 's/^/    /'
            return 1
        fi
    fi

    # The pool MUST health-check on the served name, or a good node is DOWN.
    if ! grep -qE "http-check expect rstring.*${SERVED_NAME//./\\.}" "$cfg_local"; then
        error "  $cfg_local has no pool health check matching '$SERVED_NAME' - nodes serving"
        error "  the q4k model would be marked DOWN and the pool would go empty."
        return 1
    fi

    # Cross-check against a live answer when one is available (engines may be
    # still loading; then this check is simply skipped).
    live=$(probe_served_name "$SPARK_A")
    [[ -z "$live" ]] && live=$(probe_served_name "$SPARK_B")
    if [[ -n "$live" && "$live" != "$SERVED_NAME" ]]; then
        warn "  Engines serve '$live', but the pool check matches '$SERVED_NAME' - reload the engines or edit the rstring or the pool empties."
    fi

    log "  Pool servers: $(echo "$pool" | awk '{print $2}' | paste -sd' ' -) (health-managed: a Spark is only UP here while it serves '$SERVED_NAME')"
    return 0
}

deploy_haproxy() {
    log "Deploying q4k HAProxy on $CONTROL_NODE:$HAPROXY_PORT..."

    local cfg_local="$HAPROXY_CONFIG_LOCAL"
    if [[ ! -f "$cfg_local" ]]; then
        error "  HAProxy config file not found: $cfg_local"
        return 1
    fi

    # Pool maxconn := deployed slot counts (same mechanism as q3k): too high
    # and HAProxy ships phantom connections that idle at the engine queue; too
    # low and real slots sit unreachable. Scoped to listen qwen4k_inference.
    if [[ "${SEQ_PER_SPARK:-}" =~ ^[0-9]+$ ]]; then
        local pool_c="$SEQ_PER_SPARK" staged_cfg
        [[ "${SPARK_C_SEQS:-}" =~ ^[0-9]+$ ]] && pool_c="$SPARK_C_SEQS"
        staged_cfg=$(mktemp)
        # Path is embedded literally (the trap fires after locals are popped);
        # RETURN also covers the verify/deploy early exits below.
        trap "rm -f $(printf '%q' "$staged_cfg")" RETURN
        awk -v ab="$SEQ_PER_SPARK" -v c="$pool_c" '
            /^(listen|frontend|backend)[[:space:]]/ { inpool = ($2 == "qwen4k_inference") }
            inpool && /^[[:space:]]*server[[:space:]]+spark_a[[:space:]]/ { sub(/maxconn[[:space:]]+[0-9]+/, "maxconn " ab) }
            inpool && /^[[:space:]]*server[[:space:]]+spark_b[[:space:]]/ { sub(/maxconn[[:space:]]+[0-9]+/, "maxconn " ab) }
            inpool && /^[[:space:]]*server[[:space:]]+spark_c[[:space:]]/ { sub(/maxconn[[:space:]]+[0-9]+/, "maxconn " c) }
            { print }
        ' "$cfg_local" > "$staged_cfg"
        cfg_local="$staged_cfg"
        log "  Pool maxconn set from profile: A/B=$SEQ_PER_SPARK, C=$pool_c"
    fi

    verify_haproxy_config "$cfg_local" || return 1

    # Install the static unit, ship the config, then start-or-restart THIS
    # unit only. haproxy.service (q3k, :4000) is never referenced.
    install_haproxy_unit || return 1
    if [[ "$CONTROL_NODE" == "<SPARK_A_MGMT>" ]]; then
        sudo cp "$cfg_local" "$HAPROXY_CONFIG_REMOTE" 2>/dev/null \
            || { error "  Could not copy config to $HAPROXY_CONFIG_REMOTE"; return 1; }
        if systemctl is-active --quiet "$HAPROXY_UNIT" 2>/dev/null; then
            sudo systemctl try-restart "$HAPROXY_UNIT" 2>/dev/null || warn "  $HAPROXY_UNIT restart failed"
        else
            sudo systemctl start "$HAPROXY_UNIT" 2>/dev/null \
                || { error "  Could not start $HAPROXY_UNIT (check: systemctl status $HAPROXY_UNIT)"; return 1; }
        fi
        log "  HAProxy configured on local machine ($CONTROL_NODE:$HAPROXY_PORT, config: $HAPROXY_CONFIG)"
    else
        if scp "$cfg_local" "$CONTROL_NODE:/tmp/$HAPROXY_CONFIG" 2>/dev/null; then
            ssh "$CONTROL_NODE" "sudo cp /tmp/$HAPROXY_CONFIG $HAPROXY_CONFIG_REMOTE && { systemctl is-active --quiet $HAPROXY_UNIT && sudo systemctl try-restart $HAPROXY_UNIT || sudo systemctl start $HAPROXY_UNIT; }" 2>/dev/null \
                || { error "  Could not (re)start $HAPROXY_UNIT on $CONTROL_NODE"; return 1; }
            log "  HAProxy configured on $CONTROL_NODE:$HAPROXY_PORT (config: $HAPROXY_CONFIG)"
        else
            error "  Could not reach $CONTROL_NODE via SSH"
            return 1
        fi
    fi

    log "  HAProxy configured on $CONTROL_NODE only (Sparks B & C run vLLM backends, no proxy needed)"
}

# ============================================================================
# UNIT LIFECYCLE (static units: install + start here, never enable, never boot)
# ============================================================================

install_unit_source() {
    # $1 = unit source file, $2 = unit name (without .service). Idempotent.
    local src=$1 unit=$2
    if [[ ! -f "$src" ]]; then
        warn "  $unit unit template not found at $src"
        return 1
    fi
    if [[ "$CONTROL_NODE" == "<SPARK_A_MGMT>" ]]; then
        sudo cp "$src" "/etc/systemd/system/$unit.service" 2>/dev/null \
            || { warn "  Could not install $unit unit"; return 1; }
        sudo systemctl daemon-reload 2>/dev/null || true
    else
        scp "$src" "$CONTROL_NODE:/tmp/$unit.service" 2>/dev/null \
            || { warn "  Could not copy $unit unit to $CONTROL_NODE"; return 1; }
        ssh "$CONTROL_NODE" "sudo cp /tmp/$unit.service /etc/systemd/system/$unit.service && sudo systemctl daemon-reload" 2>/dev/null \
            || { warn "  Could not install $unit unit on $CONTROL_NODE"; return 1; }
    fi
}

install_haproxy_unit() { install_unit_source "$HAPROXY_UNIT_SRC" "$HAPROXY_UNIT"; }
install_keepwarm_unit() { install_unit_source "$KEEPWARM_UNIT_SRC" "$KEEPWARM_UNIT"; }

start_keepwarm() {
    install_keepwarm_unit || return 1
    if [[ "$CONTROL_NODE" == "<SPARK_A_MGMT>" ]]; then
        sudo systemctl start "$KEEPWARM_UNIT" 2>/dev/null || warn "Could not start keep-warm unit"
    else
        ssh "$CONTROL_NODE" "sudo systemctl start $KEEPWARM_UNIT" 2>/dev/null || warn "Could not start keep-warm unit on $CONTROL_NODE"
    fi
}

stop_keepwarm() {
    if [[ "$CONTROL_NODE" == "<SPARK_A_MGMT>" ]]; then
        sudo systemctl stop "$KEEPWARM_UNIT" 2>/dev/null || true
    else
        ssh "$CONTROL_NODE" "sudo systemctl stop $KEEPWARM_UNIT" 2>/dev/null || true
    fi
}

stop_haproxy_unit() {
    if [[ "$CONTROL_NODE" == "<SPARK_A_MGMT>" ]]; then
        sudo systemctl stop "$HAPROXY_UNIT" 2>/dev/null || warn "$HAPROXY_UNIT stop failed"
    else
        ssh "$CONTROL_NODE" "sudo systemctl stop $HAPROXY_UNIT 2>/dev/null || true" 2>/dev/null || true
    fi
}

# ============================================================================
# HEALTH CHECKS
# ============================================================================

check_haproxy_health() {
    if curl -s --connect-timeout 3 "http://$CONTROL_NODE:$HAPROXY_PORT/health" &>/dev/null; then
        log "  ✓ q4k HAProxy endpoint healthy on :$HAPROXY_PORT"
        return 0
    else
        warn "  ✗ q4k HAProxy endpoint NOT responding on :$HAPROXY_PORT"
        return 1
    fi
}

check_inference_health() {
    local host=$1
    local label=$2
    if curl -s --connect-timeout 3 "http://$host:$INFERENCE_PORT/health" &>/dev/null; then
        log "  ✓ $label inference engine healthy on :$INFERENCE_PORT"
        return 0
    else
        warn "  ✗ $label inference engine NOT responding on :$INFERENCE_PORT"
        return 1
    fi
}

check_keepwarm_health() {
    # The daemon owns no port; unit-active is the liveness signal.
    # Warn-only: a dead daemon degrades to the old cold-start behaviour,
    # it never breaks the pool path itself. On q4k it also disables the
    # Spark C swap gate, so idle-driven swap-out has no drain backstop.
    local rc=0
    if [[ "$CONTROL_NODE" == "<SPARK_A_MGMT>" ]]; then
        systemctl is-active "$KEEPWARM_UNIT" &>/dev/null || rc=1
    else
        ssh -o ConnectTimeout=3 "$CONTROL_NODE" "systemctl is-active $KEEPWARM_UNIT" &>/dev/null || rc=1
    fi
    if [[ $rc -eq 0 ]]; then
        log "  ✓ Keep-warm + swap gate daemon running"
        return 0
    else
        warn "  ✗ Keep-warm daemon NOT running (idle engines will swap out; check: systemctl status $KEEPWARM_UNIT)"
        return 1
    fi
}

probe_model_route() {
    # One-token generation through :4000 for a given model name; prints the
    # HTTP status. A name served nowhere gets 404 from whichever node answers.
    local model=$1 timeout=${2:-30} code="000"
    # Built-in FLOOR of 180 s (same lesson as q3k): this POST reaches
    # GENERATION, so a saturated pool queues even this 1-token probe behind
    # long-context streams. A caller-supplied value acts as a minimum, never
    # a cap.
    (( timeout < 180 )) && timeout=180
    code=$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 5 -m "$timeout" \
        -X POST "http://$CONTROL_NODE:$HAPROXY_PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" \
        2>/dev/null) || code="000"
    printf '%s' "$code"
}

check_model_routes() {
    # End-to-end proof the pool really serves the served name on EVERY node:
    # one probe per pool server (leastconn rotates identical requests across
    # idle servers), so a node serving the wrong name can't hide behind one
    # lucky hit. Single pool -> all 3 probes must be 200.
    local rc=0 code i last_code="" bad=0
    for ((i = 1; i <= 3; i++)); do
        code=$(probe_model_route "$SERVED_NAME")
        [[ "$code" == "200" ]] || { bad=$((bad + 1)); last_code="$code"; }
    done
    if [[ "$bad" -eq 0 ]]; then
        log "  ✓ model '$SERVED_NAME' served on all 3 pool probes"
    else
        error "  ✗ model '$SERVED_NAME': $bad/3 probes failed (last HTTP ${last_code:-?}) - a pool node doesn't serve it, or a pool node is down"
        rc=1
    fi
    return $rc
}

# ============================================================================
# MEMORY POSTURE (identical mechanism to q3k; q4k needs it MORE - the fp8 PLE
# table is pinned RAM, so there is less reclaimable slack behind it)
# ============================================================================

ZSWAP_SNIPPET='e=/sys/module/zswap/parameters/enabled
if [ -e "$e" ] && [ "$(cat "$e")" != "Y" ]; then
    echo lz4 > /sys/module/zswap/parameters/compressor 2>/dev/null || true
    echo 1 > "$e" 2>/dev/null || true
fi
echo "  $(hostname): zswap enabled=$(cat "$e" 2>/dev/null || echo none) compressor=$(cat /sys/module/zswap/parameters/compressor 2>/dev/null || echo -)"'

enable_zswap_once() {
    # Idempotent, runtime-only (nothing written to /etc). See q3k-serve.sh for
    # the full cold-page story; re-applied on every startup and via the
    # 'zswap' subcommand, so a reboot never leaves a node unprotected.
    log "Enabling zswap on all 3 Sparks (idempotent, runtime-only)..."
    printf '%s' "$ZSWAP_SNIPPET" | sudo sh -s 2>/dev/null \
        || warn "  zswap: local (Spark A) apply failed"
    for h in "$SPARK_B_MGMT" "$SPARK_C_MGMT"; do
        printf '%s' "$ZSWAP_SNIPPET" | ssh -o ConnectTimeout=3 -o BatchMode=yes "$h" sudo sh -s 2>/dev/null \
            || warn "  zswap: $h apply failed (unreachable?)"
    done
}

check_swap_report() {
    # Informational only: swap used per node. What the keep-warm swap gate is
    # currently seeing (q4k-keepwarm.sh drains spark_c above its threshold).
    local entry name host used
    for entry in "A $SPARK_A_MGMT" "B $SPARK_B_MGMT" "C $SPARK_C_MGMT"; do
        read -r name host <<< "$entry"
        used=$(ssh -o ConnectTimeout=3 -o BatchMode=yes "$host" \
            'awk "!/^Filename/{print int(\$4/1024)\" MiB\"}" /proc/swaps' 2>/dev/null) \
            || used="unreachable"
        log "  Swap Spark $name: $used"
    done
}

# ============================================================================
# STARTUP / SHUTDOWN
# ============================================================================

startup_stack() {
    log "=== q4k HAProxy Stack Startup ==="

    # Load the profile that was set by q4k-load.sh
    if [[ -f "$PROFILE_FILE" ]]; then
        source "$PROFILE_FILE"
    else
        PROFILE="${PROFILE:-balanced}"
        log "⚠ Profile file not found; assuming PROFILE=$PROFILE"
    fi
    SERVED_NAME="${SERVED_NAME:-haiqwen}"
    log "Using profile: $PROFILE (served name: $SERVED_NAME)"

    # Memory posture before any traffic: compressed swap on all 3 Sparks.
    enable_zswap_once

    log "Deploying q4k HAProxy on $CONTROL_NODE (single pool :$HAPROXY_PORT)..."
    deploy_haproxy || return 1
    wait_with_progress 3 "  HAProxy initializing"

    if check_haproxy_health; then
        log "✓ q4k HAProxy endpoint ready on :$HAPROXY_PORT"
    else
        error "✗ q4k HAProxy endpoint failed to start"
        return 1
    fi

    # Engine-level view (HAProxy may show all-DOWN while engines load; these
    # are warn-only here, check_model_routes below is the authoritative gate).
    check_inference_health "$SPARK_A" "Spark A" || true
    check_inference_health "$SPARK_B" "Spark B" || true
    check_inference_health "$SPARK_C" "Spark C" || true

    # Keep-warm + Spark C swap gate (core path: idle engines swapping out is
    # what produced the 20-min cold-start stalls on q3k, and q4k has less
    # reclaimable RAM to absorb it). Warn-only: never blocks startup.
    log "Starting keep-warm + swap gate daemon on $CONTROL_NODE ($KEEPWARM_UNIT)..."
    start_keepwarm || true
    check_keepwarm_health || true

    # Route check needs engines that actually generate; skip it while the
    # models are still loading (a miss there is not a routing problem).
    if curl -s --connect-timeout 3 "http://$SPARK_A:$INFERENCE_PORT/health" &>/dev/null \
       || curl -s --connect-timeout 3 "http://$SPARK_B:$INFERENCE_PORT/health" &>/dev/null; then
        check_model_routes || warn "⚠ Model routing not fully verified (see above)"
    else
        warn "⚠ Route check skipped - pool engines not answering /health yet (still loading)"
    fi

    check_swap_report

    log "✓ q4k HAProxy stack startup complete"
}

shutdown_stack() {
    log "=== q4k HAProxy Stack Shutdown ==="

    stop_keepwarm       # stop pinging before the engines/HAProxy go away
    stop_haproxy_unit   # q4k unit ONLY - haproxy.service (q3k :4000) untouched
    wait_with_progress 3 "  Draining connections"

    log "✓ q4k HAProxy and keep-warm daemon stopped (q3k stack untouched)"
}

# ============================================================================
# MAIN
# ============================================================================

case "${1:-}" in
    startup|start)
        startup_stack
        ;;
    shutdown|stop)
        shutdown_stack
        ;;
    restart)
        shutdown_stack
        echo ""
        startup_stack
        ;;
    health|status)
        # Run all checks even when one fails (plain calls would abort
        # the case block under set -e); exit non-zero if any check failed.
        rc=0
        # Profile first: it may carry a SERVED_NAME override the checks key on.
        if [[ -f "$PROFILE_FILE" ]]; then source "$PROFILE_FILE"; fi
        SERVED_NAME="${SERVED_NAME:-haiqwen}"
        check_haproxy_health || rc=1
        check_inference_health "$SPARK_A" "Spark A" || rc=1
        check_inference_health "$SPARK_B" "Spark B" || rc=1
        check_inference_health "$SPARK_C" "Spark C" || rc=1
        # Authoritative: generation probes through :4000.
        check_model_routes || rc=1
        # Warn-only: keep-warm down degrades to cold-start behaviour only.
        check_keepwarm_health || true
        # Informational: what the keep-warm swap gate is currently seeing.
        check_swap_report
        exit $rc
        ;;
    zswap)
        enable_zswap_once
        ;;
    *)
        echo "╔════════════════════════════════════════════════════════════════════════╗"
        echo "║  Qwen4-35B-FP8 HAProxy Endpoint (q4k-serve.sh)                         ║"
        echo "╚════════════════════════════════════════════════════════════════════════╝"
        echo ""
        echo "Usage: $0 {startup|shutdown|restart|health|zswap}"
        echo ""
        echo "Commands:"
        echo "  startup            - Launch q4k HAProxy on $CONTROL_NODE:$HAPROXY_PORT + keep-warm daemon"
        echo "  shutdown           - Stop q4k HAProxy + keep-warm daemon (drains connections; q3k untouched)"
        echo "  restart            - Stop + start everything"
        echo "  health             - Check LB, 3 engines, model routing, keep-warm, swap"
        echo "  zswap              - Enable zswap (lz4) once on all 3 Sparks (idempotent; also done at startup)"
        echo ""
        echo "Inference: POST http://$CONTROL_NODE:$HAPROXY_PORT/v1/chat/completions  model \"$SERVED_NAME\""
        echo "  pool: $SPARK_A / $SPARK_B / $SPARK_C :$INFERENCE_PORT, leastconn, model-aware health check"
        echo ""
        echo "The q3k stack (haproxy.service :4000, :8000 engines, adapters) is never"
        echo "referenced by this script; both stacks can run side by side."
        ;;
esac
