#!/bin/bash
# ============================================================================
# q4k-load.sh - Qwen4-35B-A3B engine deployment for the 3-Spark cluster
#
# Derived from q3k-load.sh, STRICTLY ADDITIVE: nothing in the q3k* stack
# (scripts, containers, ports, HAProxy config, units, caches) is read-modified
# or replaced here. q4k runs beside q3k's files but NEVER beside q3k's
# ENGINES - see the coexistence guard below.
#
# Model: Qwen/Qwen4-35B-A3B-FP8 (fp8 block-quant, ~60.2 GB on disk) in the
#        shared HF cache ~/.cache/huggingface/hub (downloaded to all 3 Sparks).
#        The ngram/PLE table ships as fp8 in this checkpoint (F8_E4M3 +
#        per-block weight_scale) and the fork's ngram loader keeps it fp8 in
#        pinned RAM, dequantizing per lookup - half the pinned footprint of
#        the bf16 checkpoint for ~the same quality.
# Image: sparkrun-eugr-vllm:latest (present on all 3 nodes; same fork family
#        the q3k recipe was built from, without the recipe's sitecustomize patches).
#
# ARCHITECTURE BRIDGE (the one non-obvious launch detail):
#   The checkpoint declares architectures=Qwen4MoeForConditionalGeneration /
#   model_type=qwen4_moe. The fork image registers the SAME model under its
#   pre-release names (Qwen4ExpForConditionalGeneration / qwen4_exp) - fields
#   match one-for-one (ple_layer_ids, ngram_*, hc_*, indexer_*, mtp, ...).
#   vLLM's hf_overrides re-keys model_type BEFORE the _CONFIG_REGISTRY lookup
#   (transformers_utils/config.py), so:
#     --hf-overrides '{"model_type":"qwen4_exp","architectures":["Qwen4ExpForConditionalGeneration"]}'
#   loads the checkpoint on the fork's native Qwen4Exp implementation. No
#   remote code, no patches.
#
# MEMORY (GB10: ONE 121.6 GiB physical pool; "GPU total" = 119.7 GiB):
#   device-side weights (fp8 + bf16 skip-list)  ~ 37 GiB   (32.2 GB F8_E4M3 +
#                                                          6.5 GB not converted)
#   PLE/ngram table -> PINNED HOST RAM          ~ 20 GiB   (VLLM_PLE_CPU_OFFLOAD=1,
#     (16 heads x ~10M rows x 128 dim, fp8        the fork default; pinned =
#      + block scales; ple_layer_ids=[2],        NOT reclaimable page cache)
#      ngram_size=3; stored fp8, dequant @lookup)
#   OS + rest                                   ~  4 GiB
#   activations headroom                        ~  3 GiB
#   ---------------------------------------------- KV budget -> set by KV_BYTES
#   KV_BYTES is set per profile (~24 KiB/token: 10 full-attn layers x
#   2 kv heads x 256 dim x bf16 = 20 KiB + QSA indexer).
#   --gpu-memory-utilization stays 0.01 (q3k's trick): with --kv-cache-memory-
#   bytes set, vLLM sizes KV from that, not from util; the tiny util only
#   needs to pass the startup free-memory check.
#   If pinned allocation ever fails: PLE_CPU_OFFLOAD=0 puts the table on the
#   device instead - then drop KV_BYTES accordingly.
#
# COEXISTENCE: q4k engines need the whole RAM pool. Refuse to launch while any
# qwen38-flash-*/gemma-aux container is running (stop q3k first:
#   ./q3k-load.sh emergency). FORCE_Q4K=1 overrides (you get the OOM you get).
#
# Profiles (per Spark; highload/highload20 use the current 160K tuning):
#   balanced   (default)  4 streams @ 160K ctx   12 total   KV=48g
#   throughput            2 streams @ 160K ctx    6 total   KV=24g
#   highload              3 streams @ 160K ctx    9 total   KV=36g
# Stack selection: Q4K_STACK=stock|fp8-dflash-eager|fp8-dflash-cuda|nvfp4-dflash-cuda
# Env overrides: SEQ_PER_SPARK CTX_TOKENS KV_BYTES MTP_TOKENS GPU_MEM_UTIL
#                PLE_CPU_OFFLOAD ENFORCE_EAGER Q4K_IMAGE MODEL_ID SERVED_NAME
# ============================================================================

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE_FILE="/home/<USER>/.qwen4k_profile"

log()   { echo -e "\033[0;32m[Q4K]\033[0m $*"; }
warn()  { echo -e "\033[1;33m[Q4K !]\033[0m $*"; }
error() { echo -e "\033[0;31m[Q4K x]\033[0m $*"; }

# ----------------------------------------------------------------------------
# Profile selection (mirrors q3k-load.sh: explicit --profile, or inherit the
# deployed one for 'rolling')
# ----------------------------------------------------------------------------
PROFILE="balanced"
Q4K_STACK="${Q4K_STACK:-stock}"
WANT_INHERIT=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile) PROFILE="${2:-}"; shift 2 ;;
        --profile=*) PROFILE="${1#*=}"; shift ;;
        --*) shift ;;
        *) break ;;
    esac
done

case "$PROFILE" in
    balanced)
        SEQ_PER_SPARK="${SEQ_PER_SPARK:-4}"
        CTX_TOKENS="${CTX_TOKENS:-163840}"
        KV_BYTES="${KV_BYTES:-48g}"
        PROFILE_DESC="4 streams/Spark @ 160K ctx (12 total) - everyday default"
        ;;
    throughput)
        SEQ_PER_SPARK="${SEQ_PER_SPARK:-2}"
        CTX_TOKENS="${CTX_TOKENS:-163840}"
        KV_BYTES="${KV_BYTES:-24g}"
        PROFILE_DESC="2 streams/Spark @ 160K ctx (6 total) - long docs, lowest per-stream latency"
        ;;
    highload)
        SEQ_PER_SPARK="${SEQ_PER_SPARK:-3}"
        CTX_TOKENS="${CTX_TOKENS:-163840}"
        KV_BYTES="${KV_BYTES:-36g}"
        PROFILE_DESC="3 streams/Spark @ 160K ctx (9 total) - max concurrency"
        ;;
    highload20)
        # Experimental q3k highload parity: A/B=8 streams, C=4 streams.
        SEQ_PER_SPARK="${SEQ_PER_SPARK:-8}"
        CTX_TOKENS="${CTX_TOKENS:-163840}"
        SPARK_C_SEQS="${SPARK_C_SEQS:-4}"
        KV_BYTES="${KV_BYTES:-48g}"
        PROFILE_DESC="8/8/4 streams @ 160K ctx (20 total) - experimental q3k parity"
        ;;
    *)
        error "Unknown profile: $PROFILE (balanced|throughput|highload|highload20)"
        exit 1
        ;;
esac

SPARK_C_SEQS="${SPARK_C_SEQS:-$SEQ_PER_SPARK}"
TOTAL_STREAMS=$(( SEQ_PER_SPARK * 2 + SPARK_C_SEQS ))

# Tunables (all env-overridable; see MEMORY block in the header)
KV_BYTES="${KV_BYTES:-16g}"
if [[ "$PROFILE" == highload20 && -z "${MTP_TOKENS+x}" ]]; then
    MTP_TOKENS=1
elif [[ "$PROFILE" == highload && -z "${MTP_TOKENS+x}" ]]; then
    MTP_TOKENS=1
else
    MTP_TOKENS="${MTP_TOKENS:-0}"
fi
# Configure the stack-specific target, image, speculative decoder, and cache.
# The optimized stacks use the patched image with QSA/NVFP4 and DFlash2 support.
case "$Q4K_STACK" in
    stock)
        MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
        Q4K_IMAGE="${Q4K_IMAGE:-vllm/vllm-openai:qwen4}"
        Q4K_KV_CACHE_DTYPE="${Q4K_KV_CACHE_DTYPE:-fp8}"
        DRAFTER_ID="${DRAFTER_ID:-}"
        DRAFT_TOKENS="${DRAFT_TOKENS:-0}"
        ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
        GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.01}"
        USE_EXPLICIT_KV_BYTES=1
        ;;
    fp8-dflash-eager|fp8-dflash-cuda|nvfp4-dflash-cuda)
        MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
        DRAFTER_ID="${DRAFTER_ID:-RadixArk/Qwen4-35B-A3B-Dflash2}"
        Q4K_IMAGE="${Q4K_IMAGE:-myllmbox/qwen4-35b-a3b-vllm:v1.1}"
        DRAFT_TOKENS="${DRAFT_TOKENS:-7}"
        Q4K_KV_CACHE_DTYPE="${Q4K_KV_CACHE_DTYPE:-fp8}"
        GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
        BLOCK_SIZE="${BLOCK_SIZE:-1344}"
        MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
        USE_EXPLICIT_KV_BYTES=0
        [[ "$Q4K_STACK" == fp8-dflash-cuda || "$Q4K_STACK" == nvfp4-dflash-cuda ]] && ENFORCE_EAGER="${ENFORCE_EAGER:-0}" || ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
        [[ "$Q4K_STACK" == nvfp4-dflash-cuda ]] && Q4K_KV_CACHE_DTYPE="nvfp4"
        ;;
    *)
        error "Unknown Q4K_STACK: $Q4K_STACK (stock|fp8-dflash-eager|fp8-dflash-cuda|nvfp4-dflash-cuda)"
        exit 1
        ;;
esac
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-1}"  # fork default; 0 = PLE table on device (then KV_BYTES=8g)

# ----------------------------------------------------------------------------
# Cluster + model constants
# ----------------------------------------------------------------------------
SPARK_A_MGMT="<SPARK_A_MGMT>"   # also the control node (this box)
SPARK_B_MGMT="<SPARK_B_MGMT>"
SPARK_C_MGMT="<SPARK_C_MGMT>"
SPARK_A_DATA="<SPARK_A_DATA>"
SPARK_B_DATA="<SPARK_B_DATA>"
SPARK_C_DATA="<SPARK_C_DATA>"

INFERENCE_PORT=8000
SERVED_NAME="${SERVED_NAME:-haiqwen}"
IMAGE="$Q4K_IMAGE"
HF_CACHE="/home/<USER>/.cache/huggingface/hub"
HF_OVERRIDES="${Q4K_HF_OVERRIDES:-}"
CONTAINER_PREFIX="qwen4k"
TARGET_SNAPSHOT=""
DRAFTER_SNAPSHOT=""

# Speculative config JSON (qwen4_exp_mtp is deprecated in this fork; use mtp)
SPEC_CFG=""
if [[ -n "$DRAFTER_ID" ]]; then
    SPEC_CFG="{\"method\":\"dflash\",\"model\":\"__DRAFTER_SNAPSHOT__\",\"num_speculative_tokens\":$DRAFT_TOKENS,\"rejection_sample_method\":\"block\",\"draft_sample_method\":\"probabilistic\",\"kv_cache_dtype\":\"bfloat16\"}"
elif (( MTP_TOKENS > 0 )); then
    SPEC_CFG="{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS}"
fi

# ----------------------------------------------------------------------------
# Coexistence guard - q4k needs the full RAM pool
# ----------------------------------------------------------------------------
q3k_engines_running() {
    local h found=""
    for h in "$SPARK_A_MGMT" "$SPARK_B_MGMT" "$SPARK_C_MGMT"; do
        if ssh -o ConnectTimeout=4 -o BatchMode=yes "$h" \
            "docker ps --format '{{.Names}}' 2>/dev/null | grep -qE 'qwen38-flash|gemma-aux'" 2>/dev/null; then
            found="$found $h"
        fi
    done
    echo "$found"
}

# ----------------------------------------------------------------------------
# Worker launch (one Spark). Same unquoted-heredoc-over-ssh pattern as
# q3k's launch_gemma_aux; JSON payloads travel via exported single-quoted
# vars so the heredoc never interpolates their internals.
# ----------------------------------------------------------------------------
launch_qwen4k_worker() {
    local letter="$1" mgmt="$2" seqs="$3"
    local cname="${CONTAINER_PREFIX}-${letter}"

    ssh -o ConnectTimeout=5 "$mgmt" bash -s <<EOF &
set -u
export NAME="$cname" IMAGE="$IMAGE" MODEL_ID="$MODEL_ID" SERVED_NAME="$SERVED_NAME" \\
       PORT=$INFERENCE_PORT CTX=$CTX_TOKENS SEQS=$seqs GPU_MEM=$GPU_MEM_UTIL \\
       KV_BYTES="$KV_BYTES" PLE_CPU_OFFLOAD=$PLE_CPU_OFFLOAD ENFORCE_EAGER=$ENFORCE_EAGER \\
       HF_OVERRIDES='$HF_OVERRIDES' SPEC_CFG='$SPEC_CFG' Q4K_KV_CACHE_DTYPE='$Q4K_KV_CACHE_DTYPE' INDEXER_KV_DTYPE='$INDEXER_KV_DTYPE' \\
       DRAFTER_ID='$DRAFTER_ID' DRAFT_TOKENS='$DRAFT_TOKENS' BLOCK_SIZE='${BLOCK_SIZE:-}' MAX_BATCHED='${MAX_NUM_BATCHED_TOKENS:-}' USE_EXPLICIT_KV_BYTES=$USE_EXPLICIT_KV_BYTES

docker rm -f "\$NAME" > /dev/null 2>&1 || true

EAGER_FLAG=""
[ "\$ENFORCE_EAGER" = "1" ] && EAGER_FLAG="--enforce-eager"
# Array, NOT a string: a JSON value inside a split string literal would keep
# its literal quotes and fail to parse.
if [ -n "\$SPEC_CFG" ]; then SPEC_ARGS=(--speculative-config "\$SPEC_CFG"); else SPEC_ARGS=(); fi
KV_ARGS=(--kv-cache-dtype "\$Q4K_KV_CACHE_DTYPE" \
         --attention-config "{\"indexer_kv_dtype\":\"\$INDEXER_KV_DTYPE\"}")
HF_ARGS=(); [ -n "\$HF_OVERRIDES" ] && HF_ARGS=(--hf-overrides "\$HF_OVERRIDES")
MODEL_PATH="\$MODEL_ID"
MODEL_CACHE="/root/.cache/huggingface/hub/models--\${MODEL_ID//\//--}/snapshots"
MODEL_PATH="\$(find "\$MODEL_CACHE" -mindepth 1 -maxdepth 1 -type d -print -quit 2>/dev/null || echo "\$MODEL_ID")"
if [ -n "\$DRAFTER_ID" ]; then
    DRAFTER_CACHE="/root/.cache/huggingface/hub/models--\${DRAFTER_ID//\//--}/snapshots"
    DRAFTER_PATH="\$(find "\$DRAFTER_CACHE" -mindepth 1 -maxdepth 1 -type d -print -quit)"
    SPEC_CFG="\${SPEC_CFG//__DRAFTER_SNAPSHOT__/\$DRAFTER_PATH}"
    SPEC_ARGS=(--speculative-config "\$SPEC_CFG")
fi
EXTRA_ARGS=()
[ -n "\$BLOCK_SIZE" ] && EXTRA_ARGS+=(--block-size "\$BLOCK_SIZE")
[ -n "\$MAX_BATCHED" ] && EXTRA_ARGS+=(--max-num-batched-tokens "\$MAX_BATCHED")
[ -n "\$DRAFTER_ID" ] && EXTRA_ARGS+=(--enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
KV_BYTES_ARGS=()
[ "\$USE_EXPLICIT_KV_BYTES" = 1 ] && KV_BYTES_ARGS+=(--kv-cache-memory-bytes "\$KV_BYTES")

docker run -d \\
    --name "\$NAME" \\
    --restart unless-stopped \\
    --gpus all \\
    --network host \\
    --entrypoint vllm \\
    -v $HF_CACHE:/root/.cache/huggingface/hub \\
    -e HF_HUB_OFFLINE=1 \\
    -e VLLM_PLE_CPU_OFFLOAD=\$PLE_CPU_OFFLOAD \\
    "\$IMAGE" serve "\$MODEL_PATH" \\
    --served-model-name "\$SERVED_NAME" \\
    --host 0.0.0.0 --port \$PORT \\
    --max-model-len \$CTX \\
    --max-num-seqs \$SEQS \\
    --gpu-memory-utilization \$GPU_MEM \\
    "\${KV_BYTES_ARGS[@]}" \\
    "\${KV_ARGS[@]}" \\
    --language-model-only \\
    --trust-remote-code \\
    "\${HF_ARGS[@]}" \\
    "\${EXTRA_ARGS[@]}" \$EAGER_FLAG "\${SPEC_ARGS[@]}" \\
    > /dev/null

echo "LAUNCHED \$NAME"
EOF
}


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------
cmd_startup() {
    local stack_desc="$Q4K_STACK"
    [[ "$Q4K_STACK" != stock ]] && stack_desc="$Q4K_STACK drafter=$DRAFTER_ID draft_tokens=$DRAFT_TOKENS"
    log "=== Q4K startup: profile=$PROFILE, stack=$stack_desc, $SEQ_PER_SPARK/$SEQ_PER_SPARK/$SPARK_C_SEQS streams @ $CTX_TOKENS ctx, KV=$KV_BYTES, MTP=$MTP_TOKENS ==="

    local running; running=$(q3k_engines_running)
    if [[ -n "$running" && "${FORCE_Q4K:-0}" != "1" ]]; then
        error "q3k engines still running on:$running"
        error "q4k needs the whole 121 GiB RAM pool. Stop q3k first (./q3k-load.sh emergency),"
        error "or set FORCE_Q4K=1 to override (expect OOM)."
        return 1
    fi
    [[ -n "$running" ]] && warn "FORCE_Q4K=1 set - proceeding beside q3k engines (not supported)."

    # Per-node prerequisites
    local bad=0 entry letter mgmt
    for entry in "A $SPARK_A_MGMT" "B $SPARK_B_MGMT" "C $SPARK_C_MGMT"; do
        read -r letter mgmt <<< "$entry"
        ssh -o ConnectTimeout=4 "$mgmt" "docker image inspect '$IMAGE' > /dev/null 2>&1" 2>/dev/null \
            || { error "  ✗ Spark $letter: image $IMAGE missing"; bad=1; }
        # Derive the cache dir name from MODEL_ID (models--org--repo) so this
        # check can never drift from the model actually being served.
        local cache_dir="$HF_CACHE/models--${MODEL_ID//\//--}"
        ssh -o ConnectTimeout=4 "$mgmt" "test -d '$cache_dir'" 2>/dev/null \
            || { error "  ✗ Spark $letter: model cache $cache_dir missing (run the download first)"; bad=1; }
        if [[ -n "$DRAFTER_ID" ]]; then
            local draft_cache_dir="$HF_CACHE/models--${DRAFTER_ID//\//--}"
            ssh -o ConnectTimeout=4 "$mgmt" "test -d '$draft_cache_dir'" 2>/dev/null \
                || { error "  ✗ Spark $letter: drafter cache $draft_cache_dir missing"; bad=1; }
        fi
    done
    (( bad )) && { error "Fix the nodes above, then re-run."; return 1; }
    log "  ✓ image + model cache present on all 3 Sparks"

    # Record the deployment BEFORE launching (rolling/warmup read it back)
    cat > "$PROFILE_FILE" <<PROF
# Written by q4k-load.sh on $(date '+%Y-%m-%d %H:%M:%S') - profile: $PROFILE
PROFILE=$PROFILE
Q4K_STACK=$Q4K_STACK
PROFILE_DESC="$PROFILE_DESC"
TOTAL_STREAMS=$TOTAL_STREAMS
SEQ_PER_SPARK=$SEQ_PER_SPARK
SPARK_C_SEQS=$SPARK_C_SEQS
CTX_TOKENS=$CTX_TOKENS
KV_BYTES=$KV_BYTES
MTP_TOKENS=$MTP_TOKENS
DRAFT_TOKENS=$DRAFT_TOKENS
MODEL_ID=$MODEL_ID
DRAFTER_ID=$DRAFTER_ID
Q4K_IMAGE=$Q4K_IMAGE
Q4K_KV_CACHE_DTYPE=$Q4K_KV_CACHE_DTYPE
ENFORCE_EAGER=$ENFORCE_EAGER
GPU_MEM_UTIL=$GPU_MEM_UTIL
PLE_CPU_OFFLOAD=$PLE_CPU_OFFLOAD
SERVED_NAME=$SERVED_NAME
INFERENCE_PORT=$INFERENCE_PORT
LB_PORT=4000
PROF
    log "  Wrote $PROFILE_FILE"

    log "Launching q4k engines (parallel)..."
    launch_qwen4k_worker A "$SPARK_A_MGMT" "$SEQ_PER_SPARK"
    launch_qwen4k_worker B "$SPARK_B_MGMT" "$SEQ_PER_SPARK"
    launch_qwen4k_worker C "$SPARK_C_MGMT" "$SPARK_C_SEQS"

    log "=== Engines launched. Check readiness with: ./q4k-check.sh ==="
}

cmd_rolling() {
    # Inherit the deployed profile (same convention as q3k-load.sh rolling).
    source "$PROFILE_FILE" 2>/dev/null || { error "No $PROFILE_FILE - run 'startup --profile X' first."; return 1; }
    log "=== Q4K rolling restart (profile=$PROFILE, $SEQ_PER_SPARK streams/Spark @ $CTX_TOKENS) ==="

    local running; running=$(q3k_engines_running)
    [[ -n "$running" && "${FORCE_Q4K:-0}" != "1" ]] && { error "q3k engines running on:$running - stop q3k first."; return 1; }

    local entry letter mgmt data seqs
    for entry in "A $SPARK_A_MGMT $SPARK_A_DATA $SEQ_PER_SPARK" \
                 "B $SPARK_B_MGMT $SPARK_B_DATA $SEQ_PER_SPARK" \
                 "C $SPARK_C_MGMT $SPARK_C_DATA $SPARK_C_SEQS"; do
        read -r letter mgmt data seqs <<< "$entry"
        log "Relaunching Spark $letter..."
        launch_qwen4k_worker "$letter" "$mgmt" "$seqs" >/dev/null
    done
    log "=== Rolling restart complete ==="
}

cmd_emergency() {
    warn "This removes ALL q4k engine containers on all 3 Sparks (q3k containers untouched)."
    read -r -p "Type 'yes' to confirm: " ans
    [[ "$ans" == "yes" ]] || { log "Aborted."; return 0; }
    local h
    for h in "$SPARK_A_MGMT" "$SPARK_B_MGMT" "$SPARK_C_MGMT"; do
        ssh -o ConnectTimeout=4 "$h" "docker rm -f ${CONTAINER_PREFIX}-A ${CONTAINER_PREFIX}-B ${CONTAINER_PREFIX}-C 2>/dev/null; docker ps -q --filter name=${CONTAINER_PREFIX}- | xargs -r docker stop" 2>/dev/null \
            && log "  ✓ q4k containers removed on $h" \
            || warn "  Could not reach $h"
    done
}

cmd_status() {
    local h entry letter
    for entry in "A $SPARK_A_MGMT $SPARK_A_DATA" "B $SPARK_B_MGMT $SPARK_B_DATA" "C $SPARK_C_MGMT $SPARK_C_DATA"; do
        read -r letter mgmt data <<< "$entry"
        local st served
        st=$(ssh -o ConnectTimeout=4 "$mgmt" "docker ps --filter name=${CONTAINER_PREFIX}- --format '{{.Names}} {{.Status}}'" 2>/dev/null | head -1)
        served=$(curl -s --connect-timeout 2 -m 4 "http://$data:$INFERENCE_PORT/v1/models" 2>/dev/null \
            | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
        log "  Spark $letter: container=[${st:-NONE}] serving=[${served:-no-answer}]"
    done
}

cmd_power() {
    # Same physical machines as q3k-load.sh controls - kept for parity, but
    # note these power off the WHOLE cluster (q3k and q4k live here alike).
    local action="$1" word cmd
    if [[ "$action" == "shutdown" ]]; then word="SHUTDOWN"; cmd="shutdown -h +1"
    else word="REBOOT"; cmd="shutdown -r +1"; fi
    warn "This will $word ALL 3 Sparks (affects q3k too). Type $word to confirm:"
    read -r -p "> " ans
    [[ "$ans" == "$word" ]] || { log "Aborted."; return 0; }
    local h
    for h in "$SPARK_B_MGMT" "$SPARK_C_MGMT" "$SPARK_A_MGMT"; do
        ssh -o ConnectTimeout=4 "$h" "sudo $cmd" 2>/dev/null && log "  $word scheduled on $h" || warn "  $h unreachable"
    done
}

usage() {
    local deployed="(none deployed)"
    [[ -f "$PROFILE_FILE" ]] && deployed=$(grep -m1 PROFILE_DESC= "$PROFILE_FILE" 2>/dev/null | cut -d'"' -f2)
    echo "Q4K (Qwen4-35B-A3B-FP8) engine loader - beside, never instead of q3k"
    echo
    echo "Currently deployed: $deployed"
    echo
    echo "Usage: $0 [--profile balanced|throughput|highload|highload20] {startup|rolling|emergency|status|system-shutdown|system-reboot}"
    echo
    echo "  startup    Launch q4k engines on all 3 Sparks (refuses while q3k engines run)"
    echo "  rolling    Relaunch one Spark at a time using the deployed profile"
    echo "  emergency  Remove all q4k containers (q3k containers untouched)"
    echo "  status     Container + served-name snapshot"
    echo "  highload20 Experimental q3k-parity profile: 8/8/4 streams at 160K context"
    echo
    echo "Stack: Q4K_STACK=stock|fp8-dflash-eager|fp8-dflash-cuda|nvfp4-dflash-cuda (default: stock)"
    echo "Env knobs: SEQ_PER_SPARK CTX_TOKENS KV_BYTES MTP_TOKENS GPU_MEM_UTIL"
    echo "           PLE_CPU_OFFLOAD ENFORCE_EAGER Q4K_IMAGE MODEL_ID SERVED_NAME FORCE_Q4K"
}

case "${1:-}" in
    startup|start)        shift; cmd_startup "$@" ;;
    rolling|restart)      shift; cmd_rolling "$@" ;;
    emergency|stop)       cmd_emergency ;;
    status)               cmd_status ;;
    system-shutdown|poweroff) cmd_power shutdown ;;
    system-reboot|reboot)     cmd_power reboot ;;
    *)                    usage; exit 1 ;;
esac
