#!/bin/bash
# Qwen4-35B-FP8 Cluster Health Check (q4k)
# Verifies: q4k-load.sh model containers, q4k-serve.sh HAProxy (:4000), q4k-warmup.sh readiness
# Architecture: 3 independent DGX Sparks, each with a full fp8 model instance (not tensor-parallel)
#
# Mirrors q3k-check.sh with q4k addresses and a deliberately smaller surface:
# the q4k stack is a plain text pool - no gemma/whisper aux, no params
# adapter (so no /v1/messages relay test), no scoring, no tier split. The
# q3k stack on :4000/:8000 is never probed from here.
#
# Profiles (from q4k-load.sh --profile):
# | Profile     | SEQS (A/B/C) | TOTAL_STREAMS | CONTEXT_TOKENS | KV_BYTES | maxconn (A/B/C) |
# | balanced    | 4/4/4        | 12            | 160K           | 48g      | 4/4/4           |
# | throughput  | 2/2/2        | 6             | 160K           | 24g      | 2/2/2           |
# | highload    | 3/3/3        | 9             | 160K           | 36g      | 3/3/3           |
# (pool maxconn is rewritten by q4k-serve.sh at deploy from the profile's slot
#  counts - the shipped cfg file carries highload's numbers)
#
# GPU: NVIDIA GB10 (no discrete VRAM - nvidia-smi memory counters read N/A;
#      util% is meaningless here, power draw ~43 W idle is the honest signal)
# HAProxy: q4k instance, Spark A (:4000), leastconn to 3 backends on :8000
#
# Usage: ./q4k-check.sh [timeout_seconds]
#   timeout_seconds: per-HTTP-request timeout for METADATA probes (default 60).
#   Generation probes carry a built-in 180 s floor (see INF_TIMEOUT below).
#
# Tests:
#   - q4k HAProxy load balancer health (:4000)
#   - Direct vLLM containers on each Spark (:8000) + busy/free slot counts
#   - Inference capability test (model: haiqwen)
#   - Engine flag drift: container Cmd/Env vs the deployed profile
#     (--kv-cache-memory-bytes, --max-num-seqs, --speculative-config,
#      VLLM_PLE_CPU_OFFLOAD) - a stale engine after a profile change is the
#     most common q4k failure mode, since load.sh only rewrites the profile
#     file it just wrote.
#   - Docker container status, GPU telemetry, swap report
#   - LB server states via the q4k admin socket (warn-only)

set -euo pipefail

# ============================================================================
# CLUSTER CONFIGURATION (matches q4k-load.sh)
# ============================================================================

SPARK_A_MGMT="<SPARK_A_MGMT>"
SPARK_B_MGMT="<SPARK_B_MGMT>"
SPARK_C_MGMT="<SPARK_C_MGMT>"

SPARK_A="<SPARK_A_DATA>"
SPARK_B="<SPARK_B_DATA>"
SPARK_C="<SPARK_C_DATA>"

INFERENCE_PORT=8000
HAPROXY_PORT=4000
HAPROXY_HOST="<SPARK_A_MGMT>"

CONTAINER_PREFIX="qwen4k"
ADMIN_SOCK="/run/haproxy-q4k/admin.sock"

# Load profile (set by q4k-load.sh startup)
if [[ -f /home/<USER>/.qwen4k_profile ]]; then
    source /home/<USER>/.qwen4k_profile
    PROFILE_INFO="$PROFILE: $PROFILE_DESC"
else
    PROFILE_INFO="Profile: [Unknown - not deployed]"
fi
SERVED_NAME="${SERVED_NAME:-haiqwen}"
SEQ_PER_SPARK="${SEQ_PER_SPARK:-0}"
SPARK_C_SEQS="${SPARK_C_SEQS:-$SEQ_PER_SPARK}"
PROFILE_NAME="${PROFILE:-unknown}"
KV_BYTES="${KV_BYTES:-16g}"
MTP_TOKENS="${MTP_TOKENS:-1}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-1}"
# Summary display only (recomputed, not trusted from the file).
TOTAL_STREAMS=$((SEQ_PER_SPARK * 2 + SPARK_C_SEQS))
[[ "$TOTAL_STREAMS" -gt 0 ]] 2>/dev/null || TOTAL_STREAMS=12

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

# ============================================================================
# HEALTH CHECK
# ============================================================================

BASE_URL="http://$HAPROXY_HOST:$HAPROXY_PORT"
TIMEOUT="${1:-60}"

python3 - "$TIMEOUT" "$BASE_URL" "$PROFILE_INFO" "$SEQ_PER_SPARK" "$SPARK_C_SEQS" "$SERVED_NAME" << 'PYTHON_EOF'
import urllib.request, json, sys, time, re

timeout = int(sys.argv[1])
# Engine-reaching probes get a built-in FLOOR of 180 s (same lesson as q3k):
# a saturated pool legitimately queues even a 10-token generation behind
# long-context streams - the 60 s CLI default would read that as "Inference
# failed". The floor only applies to probes that wait on GENERATION; metadata
# probes (/v1/models etc.) still use the CLI timeout so a down node is
# detected fast.
INF_TIMEOUT = max(timeout, 180)
base_url = sys.argv[2]
profile_info = sys.argv[3]
slots_ab = int(sys.argv[4]) if sys.argv[4].isdigit() else 0
slots_c = int(sys.argv[5]) if sys.argv[5].isdigit() else slots_ab
served_name = sys.argv[6]

# Spark endpoints (data network IPs, q4k vLLM port 8000) with per-spark slot
# counts. Single pool: every Spark serves the same name.
sparks = [
    ("Spark A", "<SPARK_A_DATA>", 8000, slots_ab),
    ("Spark B", "<SPARK_B_DATA>", 8000, slots_ab),
    ("Spark C", "<SPARK_C_DATA>", 8000, slots_c),
]

def get_json(url, name=""):
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
            return json.loads(r.read()), None
    except Exception as e:
        return None, str(e)

def get_text(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
            return r.read().decode('utf-8'), None
    except Exception as e:
        return None, str(e)

def get_busy_count(ip, port):
    """Get active request count from vLLM /metrics (Prometheus gauges)"""
    text, err = get_text(f"http://{ip}:{port}/metrics")
    if err or not text:
        return None
    busy = 0
    for metric in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
        m = re.search(rf'^{re.escape(metric)}\{{[^}}]*\}}\s+([\d.]+)', text, re.M)
        if m:
            busy += int(float(m.group(1)))
    return busy

def check_spark_health(spark_name, ip, port, slots):
    """Check if a Spark's vLLM container responds, its served model name,
    and count busy/free slots"""
    models_url = f"http://{ip}:{port}/v1/models"
    models_data, models_err = get_json(models_url, spark_name)
    is_healthy = models_data is not None and not models_err

    model_id = None
    if is_healthy:
        try:
            model_id = models_data['data'][0].get('id')
        except (KeyError, IndexError, TypeError):
            model_id = None

    busy = None
    free = None
    if is_healthy:
        busy = get_busy_count(ip, port)
        if busy is not None and slots:
            free = max(0, slots - busy)

    return spark_name, is_healthy, models_err, busy, free, model_id

def wait_for_sparks(sparks, timeout_per_retry=timeout, max_retries=6):
    """Wait for all Sparks to become healthy with retry logic"""
    retry = 0

    while retry < max_retries:
        healthy_count = 0
        spark_results = []

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(check_spark_health, *spark): spark for spark in sparks}
            for future in as_completed(futures):
                spark_name, ok, err, busy, free, model_id = future.result()
                spark_results.append((spark_name, ok, err, busy, free, model_id))
                if ok:
                    healthy_count += 1

        if healthy_count == len(sparks):
            return spark_results, healthy_count

        retry += 1
        if retry < max_retries:
            print(f"  Waiting for vLLM containers... ({healthy_count}/{len(sparks)} healthy, retry {retry}/{max_retries})")
            time.sleep(5)

    return spark_results, healthy_count

def check_haproxy():
    """Check q4k HAProxy health via /v1/models endpoint"""
    url = f"{base_url}/v1/models"
    data, err = get_json(url, "HAProxy")
    return data, err

def test_inference(model):
    """Test inference through HAProxy with a simple prompt"""
    url = f"{base_url}/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 10,
        "temperature": 0.3
    }).encode('utf-8')

    try:
        req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=INF_TIMEOUT) as r:
            resp = json.loads(r.read())
            return True, resp.get('choices', [{}])[0].get('message', {}).get('content', '?')
    except Exception as e:
        return False, str(e)

from concurrent.futures import ThreadPoolExecutor, as_completed

start = time.time()

print(f"\n╔═════════════════════════════════════════════╗")
print(f"║  q4k Cluster Health Check                   ║")
print(f"║  {profile_info:<39} ║")
print(f"╚═════════════════════════════════════════════╝")

# 1. Check HAProxy
print(f"\n[1/4] q4k HAProxy status ({base_url})...")
haproxy_data, haproxy_err = check_haproxy()
if haproxy_err:
    print(f"  ✗ HAProxy NOT responding: {haproxy_err}")
    haproxy_ok = False
else:
    try:
        if 'data' in haproxy_data and len(haproxy_data['data']) > 0:
            model_id = haproxy_data['data'][0].get('id', served_name)
            print(f"  ✓ HAProxy responding with model: {model_id}")
            haproxy_ok = True
        else:
            print(f"  ✗ HAProxy responding but no models available")
            haproxy_ok = False
    except:
        print(f"  ✗ HAProxy response parsing failed")
        haproxy_ok = False

# 2. Check all 3 Sparks with retry logic
print(f"\n[2/4] vLLM containers on Sparks (direct on data network :8000)...")
spark_results, healthy_count = wait_for_sparks(sparks, timeout, max_retries=12)

slots_by_name = {name: slots for name, _, _, slots in sparks}
total_slots = slots_ab * 2 + slots_c

for spark_name, ok, err, busy, free, model_id in spark_results:
    status = "✓" if ok else "✗"
    # Single pool: a node serving a DIFFERENT name is the anomaly worth tagging
    tag = f" [{model_id}]" if model_id and model_id != served_name else ""
    slots = slots_by_name.get(spark_name, slots_ab)
    if ok:
        if busy is not None and free is not None:
            print(f"  {status} {spark_name}{tag}: {free} free, {busy} busy ({slots} slots)")
        elif busy is not None:
            print(f"  {status} {spark_name}{tag}: {busy} busy (slot total unknown - profile missing)")
        else:
            print(f"  {status} {spark_name}{tag}: vLLM container healthy (metrics unavailable)")
    else:
        print(f"  {status} {spark_name}: failed - {err}")

spark_results.sort(key=lambda r: r[0])
total_busy = sum(b for _, ok, _, b, _, _ in spark_results if ok and b is not None)
total_free = sum(f for _, ok, _, _, f, _ in spark_results if ok and f is not None)
if slots_ab:
    print(f"  → {healthy_count}/3 Sparks responding | {total_free} free, {total_busy} busy ({total_slots} total slots)")
else:
    print(f"  → {healthy_count}/3 Sparks responding | {total_busy} busy")

# 3. Test inference through HAProxy
print(f"\n[3/4] Inference test (HAProxy → backends)...")
inf_ok, inf_result = test_inference(served_name)
if inf_ok:
    print(f"  ✓ Inference successful (model: {served_name})")
    if inf_result and len(str(inf_result)) > 0:
        print(f"  Response: {str(inf_result)[:60]}")
    else:
        print(f"  (empty response)")
else:
    print(f"  ✗ Inference failed (model: {served_name}): {inf_result}")

# 4. Summary
elapsed = time.time() - start
print(f"\n[4/4] Summary")
print(f"  Time: {elapsed:.1f}s")
print(f"  HAProxy (:4000): {'✓ healthy' if haproxy_ok else '✗ down'}")
print(f"  Sparks vLLM (:8000): {healthy_count}/3 responding")
if slots_ab:
    print(f"  Capacity: {total_free} free, {total_busy} busy ({total_slots} slots"
          f" = {slots_ab}×2 A/B + {slots_c} C)")
else:
    print(f"  Capacity: {total_busy} busy (slot total unknown - profile missing)")
print(f"  Inference: {'✓ working' if inf_ok else '✗ failed'}")

core_ok = (haproxy_ok and inf_ok) or (healthy_count == 3 and inf_ok)
if core_ok:
    if haproxy_ok:
        print(f"\n✓ Cluster READY (via HAProxy)")
    else:
        print(f"\n✓ Cluster READY (all Sparks + inference)")
    sys.exit(0)
else:
    print(f"\n⚠ Cluster has issues (HAProxy: {haproxy_ok}, Inference: {inf_ok}, Sparks: {healthy_count}/3)")
    sys.exit(1)
PYTHON_EOF

# ============================================================================
# GPU TELEMETRY
# ============================================================================
echo ""
echo "╔═════════════════════════════════════════════╗"
echo "║  GPU Telemetry (Temp, Clock, Power Draw)   ║"
echo "╚═════════════════════════════════════════════╝"

for spark_info in "A:$SPARK_A_MGMT" "B:$SPARK_B_MGMT" "C:$SPARK_C_MGMT"; do
    IFS=: read -r label host <<< "$spark_info"
    echo ""
    echo "Spark $label ($host):"
    ssh -o ConnectTimeout=5 -o BatchMode=yes "$host" "nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.gr,power.draw --format=csv" 2>/dev/null | tail -1 || echo "  ✗ GPU telemetry unavailable"
done

# ============================================================================
# DOCKER CONTAINER STATUS (q4k-load.sh containers)
# ============================================================================
echo ""
echo "╔═════════════════════════════════════════════╗"
echo "║  Docker Container Status (q4k-load.sh)     ║"
echo "╚═════════════════════════════════════════════╝"

for spark_info in "A:$SPARK_A_MGMT" "B:$SPARK_B_MGMT" "C:$SPARK_C_MGMT"; do
    IFS=: read -r label host <<< "$spark_info"
    echo ""
    echo "Spark $label ($host):"
    ssh -o ConnectTimeout=5 -o BatchMode=yes "$host" "docker ps --filter name=$CONTAINER_PREFIX --format 'table {{.Names}}\t{{.Status}}'" 2>/dev/null || echo "  ✗ Docker status unavailable"
done

# ============================================================================
# SWAP REPORT (what the q4k-keepwarm.sh swap gate is currently seeing; C is
# drained from the pool above its threshold - see q4k-keepwarm.sh header for
# why q4k has less reclaimable slack than q3k: pinned fp8 PLE table)
# ============================================================================
echo ""
echo "╔═════════════════════════════════════════════╗"
echo "║  Swap (keep-warm gate telemetry)           ║"
echo "╚═════════════════════════════════════════════╝"
for spark_info in "A:$SPARK_A_MGMT" "B:$SPARK_B_MGMT" "C:$SPARK_C_MGMT"; do
    IFS=: read -r label host <<< "$spark_info"
    used=$(ssh -o ConnectTimeout=3 -o BatchMode=yes "$host" \
        'awk "!/^Filename/{print int(\$4/1024)\" MiB\"}" /proc/swaps' 2>/dev/null) \
        || used="unreachable"
    echo "  Swap Spark $label: $used"
done

# ============================================================================
# LB SERVER STATES (q4k admin socket; warn-only - the python checks above
# already decide readiness, this just shows WHY a node is out of rotation)
# ============================================================================
echo ""
echo "╔═════════════════════════════════════════════╗"
echo "║  LB Server States (:4000 admin socket)     ║"
echo "╚═════════════════════════════════════════════╝"
if [[ -S "$ADMIN_SOCK" ]]; then
    sudo -n python3 - "$ADMIN_SOCK" <<'PYEOF' 2>/dev/null \
        || echo "  ⚠ admin socket present but not readable (sudo -n?)"
import socket, sys
s = socket.socket(socket.AF_UNIX)
s.settimeout(2)
s.connect(sys.argv[1])
s.sendall(b"show servers state qwen4k_inference\n")
out = b""
try:
    while True:
        chunk = s.recv(4096)
        if not chunk:
            break
        out += chunk
except Exception:
    pass
lines = out.decode(errors="replace").splitlines()
# "show servers state" lines: <be_id> <be_name> <srv_id> <srv_name> <srv_ip>
# <srv_port> <srv_op_state> ...; op_state 17 = active(UP), others = DOWN.
for ln in lines:
    f = ln.split()
    if len(f) >= 7 and f[3].startswith("spark_"):
        state = "UP" if f[6] == "17" else f"DOWN(op {f[6]})"
        print(f"  {f[3]} ({f[4]}:{f[5]}): {state}")
PYEOF
else
    echo "  ℹ q4k HAProxy not running (no admin socket at $ADMIN_SOCK)"
fi

# ============================================================================
# ENGINE FLAG DRIFT (docker Cmd/Env vs the deployed profile)
# A stale engine after a profile change is q4k's most common failure mode:
# q4k-load.sh only rewrites what it just launched, so a hand-edited profile
# file or a partially-failed startup leaves containers disagreeing with it.
# Client-set per-request params always win over baked flags; this is about
# the baked ones.
# ============================================================================
echo ""
echo "╔═════════════════════════════════════════════╗"
echo "║  Engine Flag Drift (Cmd/Env vs profile)    ║"
echo "╚═════════════════════════════════════════════╝"

# Determine what the deployed stack expects (stack selector written by q4k-load.sh).
Q4K_STACK="${Q4K_STACK:-stock}"
DRAFTER_ID="${DRAFTER_ID:-}"
DRAFT_TOKENS="${DRAFT_TOKENS:-0}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"

# Build the expected speculative-config string from the profile.
# stock:              MTP when MTP_TOKENS>0, else none
# fp8-dflash-*:       dflash drafter (path resolved at launch, matched loosely)
# nvfp4-dflash-*:     same
EXPECT_SPEC=""
EXPECT_KV_BYTES_FLAG=1  # 1 = must find --kv-cache-memory-bytes, 0 = must NOT (dflash uses gpu-util)
if [[ "$Q4K_STACK" == stock ]]; then
    if [[ "$MTP_TOKENS" =~ ^[0-9]+$ ]] && (( MTP_TOKENS > 0 )); then
        EXPECT_SPEC="{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS}"
    fi
else
    # dflash stacks: drafter path is resolved inside the container; match method+tokens only
    EXPECT_SPEC_METHOD="dflash"
    EXPECT_KV_BYTES_FLAG=0
fi

for spark_info in "A:$SPARK_A_MGMT:$SEQ_PER_SPARK" "B:$SPARK_B_MGMT:$SEQ_PER_SPARK" "C:$SPARK_C_MGMT:$SPARK_C_SEQS"; do
    IFS=: read -r label host want_seqs <<< "$spark_info"
    expected_name="${CONTAINER_PREFIX}-${label}"
    cmd="$(ssh -o ConnectTimeout=5 -o BatchMode=yes "$host" "docker inspect -f '{{.Config.Env}} {{.Cmd}}' $expected_name 2>/dev/null" 2>/dev/null || true)"
    actual_name="$expected_name"
    if [[ -z "$cmd" ]]; then
        # Fall back: find any running qwen4k-* container and inspect it
        actual_name="$(ssh -o ConnectTimeout=5 -o BatchMode=yes "$host" \
            "docker ps --filter name=${CONTAINER_PREFIX}- --format '{{.Names}}' 2>/dev/null | head -1" 2>/dev/null || true)"
        if [[ -n "$actual_name" ]]; then
            cmd="$(ssh -o ConnectTimeout=5 -o BatchMode=yes "$host" \
                "docker inspect -f '{{.Config.Env}} {{.Cmd}}' '$actual_name' 2>/dev/null" 2>/dev/null || true)"
        fi
    fi
    if [[ -z "$cmd" ]]; then
        echo "  Spark $label: ✗ no ${CONTAINER_PREFIX}-* container found (deploy: q4k-load.sh --profile $PROFILE_NAME startup)"
        continue
    fi
    name_note=""
    [[ "$actual_name" != "$expected_name" ]] && name_note=" [container=$actual_name, expected=$expected_name — rename with q4k-load.sh rolling]"
    drift=""

    # KV allocation: stock uses --kv-cache-memory-bytes; dflash uses --gpu-memory-utilization
    if [[ "$EXPECT_KV_BYTES_FLAG" -eq 1 ]]; then
        got_kv="$(grep -oE -- '--kv-cache-memory-bytes [0-9]+[kmg]?' <<<"$cmd" | head -1 | awk '{print $2}')" || true
        [[ -n "$got_kv" && "$got_kv" != "$KV_BYTES" ]] && drift+=" kv-cache=$got_kv(want $KV_BYTES)"
        [[ -z "$got_kv" ]] && drift+=" kv-cache=MISSING(want $KV_BYTES)"
    else
        got_kv="$(grep -oE -- '--kv-cache-memory-bytes [0-9]+[kmg]?' <<<"$cmd" | head -1 | awk '{print $2}')" || true
        [[ -n "$got_kv" ]] && drift+=" kv-cache-memory-bytes=$got_kv(want gpu-memory-utilization for $Q4K_STACK)"
    fi

    got_seqs="$(grep -oE -- '--max-num-seqs [0-9]+' <<<"$cmd" | head -1 | awk '{print $2}')" || true
    [[ "$got_seqs" != "$want_seqs" ]] && drift+=" max-num-seqs=${got_seqs:-MISSING}(want $want_seqs)"

    # Speculative config: stock checks full JSON equality; dflash checks method field only
    got_spec="$(grep -oE -- '--speculative-config \{[^}]*\}' <<<"$cmd" | head -1 | sed 's/--speculative-config //')" || true
    if [[ "$Q4K_STACK" == stock ]]; then
        if [[ -n "$EXPECT_SPEC" && "$got_spec" != "$EXPECT_SPEC" ]]; then
            drift+=" spec=${got_spec:-MISSING}(want $EXPECT_SPEC)"
        elif [[ -z "$EXPECT_SPEC" && -n "$got_spec" ]]; then
            drift+=" spec=$got_spec(want none)"
        fi
    else
        # dflash: must have \"method\":\"dflash\" and num_speculative_tokens=$DRAFT_TOKENS
        if ! grep -q '"method":"dflash"' <<<"$got_spec" 2>/dev/null; then
            drift+=" spec-method=${got_spec:-MISSING}(want dflash)"
        elif [[ -n "$DRAFT_TOKENS" ]] && ! grep -q "\"num_speculative_tokens\":$DRAFT_TOKENS" <<<"$got_spec" 2>/dev/null; then
            drift+=" spec-tokens(want num_speculative_tokens=$DRAFT_TOKENS)"
        fi
    fi

    # eager flag: stock and fp8-dflash-eager expect --enforce-eager; cuda stacks do not
    got_eager="$(grep -oE -- '--enforce-eager' <<<"$cmd" | head -1)" || true
    if [[ "$ENFORCE_EAGER" == "1" && -z "$got_eager" ]]; then
        drift+=" enforce-eager=MISSING(want --enforce-eager)"
    elif [[ "$ENFORCE_EAGER" == "0" && -n "$got_eager" ]]; then
        drift+=" enforce-eager=present(want CUDA-graphs, no --enforce-eager)"
    fi

    got_ple="$(grep -oE 'VLLM_PLE_CPU_OFFLOAD=[0-9]+' <<<"$cmd" | head -1 | cut -d= -f2)" || true
    [[ "${got_ple:-1}" != "$PLE_CPU_OFFLOAD" ]] && drift+=" PLE_offload=${got_ple:-1}(want $PLE_CPU_OFFLOAD)"

    if [[ -z "$drift" ]]; then
        echo "  Spark $label: ✓ engine matches profile (stack=$Q4K_STACK, seqs=$want_seqs, PLE_offload=$PLE_CPU_OFFLOAD)$name_note"
    else
        echo "  Spark $label: ⚠ DRIFT:$drift$name_note"
        echo "            stale engine - redeploy: Q4K_STACK=$Q4K_STACK q4k-load.sh --profile $PROFILE_NAME startup (or rolling)"
    fi
done

# ============================================================================
# ENDPOINT SUMMARY
# ============================================================================
echo ""
echo "╔═════════════════════════════════════════════╗"
echo "║  Cluster Architecture (q4k)                ║"
echo "╚═════════════════════════════════════════════╝"
echo ""
echo "Managed by q4k-load.sh:"
echo "  - vLLM containers on 3 Sparks (model: $SERVED_NAME, port: $INFERENCE_PORT)"
echo "  - model: Qwen/Qwen4-35B-A3B-FP8 (fp8 block-quant, ~20 GiB pinned PLE table)"
echo ""
echo "Managed by q4k-serve.sh:"
echo "  - SECOND HAProxy instance (:$HAPROXY_PORT) with leastconn to 3 vLLM backends"
echo "  - keep-warm + Spark C swap gate daemon (q4k-keepwarm)"
echo "  - q3k stack (:4000/:8000, adapters, whisper/gemma) runs beside this, untouched"
echo ""
echo "Prepared by q4k-warmup.sh:"
echo "  - Warms up Triton kernel cache ($TOTAL_STREAMS concurrent streams × 10 tokens)"
echo ""
echo "Backend Sparks (data network):"
echo "  - Spark A ($SPARK_A:$INFERENCE_PORT)"
echo "  - Spark B ($SPARK_B:$INFERENCE_PORT)"
echo "  - Spark C ($SPARK_C:$INFERENCE_PORT)"
echo ""
echo "Architecture: Independent instances (Data Parallel DP3, not tensor-parallel)"
echo "  - Each Spark loads the full Qwen4-35B-A3B-FP8 model (60.2 GB on disk)"
echo "  - Unified-RAM hold per Spark: weights + KV_BYTES=$KV_BYTES + 20 GiB pinned PLE"
