#!/bin/bash
# Warm up Triton/compile paths by firing concurrent requests matching the deployed q4k profile.
# (enforce-eager builds skip CUDA-graph capture, but the Triton kernels and the
#  PLE UVA lookup path still warm the same way as q3k.)

PROFILE_FILE="/home/<USER>/.qwen4k_profile"
SEQ_PER_SPARK=4
TOTAL_STREAMS=12
LB_PORT=4000
SERVED_NAME="haiqwen"

if [[ -f "$PROFILE_FILE" ]]; then
    source "$PROFILE_FILE"
    # Recompute from slot counts; a stale TOTAL_STREAMS in an old profile file
    # must not shrink the warmup (same lesson as q3k-warmup.sh).
    SPARK_C_SEQS="${SPARK_C_SEQS:-$SEQ_PER_SPARK}"
    TOTAL_STREAMS=$(( SEQ_PER_SPARK * 2 + SPARK_C_SEQS ))
    LB_PORT="${LB_PORT:-4000}"
    SERVED_NAME="${SERVED_NAME:-haiqwen}"
fi

python3 - <<EOF
import requests, time
from concurrent.futures import ThreadPoolExecutor

API_URL = "http://<SPARK_A_MGMT>:$LB_PORT/v1/chat/completions"
TOTAL_STREAMS = $TOTAL_STREAMS
MODEL = "$SERVED_NAME"

def warmup(i):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "test"}],
        "max_tokens": 10
    }
    try:
        requests.post(API_URL, json=payload, timeout=60)
    except:
        pass

print(f"Warming up q4k ({TOTAL_STREAMS} concurrent streams x 10 tokens via :$LB_PORT)...")
with ThreadPoolExecutor(max_workers=TOTAL_STREAMS) as ex:
    list(ex.map(warmup, range(TOTAL_STREAMS)))
print("q4k cache warmed")
EOF
