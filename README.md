# The World's fastest Qwen-dian
### Qwen4 benchmark configuration examples, 06 Dec 2026

We created and customized a 3x DGX Spark Cluster. The three nodes are in a triangle-mesh over connectx7 cables physically. This repo is a summary of our attempts over the past six months to continuously run better and faster. Hopefully, this will be useful to all.

## Evaluating One Qwen After Another 

Over the summer, Qwen 3.6 captured all our attention. On our Three-Node DGX Spark Cluster, it served as an LLM endpoint in many versions. We tried various combinations, and later switched to Qwen3.8. This proved to be initially clunky. It was only when Qwen3.8-flash-next ultrafast came around that it was usable. The best operating version was at 150B parameters, and we're only "reluctantly downgrading" to 35B in Qwen4 now. 

Qwen4-35B-A3B looked promising for a small DGX Spark cluster: a relatively
small active MoE footprint, long-context support, and native speculative
decoding options. The practical question was whether it could beat the older
Qwen3.8-Flash deployment at useful concurrency.

This post summarizes a controlled comparison of Qwen3.8-Flash and several
Qwen4 configurations on three identical DGX Spark nodes. Each node ran a full
model replica and a load balancer distributed requests across the replicas.

## Test setup

- Three identical DGX Spark nodes
- One full model replica per node
- OpenAI-compatible vLLM endpoints behind a private load balancer
- Qwen3.8-Flash highload profile: 20 total streams
- Qwen4 highload profile: 9 total streams, three per node
- Qwen4 context target: 160K tokens for the optimized runs
- Throughput measured in generated tokens per second
- Accuracy measured with an eight-case deterministic workload suite

The stream counts differ because the models have different memory and cache
requirements. Full-cluster aggregate throughput therefore should not be read
as a pure model-vs-model comparison; per-stream throughput and equal-stream
tests are more informative.

## Baseline comparison

| Configuration | Context | Capacity | 1 stream | 4 streams | Full capacity | Per stream | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash highload | 121K | 20 | 49.54 | 160.68 | 322.92 | 22.19 | 8/8 |
| Qwen4 FP8, MTP=0 | 160K | 9 | 25.50 | 77.81 | 176.74 | 23.68 | 6/8 |
| Qwen4 FP8, MTP=1 | 160K | 9 | 41.55 | 117.28 | 211.22 | 30.26 | 6/8 |

The first Qwen4 result was slower in single-stream decode despite its smaller
active parameter count. This pointed to decode overhead—kernel launches,
recurrent state handling, sparse attention/indexer work, and memory traffic—as
the limiting factor rather than simple active-parameter count.

## DFlash2 and NVFP4 results

The next tests used a Qwen4 DFlash2 drafter and CUDA graphs at 160K context.

| Target | Draft depth | 1 stream | 4-stream aggregate | 9-stream aggregate | Per stream | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| FP8 + DFlash2, eager | 7 | 45.81 | 150.15 | 232.60 | 30.98 | 6/8 |
| FP8 + DFlash2, CUDA graphs | 7 | 50.29 | 159.50 | 221.33 | 34.40 | 6/8 |
| NVFP4 + DFlash2, CUDA graphs | 7 | 66.35 | 182.80 | 362.86 | 50.41 | 6/8 |

**_Can we go even higher?_** A tad, since the above numbers are with thermal throttling the clock of the dgx sparks at 2300.

The NVFP4+DFlash2 deployment was the strongest local result. All nine streams
completed successfully. A larger-input run using approximately 4K input tokens
and a 2K output probe measured 64.16 tok/s single-stream and 370.56 tok/s at
full nine-stream capacity. These are the snappiest usable configurations we've been able to achieve.

Note: We've done upto 24 streams (8 per spark). Although aggregated tokenrate climbs 
slightly, and things obviously slow down per-stream basis. They may not seem very responsive and 
only usable for automated agentic tasks as an llm endpoint server. 

## What the results suggest

1. MTP helped Qwen4 substantially, but increasing draft depth was not always
   beneficial. MTP=2 was slower than MTP=1 in the 130K/9-stream comparison.
2. DFlash2 produced a larger single-stream improvement than stock MTP in this
   environment.
3. NVFP4+DFlash2 was the best tested Qwen4 combination at 160K context. Apples-to-apples,
   NVFP4+DFlash2 loses ~1% on accuracy/perplexity/etc. with respect to FP8+DFlash2.
5. Qwen3.8-Flash still achieved the highest measured workload accuracy, 8/8
   versus 6/8 for the Qwen4 runs.
6. Qwen4 had higher per-stream throughput in the optimized run, but the
   configured capacities were different, so aggregate results need context.

## Caveats

The accuracy suite is small and should not be treated as a general model
evaluation. Sampling settings, thinking mode, prompt mix, vLLM version, kernel
build, and draft-token acceptance rates can all change the result. For fair
comparisons, keep temperature, top-p, top-k, reasoning mode, context size,
stream count, and output limits fixed.

Community recipes and reported figures may be useful starting points, but they
should be reproduced on the same hardware and workload before being treated as
local performance expectations.

## Configuration examples

The example files in this directory show the important settings. Replace
every angle-bracket placeholder with local values before use.

- `q4k-highload.env.example` — model, context, stream, KV, and draft settings
- `haproxy-qwen4k.cfg.example` — generic load-balancer structure

The benchmark command used for the larger-input test was:

```bash
python3 q4k-benchmark.py \
  --url http://<load-balancer-host>:<port>/v1 \
  --profile-file <profile-file> \
  --input-tokens 4096 \
  --long-tokens 2000 \
  --repeats 3 \
  --no-scoring
```

The `--input-tokens` option appends deterministic padding to benchmark prompts,
allowing input-size effects to be tested independently from output length.

Before publishing a repository containing real configs, also check shell
history, logs, benchmark JSONL files, generated HAProxy configs, and comments
for addresses, account names, tokens, and filesystem paths.
