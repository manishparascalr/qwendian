# The World's fastest Qwen-dian
## 06 Dec 2026
## Qwen4 benchmark configuration examples

These files are templates only. Replace every angle-bracket placeholder with
local values before use. They intentionally contain no private IP addresses,
usernames, hostnames, mount points, or internal service names.

The examples describe the tested shape: three full-model replicas, 160K
context, three streams per node, NVFP4 KV cache, and DFlash2 draft depth 7.

Before publishing a repository containing real configs, also check shell
history, logs, benchmark JSONL files, generated HAProxy configs, and comments
for addresses, account names, tokens, and filesystem paths.
