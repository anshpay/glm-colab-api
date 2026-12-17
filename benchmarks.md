# A100 tuning

The reference 80 GB A100 uses 13 CPU expert layers, 8 generation threads, 12 prompt threads, a 512-token microbatch and flash attention. Keep the 32,768-token window. On a new VM, the notebook retries with more layers on the CPU if the server fails to load. Use 18 CPU expert layers and remove the thread overrides to return to the original performance settings.

Prompt cache reuse needs a matching prefix. Keep the same T3 thread, model, system prompt and tools when possible. Starting another conversation on the single slot may displace the cache. The initial coding prompt can take minutes. The first streamed token may contain reasoning before visible answer text.

| CPU expert layers | Generation / prompt threads | Microbatch | Short decode tok/s | Longer decode tok/s | Longer prefill tok/s |
|---|---|---:|---:|---:|---:|
| 18 | automatic | 512 | 9.12 | 9.16 | 68.45 |
| 14 | 6 / 12 | 512 | 11.39 | 11.65 | 90.89 |
| 14 | 10 / 10 | 512 | 11.44 | 11.77 | 91.78 |
| 14 | 4 / 6 | 256 | 8.74 | 8.79 | 74.43 |
| 13 | 12 / 12 | 512 | 10.31 | 12.26 | 94.88 |
| 13 | 6 pinned / 12 | 512 | 12.47 | 12.69 | 95.95 |
| 13 | 8 / 10 | 256 | 12.82 | 13.13 | 80.56 |
| 13 | 8 / 12 | 512 | 12.61 | 12.78 | 98.42 |

Single 96-token generations per condition. The longer prompt processed 592 fresh tokens on every run. For the fastest observed decoding with shorter prompts, change the load cell to 10 prompt threads and microbatch 256. The selected setting prioritizes total time for coding prompts.

The two standalone OpenCode smoke tests took 197 and 14 seconds end to end with near-identical prefixes. The first main request evaluated 13,635 tokens. The second main request evaluated only four fresh tokens. Model generation measured 12.78 and 12.72 tokens/s respectively. These are short-answer measurements. Different tools, projects, or edits can invalidate the shared prefix.
