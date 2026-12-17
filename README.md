# GLM Colab API

Run [Huihui GLM-5.3-Flash GGUF](https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF) on an interactive GPU and connect a desktop client to a streaming API on your computer. The reference A100 setup generated **12.8 tokens/s** with a 32K context. [See the benchmark results](benchmarks.md).

## Start with a coding agent

Copy the entire [setup prompt](GLM-Setup-Prompt.txt) into a coding agent with terminal access. It first asks which tools to connect. Choose Claude Code, OpenCode, T3 Code, another client, or API only. The prompt includes the code and works independently of this repository.

## Set up manually

Use a trusted single-user computer. Local software can call the API without authentication. Requests go to your selected Colab runtime. Keep the services on loopback, avoid sending secrets, and review any tool calls. The model is a modified community release. This project is independent of the model publisher, Google and the client vendors.

1. **Start the model.** Download [GLM-Flash.ipynb](GLM-Flash.ipynb) and upload it to [Colab](https://colab.research.google.com/). Choose an A100 **80 GB** with High-RAM, or a G4 with 96 GB. Check the actual GPU and credit rate before continuing. Allow at least 115 GB free disk for the 109 GB UD-Q2_K_XL files and build. Run the setup and load cells. Leave the optional chat loop idle for API use. The first run downloads weights and compiles llama.cpp. The repository contains no weights.

2. **Install the local adapter.** Run these commands from the cloned repository on a POSIX machine with Python 3.13. Complete Google's login flow for the same account as the notebook.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
colab sessions
```

3. **Connect to the running GPU.** In the first terminal, replace the sample argument below with the endpoint ID printed by the CLI. The adapter depends on the Python interfaces in [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 0.8.0. It never allocates a new machine.

```sh
python interactive.py YOUR_RUNTIME_ID
```

4. **Run the router.** In a second terminal in the repository, run the following.

```sh
. .venv/bin/activate
python router.py
```

5. **Test from a third terminal.** Check for a positive ready count and a generated response. The model listing alone does not check the GPU.

```sh
curl -fsS http://127.0.0.1:8092/health
curl -fsSN http://127.0.0.1:8092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm","messages":[{"role":"user","content":"Say hello."}],"stream":true}'
```

## Client settings

| Setting | Value |
| --- | --- |
| OpenAI Chat Completions base URL | `http://127.0.0.1:8092/v1` |
| Model | `glm` |
| Key if the client requires a value | `local` (placeholder only) |
| Anthropic Messages root | `http://127.0.0.1:8092` |
| Chat Completions output cap | 1,024 tokens |

[Client examples](examples.md) cover curl, Python and Messages. The OpenAI path was tested against a live A100 through OpenCode. The Messages routes have mock coverage only. Verify your llama.cpp build and Claude Code version before relying on them. Responses-only clients need a separate adapter. A remote web app cannot normally reach this loopback service.

For OpenCode v2, inspect [opencode-glm](opencode-glm) and adjust the binary path for your installation. Run `./opencode-glm models --standalone` and select `glm-local/glm`. For T3 Code, use the absolute launcher path in a dedicated OpenCode provider. The [setup prompt](GLM-Setup-Prompt.txt) covers version-specific configuration and rollback.

## How it works

The local router on port 8092 forwards requests to the local Colab adapter on 8093. The adapter uses the authenticated CLI library to run fixed inference requests against llama-server on the GPU VM's loopback port 8091. One runtime handles one request at a time. The browser does not need local network permission.

For local GPU inference, run the same llama-server configuration on your own machine and set [ports.json](ports.json) to `[8091]` instead of running the Colab adapter. For several independently authorized local replicas, list their distinct ports and restart the router. It prefers the least busy server and can retry unavailable replicas before streaming starts. Use one interactive Colab account and follow the [Colab usage rules](https://research.google.com/colaboratory/faq.html).

Keep chat history in the client. Repeat the relevant messages on each request. Matching prefixes can be cached while the model stays loaded. In the optional notebook chat, use `/note TEXT`, `/save`, `/restore` and `/exit`. Downloads contain private plaintext. Never commit them.

## Stop and resume

**The GPU consumes units even when idle.** The reference runtime displayed 13.1 units/hour. Check your rate in Colab. Stop the two local processes with Ctrl+C. Save your work and choose **Runtime → Disconnect and delete runtime** in the notebook to release the GPU and erase its temporary files. Resume with a fresh setup and the new runtime ID.

## Test without a GPU

These tests use temporary loopback servers and require only aiohttp. They cover normal responses, streaming, Messages forwarding, health, invalid input, routing and failover.

```sh
python -m tests.api
python -m tests.test
python -m tests.test_live
```
