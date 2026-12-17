## Client examples

Use these on the same computer as the router. Change the port if setup selected a different one.

```bash
curl -fsS http://127.0.0.1:8092/health
curl -fsS http://127.0.0.1:8092/v1/models
curl -fsSN http://127.0.0.1:8092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm","messages":[{"role":"user","content":"List the first 20 primes."}],"max_tokens":512,"stream":true}'
```

Python with the openai package installed in the client environment

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8092/v1", api_key="local",
                timeout=650, max_retries=0)
messages = [{"role":"user","content":"Remember the word tulip. Reply OK."}]
reply = client.chat.completions.create(model="glm", messages=messages, max_tokens=512)
answer = reply.choices[0].message.content
assert answer
messages.extend([{"role":"assistant","content":answer},
                 {"role":"user","content":"Which word did I ask you to remember?"}])
for part in client.chat.completions.create(model="glm", messages=messages,
                                           max_tokens=512, stream=True):
    if part.choices:
        print(part.choices[0].delta.content or "", end="", flush=True)
print()
```

Anthropic Messages check for Claude Code or other Messages clients

```bash
curl -fsSN http://127.0.0.1:8092/v1/messages \
  -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"glm","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"Reply GLM_OK."}]}'
```
