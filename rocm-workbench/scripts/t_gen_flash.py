import json, time, urllib.request
U = "http://127.0.0.1:8013/v1/chat/completions"
def chat(msgs, max_tokens=512, **kw):
    body = {"model": "flash", "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, **kw}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    dt = time.time() - t
    m = r["choices"][0]["message"]
    return m, r["usage"], dt
tests = [
    ("capital", "What is the capital of Mauritius? Answer in one word.", lambda s: "port louis" in s.lower().replace("-", " ")),
    ("math", "Compute 17*23. Reply with only the number.", lambda s: "391" in s),
    ("code", "Write a Python function is_prime(n). Only code.", lambda s: "def is_prime" in s),
    ("fact", "Which company makes the Instinct MI300X GPU? One word.", lambda s: "amd" in s.lower()),
]
ok = 0
for name, q, chk in tests:
    m, u, dt = chat([{"role": "user", "content": q}])
    c = m.get("content") or ""
    rs = m.get("reasoning_content") or m.get("reasoning") or ""
    good = chk(c)
    ok += good
    print(f"== {name} pass={good} tokens={u['completion_tokens']} {u['completion_tokens']/dt:.1f} tok/s")
    print("reasoning:", rs[:200].replace("\n", " "))
    print("content:", c[:400])
# long context needle test (exercises sparse indexer / paged MQA decode)
filler = " ".join(f"Line {i}: the weather was mild and nothing happened." for i in range(1500))
needle = "The secret code word is PAMPLEMOUSSE-42."
doc = filler[: len(filler)//2] + " " + needle + " " + filler[len(filler)//2:]
m, u, dt = chat([{"role": "user", "content": doc + "\n\nWhat is the secret code word? Reply with just it."}], max_tokens=1024)
c = m.get("content") or ""
print(f"== needle prompt_tokens={u['prompt_tokens']} pass={'PAMPLEMOUSSE-42' in c} content={c[:200]!r}")
ok += "PAMPLEMOUSSE-42" in c
# throughput: one long generation
m, u, dt = chat([{"role": "user", "content": "Write a 600-word story about a lighthouse keeper."}], max_tokens=1200)
print(f"== story tokens={u['completion_tokens']} {u['completion_tokens']/dt:.1f} tok/s (incl. prefill)")
print((m.get("content") or "")[:600])
print(f"PASSED {ok}/5")
# tool call
body={"model":"flash","messages":[{"role":"user","content":"What's the weather in Munich?"}],"temperature":0,"max_tokens":512,
 "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto"}
r=json.load(urllib.request.urlopen(urllib.request.Request(U,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600))
print("== tool_calls", json.dumps(r["choices"][0]["message"].get("tool_calls"))[:300])
