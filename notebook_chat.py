from google.colab import files

state = globals().get("state", {"note": "", "turns": []})


def context(state, prompt):
    msgs = [dict(role="user", content=prompt)]
    system = [dict(role="system", content=state["note"])] if state["note"] else []

    def fits(seq):
        rendered = post(
            "/apply-template",
            messages=system + seq,
            chat_template_kwargs={"enable_thinking": False},
        )["prompt"]
        return (
            len(post("/tokenize", content=rendered, parse_special=True)["tokens"])
            <= 7000
        )

    if not fits(msgs):
        raise ValueError("Shorten the note or prompt")
    turns = state["turns"]
    for i in range(len(turns) - 2, -1, -2):
        candidate = turns[i : i + 2] + msgs
        if not fits(candidate):
            break
        msgs = candidate
    print((len(msgs) - 1) // 2, "previous exchanges in context")
    return system + msgs


def checkpoint():
    p = root / "conversation.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False))
    tmp.replace(p)
    return str(p)


print(
    "/save downloads history · /restore imports · /note TEXT pins facts · /exit stops chat only"
)
while True:
    q = input("You > ").strip()
    if not q:
        continue
    try:
        if q == "/exit":
            break
        if q == "/save":
            files.download(checkpoint())
            continue
        if q == "/restore":
            data = json.loads(next(iter(files.upload().values())))
            turns = data["turns"]
            assert (
                isinstance(data["note"], str)
                and isinstance(turns, list)
                and len(turns) % 2 == 0
            )
            assert all(
                set(m) == {"role", "content"}
                and m["role"] == ("user", "assistant")[i % 2]
                and isinstance(m["content"], str)
                for i, m in enumerate(turns)
            )
            state = dict(note=data["note"], turns=turns)
            print("Restored", len(turns) // 2, "exchanges. Pinned:", state["note"])
            checkpoint()
            continue
        if q.startswith("/note "):
            state["note"] = q[6:]
            checkpoint()
            continue
        result = infer(context(state, q))
        answer = result["choices"][0]["message"]["content"]
        if not answer:
            print("Empty response. Try a shorter question.")
            continue
        print(answer)
        state["turns"] += [
            dict(role="user", content=q),
            dict(role="assistant", content=answer),
        ]
        checkpoint()
    except Exception as e:
        print(type(e).__name__, str(e)[:400])
