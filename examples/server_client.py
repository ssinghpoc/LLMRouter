import httpx

payload = {
    "model": "router",
    "messages": [
        {"role": "user", "content": "Write a concise product update."}
    ],
    "max_tokens": 128,
}

resp = httpx.post("http://localhost:8000/v1/chat/completions", json=payload)
print(resp.status_code)
print(resp.json())
print("routed-model:", resp.headers.get("x-llm-router-model"))
