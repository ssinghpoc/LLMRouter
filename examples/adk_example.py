from llm_router.adapters.adk import RouterClient

client = RouterClient(base_url="http://localhost:8000", api_variant="openai")

response = client.chat([
    {"role": "user", "content": "Draft a short email reply."}
])

print(response)
