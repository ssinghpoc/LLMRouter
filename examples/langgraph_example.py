from llm_router.adapters.langgraph import make_langgraph_chat_model

# Requires: langchain-openai and langgraph
llm = make_langgraph_chat_model(base_url="http://localhost:8000", api_key="", model="router")

# Example usage inside a LangGraph node
# def node(state):
#     response = llm.invoke("Summarize this message")
#     return {"summary": response.content}

print(llm)
