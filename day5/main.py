import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from search import hybrid_search


class RAGState(TypedDict):
    question: str
    retrieved_chunks: list[tuple[int, str, float]]   
    answer: str


def create_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    return ChatGroq(api_key=api_key, model="llama-3.1-8b-instant", temperature=0)


def retrieve_node(state: RAGState) -> RAGState:
    """Run hybrid search (BM25 + vector + RRF) to find the most relevant chunks."""
    results = hybrid_search(state["question"], top_k=5)
    return {**state, "retrieved_chunks": results}


def generate_node(state: RAGState) -> RAGState:
    """Send the retrieved chunks + question to the LLM to generate a grounded answer."""
    context = "\n\n".join(
        f"[Chunk {chunk_id}]: {content}" for chunk_id, content, score in state["retrieved_chunks"]
    )

    system_prompt = SystemMessage(
        content=(
            "You are a legal research assistant. Answer the user's question using ONLY "
            "the information in the provided document chunks below. If the chunks don't "
            "contain enough information to answer, say so clearly. Cite chunk numbers when relevant."
        )
    )
    human_prompt = HumanMessage(
        content=f"Document chunks:\n{context}\n\nQuestion: {state['question']}"
    )

    llm = create_llm()
    response = llm.invoke([system_prompt, human_prompt])
    return {**state, "answer": response.content}


def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


if __name__ == "__main__":
    load_dotenv()
    app = build_graph()

    question = "What did the Supreme Court rule about the doctrine of separate but equal?"
    result = app.invoke({"question": question, "retrieved_chunks": [], "answer": ""})

    print(f"Question: {question}\n")
    print(f"Retrieved {len(result['retrieved_chunks'])} chunks:")
    for chunk_id, content, score in result["retrieved_chunks"]:
        print(f"  [id={chunk_id}] score={score:.5f}")

    print(f"\nAnswer:\n{result['answer']}")