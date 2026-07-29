from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import PipelineState


def build_graph():
    graph = StateGraph(PipelineState)

    graph.add_node("normalize_input", nodes.normalize_input)
    graph.add_node("structure_detector", nodes.structure_detector)
    graph.add_node("extractor", nodes.extractor)
    graph.add_node("validator", nodes.validator)
    graph.add_node("finalize_result", nodes.finalize_result)
    graph.add_node("flag_for_review", nodes.flag_for_review)

    graph.add_edge(START, "normalize_input")
    graph.add_edge("normalize_input", "structure_detector")
    graph.add_edge("structure_detector", "extractor")
    graph.add_edge("extractor", "validator")
    graph.add_conditional_edges(
        "validator",
        nodes.route_on_confidence,
        {"finalize_result": "finalize_result", "flag_for_review": "flag_for_review"},
    )
    graph.add_edge("finalize_result", END)
    graph.add_edge("flag_for_review", END)

    return graph.compile()


def run_pipeline(raw_input: bytes | str) -> dict:
    app = build_graph()
    final_state = app.invoke({"raw_input": raw_input})

    return {
        "document_type": final_state["document_type"],
        "input_type": final_state["input_type"],
        "extracted_fields": final_state["extracted_fields"],
        "confidence_score": final_state["confidence_score"],
        "validation_notes": final_state["validation_notes"],
        "status": final_state["status"],
    }
