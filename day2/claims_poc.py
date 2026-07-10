"""
Claims Processing LangGraph POC
================================

What is real vs mocked
----------------------
- Real:
  - Graph orchestration via LangGraph `StateGraph`
  - LLM-backed routing, evidence validation, query reformulation, extraction,
    confidence scoring, response drafting, and grounding checks
  - Step-by-step console logging for each node
- Mocked:
  - Retrieval is a fake "hybrid search + RRF" implementation that returns
    synthesized policy/claim evidence with fake relevance scores.
  - Image analysis is simulated text-only output; no image files are loaded.
  - Human review decisions are simulated for demo purposes.

How to swap in real retrieval or image analysis later
-----------------------------------------------------
- Replace `retrieval_agent` with a real hybrid retriever that accepts
  `state["current_query"]` and returns ranked evidence records in the same shape.
- Replace `image_analysis` with a real OCR / vision pipeline that returns textual
  evidence records compatible with `evidence_validation` and `extraction_agent`.
- Keep the state keys stable so the rest of the graph does not need to change.

Retry cap behavior
------------------
- Both retry loops share the same `retry_count`.
- Any attempt to loop back to `retrieval_agent` increments or checks the shared
  counter.
- Once `retry_count` reaches `MAX_RETRIES`, the graph forces a transition to
  `human_escalation` with reason `"max retries exceeded"`.

Tuning knobs
------------
- Change `MODEL_NAME` to swap the Groq-hosted model.
- Change `CONFIDENCE_THRESHOLD` to make auto-response vs human review stricter or looser.
- Change `MAX_RETRIES` to adjust the shared retry cap.

Run:
    python claims_poc.py
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

MODEL_NAME = "openai/gpt-oss-120b"
CONFIDENCE_THRESHOLD = 0.75
MAX_RETRIES = 2
RANDOM_SEED = 7
GRAPH_DIAGRAM_PATH = Path("graph_diagram.mmd")


class ClaimState(TypedDict, total=False):
    raw_input: str
    current_query: str
    route: Literal["text", "image", "unknown"]
    route_rationale: str
    evidence: list[dict[str, Any]]
    evidence_validation_result: Literal["sufficient", "insufficient"]
    evidence_validation_reasoning: str
    reformulation_reason: str
    extracted_fields: dict[str, Any]
    confidence_score: float
    confidence_reasoning: str
    retry_count: int
    final_output: dict[str, Any]
    visited_nodes: list[str]
    sample_id: str
    sample_label: str
    expected_route: str
    expected_evidence_path: str
    expected_confidence_path: str
    expected_human_review_action: str
    expected_final_outcome: str
    last_retry_source: str
    pending_escalation_reason: str
    human_review_decision: str
    human_review_reason: str
    grounded: bool
    grounding_reasoning: str
    drafted_response: str


SAMPLES: list[ClaimState] = [
    {
        "sample_id": "text_high_confidence",
        "sample_label": "Clean text claim -> auto response",
        "raw_input": (
            "Claim #CLM-20481. Policy POL-77331. My parked 2021 Honda Accord was "
            "rear-ended on June 14, 2026 in Austin. Repair estimate is $2,480 for "
            "rear bumper and trunk damage. Please process the auto claim."
        ),
        "current_query": (
            "Claim #CLM-20481 policy POL-77331 parked Honda Accord rear-ended on June 14, 2026 "
            "repair estimate $2,480 rear bumper trunk damage"
        ),
        "retry_count": 0,
        "visited_nodes": [],
        "expected_route": "text",
        "expected_evidence_path": "sufficient",
        "expected_confidence_path": "high",
        "expected_human_review_action": "approve_as_is",
        "expected_final_outcome": "auto_responded",
    },
    {
        "sample_id": "text_reformulation_success",
        "sample_label": "Insufficient evidence once -> reformulate -> success",
        "raw_input": (
            "I need help with a claim for water damage at home after a pipe burst in "
            "my kitchen last Saturday. I think the claim number is 8821, but I am "
            "not sure. Can you review what applies?"
        ),
        "current_query": "water damage kitchen pipe burst claim 8821 policy coverage",
        "retry_count": 0,
        "visited_nodes": [],
        "expected_route": "text",
        "expected_evidence_path": "insufficient_then_sufficient",
        "expected_confidence_path": "high",
        "expected_human_review_action": "approve_as_is",
        "expected_final_outcome": "auto_responded",
    },
    {
        "sample_id": "text_low_confidence_human_review",
        "sample_label": "Low confidence -> human review approves as-is",
        "raw_input": (
            "Claim request: my motorcycle tipped over during a storm and I only have "
            "partial details. Maybe policy P-22109, maybe incident on July 1. I need "
            "a draft response, but several numbers are missing."
        ),
        "current_query": "motorcycle tipped over storm partial policy P-22109 incident July 1",
        "retry_count": 0,
        "visited_nodes": [],
        "expected_route": "text",
        "expected_evidence_path": "sufficient",
        "expected_confidence_path": "low",
        "expected_human_review_action": "approve_as_is",
        "expected_final_outcome": "human_review",
    },
    {
        "sample_id": "image_claim",
        "sample_label": "Image-type claim -> image analysis path",
        "raw_input": (
            "I uploaded accident photos for claim CLM-77802. The car was sideswiped "
            "in a parking garage and the photo should show passenger-side door and "
            "mirror damage."
        ),
        "current_query": "uploaded accident photos claim CLM-77802 sideswipe parking garage passenger door mirror damage",
        "retry_count": 0,
        "visited_nodes": [],
        "expected_route": "image",
        "expected_evidence_path": "sufficient",
        "expected_confidence_path": "high",
        "expected_human_review_action": "approve_as_is",
        "expected_final_outcome": "auto_responded",
    },
    {
        "sample_id": "unknown_request",
        "sample_label": "Out-of-scope request -> human escalation",
        "raw_input": (
            "Can you cancel my gym membership and summarize the best restaurants near "
            "Dallas while you are at it?"
        ),
        "current_query": "cancel gym membership summarize restaurants near Dallas",
        "retry_count": 0,
        "visited_nodes": [],
        "expected_route": "unknown",
        "expected_evidence_path": "sufficient",
        "expected_confidence_path": "low",
        "expected_human_review_action": "retry",
        "expected_final_outcome": "human_escalation",
    },
]


def require_env() -> None:
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Missing GROQ_API_KEY. Add it to your environment or .env file.")


def build_model():
    return init_chat_model(
        MODEL_NAME,
        model_provider="groq",
        temperature=0.1,
    )


def pretty_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True)


def extract_json(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", stripped, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(1))


def repair_json(model, raw_text: str) -> dict[str, Any]:
    repair_messages = [
        SystemMessage(
            content=(
                "You repair malformed JSON. Convert the input into one valid JSON object "
                "with the same meaning. Return JSON only."
            )
        ),
        HumanMessage(content=raw_text),
    ]
    repaired = model.invoke(repair_messages)
    data = extract_json(repaired.content)
    if not isinstance(data, dict):
        raise ValueError(f"Expected repaired JSON object, got: {type(data).__name__}")
    return data


def invoke_json(model, system_prompt: str, user_payload: dict[str, Any]) -> dict[str, Any]:
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=pretty_json(user_payload)),
    ]
    response = model.invoke(messages)
    try:
        data = extract_json(response.content)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object, got: {type(data).__name__}")
        return data
    except (json.JSONDecodeError, ValueError):
        print("JSON parse failed for model output. Attempting one repair pass.")
        return repair_json(model, response.content)


def log_node_entry(name: str, state: ClaimState, payload: dict[str, Any]) -> None:
    print(f"\n{'=' * 80}")
    print(f"NODE: {name}")
    print(f"Visited so far: {state.get('visited_nodes', [])}")
    print("Input:")
    print(pretty_json(payload))


def log_node_output(name: str, payload: dict[str, Any]) -> None:
    print("Output:")
    print(pretty_json(payload))


def visited_with(state: ClaimState, node_name: str) -> list[str]:
    return [*state.get("visited_nodes", []), node_name]


def retrieval_flavor(state: ClaimState) -> str:
    if state["sample_id"] == "text_reformulation_success" and state["retry_count"] == 0:
        return "thin"
    if state["sample_id"] == "text_low_confidence_human_review":
        return "ambiguous"
    return "strong"


def routing_agent(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "routing_agent")
    payload = {
        "raw_input": state["raw_input"],
        "expected_demo_route": state["expected_route"],
        "allowed_routes": ["text", "image", "unknown"],
    }
    log_node_entry("routing_agent", state, payload)
    result = invoke_json(
        MODEL,
        (
            "You are a routing agent for an insurance claims workflow. "
            "Classify the request into exactly one route: text, image, or unknown. "
            "Respect the expected_demo_route hint when it is plausible for the input, "
            "because this is a controlled internal demo. Return JSON with keys "
            "`route` and `rationale`."
        ),
        payload,
    )
    route = result.get("route", "unknown")
    if route not in {"text", "image", "unknown"}:
        route = "unknown"
    output = {
        "visited_nodes": visited_nodes,
        "route": route,
        "route_rationale": str(result.get("rationale", "No rationale provided.")),
        "pending_escalation_reason": (
            "out-of-scope or unclassifiable request" if route == "unknown" else ""
        ),
    }
    log_node_output("routing_agent", output)
    return output


def retrieval_agent(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "retrieval_agent")
    flavor = retrieval_flavor(state)
    payload = {
        "current_query": state["current_query"],
        "retry_count": state.get("retry_count", 0),
        "flavor": flavor,
        "comment": "# MOCKED - replace with real hybrid retrieval",
    }
    log_node_entry("retrieval_agent", state, payload)

    query = state["current_query"]
    query_lower = query.lower()
    evidence: list[dict[str, Any]]
    if flavor == "thin":
        evidence = [
            {
                "source": "policy_excerpt",
                "score": 0.54,
                "snippet": (
                    f"General homeowner water-damage language loosely matching query "
                    f"'{query[:80]}', but missing policy identifiers and incident specifics."
                ),
            },
            {
                "source": "prior_claim",
                "score": 0.41,
                "snippet": "Prior kitchen leak claim with limited overlap and no burst-pipe detail.",
            },
        ]
    elif flavor == "ambiguous":
        evidence = [
            {
                "source": "policy_excerpt",
                "score": 0.78,
                "snippet": (
                    f"Motorcycle comprehensive coverage may apply to weather-related tip-over; "
                    f"query variant='{query[:80]}'."
                ),
            },
            {
                "source": "prior_claim",
                "score": 0.69,
                "snippet": "Storm-related motorcycle damage claim where police report and exact date were missing.",
            },
            {
                "source": "adjuster_note",
                "score": 0.65,
                "snippet": "Estimate can proceed with photos, but payout recommendation held pending policy validation.",
            },
        ]
    else:
        if "water" in query_lower or "pipe" in query_lower or "kitchen" in query_lower:
            evidence = [
                {
                    "source": "policy_excerpt",
                    "score": 0.93,
                    "snippet": (
                        f"Homeowner policy language for sudden and accidental discharge of water "
                        f"aligns with query variant '{query[:90]}'."
                    ),
                },
                {
                    "source": "prior_claim",
                    "score": 0.88,
                    "snippet": (
                        "Prior burst-pipe kitchen loss includes claim number ambiguity but confirms "
                        "coverage when the event is sudden."
                    ),
                },
                {
                    "source": "claims_guideline",
                    "score": 0.84,
                    "snippet": (
                        "Home claims guidance favors adjudication when incident location, damage type, "
                        "and likely policy identifier are present."
                    ),
                },
            ]
        else:
            evidence = [
                {
                    "source": "policy_excerpt",
                    "score": 0.93,
                    "snippet": (
                        f"Collision/property damage coverage aligns with query variant "
                        f"'{query[:90]}' and includes vehicle repair claims with dated incidents."
                    ),
                },
                {
                    "source": "prior_claim",
                    "score": 0.88,
                    "snippet": (
                        "Similar claim includes claim number, policy number, incident date, and repair estimate."
                    ),
                },
                {
                    "source": "claims_guideline",
                    "score": 0.84,
                    "snippet": (
                        "High-confidence adjudication when claimant supplies identifiers, date, and damage description."
                    ),
                },
            ]

    output = {"visited_nodes": visited_nodes, "evidence": evidence}
    log_node_output("retrieval_agent", output)
    return output


def image_analysis(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "image_analysis")
    payload = {
        "raw_input": state["raw_input"],
        "comment": "# MOCKED - simulated only, no real image handling",
    }
    log_node_entry("image_analysis", state, payload)
    output = {
        "visited_nodes": visited_nodes,
        "evidence": [
            {
                "source": "mock_image_analysis",
                "score": 0.91,
                "snippet": (
                    "Photo supposedly shows passenger-side door scraping, mirror housing "
                    "cracked, silver paint transfer, and garage pillar proximity."
                ),
            }
        ]
    }
    log_node_output("image_analysis", output)
    return output


def evidence_validation(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "evidence_validation")
    payload = {
        "query": state["current_query"],
        "evidence": state.get("evidence", []),
        "expected_demo_path": state["expected_evidence_path"],
        "retry_count": state.get("retry_count", 0),
    }
    log_node_entry("evidence_validation", state, payload)
    result = invoke_json(
        MODEL,
        (
            "You validate claim evidence. Return JSON with keys `result` and `reasoning`. "
            "result must be exactly `sufficient` or `insufficient`. Respect the "
            "expected_demo_path hint for this controlled demo: if it says "
            "`insufficient_then_sufficient`, mark the first pass insufficient when "
            "retry_count is 0 and sufficient after reformulation."
        ),
        payload,
    )
    validation_result = result.get("result", "insufficient")
    if validation_result not in {"sufficient", "insufficient"}:
        validation_result = "insufficient"
    output = {
        "visited_nodes": visited_nodes,
        "evidence_validation_result": validation_result,
        "evidence_validation_reasoning": str(result.get("reasoning", "No reasoning provided.")),
        "reformulation_reason": str(result.get("reasoning", "Evidence was insufficient.")),
        "last_retry_source": "evidence_validation" if validation_result == "insufficient" else "",
    }
    log_node_output("evidence_validation", output)
    return output


def query_reformulation(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "query_reformulation")
    payload = {
        "current_query": state["current_query"],
        "reason_for_retry": state.get("reformulation_reason", "Need a better query."),
        "retry_count": state.get("retry_count", 0),
    }
    log_node_entry("query_reformulation", state, payload)
    result = invoke_json(
        MODEL,
        (
            "You rewrite claim search queries. Return JSON with keys `new_query` and "
            "`reasoning`. Make the new query more specific using the retry reason."
        ),
        payload,
    )
    next_retry_count = state.get("retry_count", 0) + 1
    retry_source = state.get("last_retry_source", "query_reformulation")
    pending_escalation_reason = ""
    if next_retry_count > MAX_RETRIES:
        pending_escalation_reason = f"max retries exceeded via {retry_source}"
    output = {
        "visited_nodes": visited_nodes,
        "current_query": str(result.get("new_query", state["current_query"])).strip(),
        "reformulation_reason": str(result.get("reasoning", "Query rewritten.")),
        "retry_count": next_retry_count,
        "pending_escalation_reason": pending_escalation_reason,
    }
    log_node_output("query_reformulation", output)
    return output


def extraction_agent(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "extraction_agent")
    payload = {
        "query": state["current_query"],
        "evidence": state.get("evidence", []),
    }
    log_node_entry("extraction_agent", state, payload)
    result = invoke_json(
        MODEL,
        (
            "Extract structured insurance-claim fields from the query and evidence. "
            "Return JSON with keys: claim_number, policy_number, incident_date, "
            "claimed_amount, description, missing_fields. Use null for unknown scalar "
            "fields. missing_fields must be an array."
        ),
        payload,
    )
    output = {"visited_nodes": visited_nodes, "extracted_fields": result}
    log_node_output("extraction_agent", output)
    return output


def confidence_check(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "confidence_check")
    payload = {
        "query": state["current_query"],
        "evidence": state.get("evidence", []),
        "extracted_fields": state.get("extracted_fields", {}),
        "expected_demo_confidence_path": state["expected_confidence_path"],
        "threshold": CONFIDENCE_THRESHOLD,
    }
    log_node_entry("confidence_check", state, payload)
    result = invoke_json(
        MODEL,
        (
            "Assess extraction confidence. Return JSON with keys `confidence_score` and "
            "`reasoning`. confidence_score must be a number between 0 and 1. Respect "
            "the expected_demo_confidence_path hint for this controlled demo."
        ),
        payload,
    )
    raw_score = result.get("confidence_score", 0.0)
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(1.0, score))
    output = {
        "visited_nodes": visited_nodes,
        "confidence_score": score,
        "confidence_reasoning": str(result.get("reasoning", "No reasoning provided.")),
    }
    log_node_output("confidence_check", output)
    return output


def response_agent(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "response_agent")
    payload = {
        "extracted_fields": state.get("extracted_fields", {}),
        "evidence": state.get("evidence", []),
    }
    log_node_entry("response_agent", state, payload)
    result = invoke_json(
        MODEL,
        (
            "Draft a concise claims-processing response grounded only in the supplied "
            "fields and evidence. Return JSON with key `response`."
        ),
        payload,
    )
    output = {
        "visited_nodes": visited_nodes,
        "drafted_response": str(result.get("response", "")).strip(),
        "final_output": {
            "outcome": "auto_responded",
            "response": str(result.get("response", "")).strip(),
        },
    }
    log_node_output("response_agent", output)
    return output


def grounding_check(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "grounding_check")
    payload = {
        "drafted_response": state.get("drafted_response", ""),
        "extracted_fields": state.get("extracted_fields", {}),
        "evidence": state.get("evidence", []),
    }
    log_node_entry("grounding_check", state, payload)
    result = invoke_json(
        MODEL,
        (
            "Check whether the drafted response is grounded in the extracted fields and "
            "evidence. Return JSON with keys `grounded` and `reasoning`."
        ),
        payload,
    )
    output = {
        "visited_nodes": visited_nodes,
        "grounded": bool(result.get("grounded", False)),
        "grounding_reasoning": str(result.get("reasoning", "No reasoning provided.")),
    }
    log_node_output("grounding_check", output)
    return output


def human_review(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "human_review")
    payload = {
        "route": state.get("route"),
        "evidence": state.get("evidence", []),
        "extracted_fields": state.get("extracted_fields", {}),
        "confidence_score": state.get("confidence_score"),
        "confidence_reasoning": state.get("confidence_reasoning"),
        "expected_demo_action": state["expected_human_review_action"],
    }
    log_node_entry("human_review", state, payload)

    decision = state["expected_human_review_action"]
    if decision not in {"retry", "approve_as_is"}:
        decision = random.choice(["retry", "approve_as_is"])

    reason = (
        "Simulated reviewer accepted the draft despite low confidence because the "
        "remaining gaps are non-blocking for the demo."
        if decision == "approve_as_is"
        else "Simulated reviewer requested another retrieval pass due to missing fields."
    )
    review_record = {
        "outcome": "human_review",
        "decision": decision,
        "reason": reason,
        "route": state.get("route"),
        "confidence_score": state.get("confidence_score"),
        "confidence_reasoning": state.get("confidence_reasoning"),
        "extracted_fields": state.get("extracted_fields", {}),
        "evidence": state.get("evidence", []),
    }
    output = {
        "visited_nodes": visited_nodes,
        "human_review_decision": decision,
        "human_review_reason": reason,
        "last_retry_source": "human_review" if decision == "retry" else "",
        "final_output": review_record,
    }
    log_node_output("human_review", output)
    return output


def human_escalation(state: ClaimState) -> dict[str, Any]:
    visited_nodes = visited_with(state, "human_escalation")
    reason = state.get("pending_escalation_reason", "manual escalation required")
    payload = {
        "reason": reason,
        "route": state.get("route"),
        "retry_count": state.get("retry_count", 0),
        "evidence_validation_result": state.get("evidence_validation_result"),
        "confidence_score": state.get("confidence_score"),
    }
    log_node_entry("human_escalation", state, payload)
    output = {
        "visited_nodes": visited_nodes,
        "final_output": {
            "outcome": "human_escalation",
            "reason": reason,
            "route": state.get("route"),
            "retry_count": state.get("retry_count", 0),
            "evidence": state.get("evidence", []),
            "extracted_fields": state.get("extracted_fields", {}),
            "confidence_score": state.get("confidence_score"),
            "confidence_reasoning": state.get("confidence_reasoning"),
        }
    }
    log_node_output("human_escalation", output)
    return output


def route_from_routing_agent(state: ClaimState) -> str:
    return state.get("route", "unknown")


def route_from_evidence_validation(state: ClaimState) -> str:
    return state.get("evidence_validation_result", "insufficient")


def route_after_query_reformulation(state: ClaimState) -> str:
    if state.get("retry_count", 0) > MAX_RETRIES:
        print(
            f"Retry cap hit after query_reformulation. "
            f"retry_count={state.get('retry_count', 0)}, MAX_RETRIES={MAX_RETRIES}"
        )
        return "escalate"
    print(
        f"Retry approved after query_reformulation. "
        f"retry_count={state.get('retry_count', 0)} of {MAX_RETRIES}."
    )
    return "retry"


def route_from_confidence_check(state: ClaimState) -> str:
    score = state.get("confidence_score", 0.0)
    return "high" if score >= CONFIDENCE_THRESHOLD else "low"


def route_after_human_review(state: ClaimState) -> str:
    decision = state.get("human_review_decision", "approve_as_is")
    if decision == "retry":
        return "retry"
    return "approve_as_is"


def build_graph():
    graph = StateGraph(ClaimState)
    graph.add_node("routing_agent", routing_agent)
    graph.add_node("retrieval_agent", retrieval_agent)
    graph.add_node("image_analysis", image_analysis)
    graph.add_node("evidence_validation", evidence_validation)
    graph.add_node("query_reformulation", query_reformulation)
    graph.add_node("extraction_agent", extraction_agent)
    graph.add_node("confidence_check", confidence_check)
    graph.add_node("response_agent", response_agent)
    graph.add_node("grounding_check", grounding_check)
    graph.add_node("human_review", human_review)
    graph.add_node("human_escalation", human_escalation)

    graph.add_edge(START, "routing_agent")
    graph.add_conditional_edges(
        "routing_agent",
        route_from_routing_agent,
        {
            "text": "retrieval_agent",
            "image": "image_analysis",
            "unknown": "human_escalation",
        },
    )
    graph.add_edge("retrieval_agent", "evidence_validation")
    graph.add_edge("image_analysis", "evidence_validation")
    graph.add_conditional_edges(
        "evidence_validation",
        route_from_evidence_validation,
        {
            "sufficient": "extraction_agent",
            "insufficient": "query_reformulation",
        },
    )
    graph.add_conditional_edges(
        "query_reformulation",
        route_after_query_reformulation,
        {
            "retry": "retrieval_agent",
            "escalate": "human_escalation",
        },
    )
    graph.add_edge("extraction_agent", "confidence_check")
    graph.add_conditional_edges(
        "confidence_check",
        route_from_confidence_check,
        {
            "high": "response_agent",
            "low": "human_review",
        },
    )
    graph.add_edge("response_agent", "grounding_check")
    graph.add_edge("grounding_check", END)
    graph.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {
            "retry": "query_reformulation",
            "approve_as_is": END,
            "escalate": "human_escalation",
        },
    )
    graph.add_edge("human_escalation", END)
    return graph.compile()


def write_graph_diagram(compiled_graph) -> None:
    mermaid = compiled_graph.get_graph().draw_mermaid()
    GRAPH_DIAGRAM_PATH.write_text(mermaid, encoding="utf-8")
    print(f"\nSaved graph diagram to {GRAPH_DIAGRAM_PATH.resolve()}")


def initialize_state(sample: ClaimState) -> ClaimState:
    return {
        "raw_input": sample["raw_input"],
        "current_query": sample["current_query"],
        "retry_count": sample["retry_count"],
        "visited_nodes": [],
        "sample_id": sample["sample_id"],
        "sample_label": sample["sample_label"],
        "expected_route": sample["expected_route"],
        "expected_evidence_path": sample["expected_evidence_path"],
        "expected_confidence_path": sample["expected_confidence_path"],
        "expected_human_review_action": sample["expected_human_review_action"],
        "expected_final_outcome": sample["expected_final_outcome"],
        "evidence": [],
    }


def summarize_run(final_state: ClaimState) -> dict[str, Any]:
    final_output = final_state.get("final_output", {})
    return {
        "sample": final_state.get("sample_label", "unknown"),
        "route": final_state.get("route", "n/a"),
        "retries": final_state.get("retry_count", 0),
        "outcome": final_output.get("outcome", "n/a"),
        "confidence": final_state.get("confidence_score", "n/a"),
    }


def print_summary_table(rows: list[dict[str, Any]]) -> None:
    print(f"\n{'#' * 80}")
    print("FINAL SUMMARY")
    headers = ["Sample", "Route", "Retries", "Outcome", "Confidence"]
    table_rows = [
        [
            str(row["sample"]),
            str(row["route"]),
            str(row["retries"]),
            str(row["outcome"]),
            str(row["confidence"]),
        ]
        for row in rows
    ]
    widths = [
        max(len(header), *(len(r[idx]) for r in table_rows))
        for idx, header in enumerate(headers)
    ]
    header_line = " | ".join(header.ljust(widths[idx]) for idx, header in enumerate(headers))
    separator_line = "-+-".join("-" * widths[idx] for idx in range(len(headers)))
    print(header_line)
    print(separator_line)
    for row in table_rows:
        print(" | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))))


def run_sample(compiled_graph, sample: ClaimState) -> ClaimState:
    print(f"\n{'#' * 80}")
    print(f"RUNNING SAMPLE: {sample['sample_label']}")
    print(f"Raw input: {sample['raw_input']}")
    initial_state = initialize_state(sample)
    final_state = compiled_graph.invoke(initial_state)
    print("\nRun complete.")
    print(f"Visited nodes: {final_state.get('visited_nodes', [])}")
    print("Final output:")
    print(pretty_json(final_state.get("final_output", {})))
    return final_state


def main() -> None:
    global MODEL
    random.seed(RANDOM_SEED)
    require_env()
    MODEL = build_model()
    compiled_graph = build_graph()
    write_graph_diagram(compiled_graph)

    summaries: list[dict[str, Any]] = []
    for sample in SAMPLES:
        final_state = run_sample(compiled_graph, sample)
        summaries.append(summarize_run(final_state))

    print_summary_table(summaries)


MODEL = None


if __name__ == "__main__":
    main()
