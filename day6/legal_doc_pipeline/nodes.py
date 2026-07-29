from . import llm
from .input_normalizer import detect_input_type, normalize_to_text
from .state import PipelineState

CONFIDENCE_THRESHOLD = 75


def normalize_input(state: PipelineState) -> dict:
    raw_input = state["raw_input"]
    input_type = detect_input_type(raw_input)
    normalized_text = normalize_to_text(raw_input, input_type)
    return {"input_type": input_type, "normalized_text": normalized_text}


def structure_detector(state: PipelineState) -> dict:
    result = llm.detect_structure(state["normalized_text"])
    return {
        "document_type": result["document_type"],
        "likely_sections": result["likely_sections"],
        "suggested_field_hints": result["suggested_field_hints"],
    }


def extractor(state: PipelineState) -> dict:
    result = llm.extract_fields(
        normalized_text=state["normalized_text"],
        likely_sections=state["likely_sections"],
        suggested_field_hints=state["suggested_field_hints"],
    )
    return {"extracted_fields": result["fields"]}


def validator(state: PipelineState) -> dict:
    result = llm.validate_extraction(
        normalized_text=state["normalized_text"],
        extracted_fields=state["extracted_fields"],
    )
    return {
        "confidence_score": result["confidence_score"],
        "validation_notes": result["validation_notes"],
    }


def route_on_confidence(state: PipelineState) -> str:
    if state["confidence_score"] >= CONFIDENCE_THRESHOLD:
        return "finalize_result"
    return "flag_for_review"


def finalize_result(state: PipelineState) -> dict:
    return {"status": "pass"}


def flag_for_review(state: PipelineState) -> dict:
    return {"status": "flagged"}
