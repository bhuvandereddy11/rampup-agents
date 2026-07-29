"""Groq tool-use wrappers for the three LLM calls in the pipeline."""

import json
import os

from groq import Groq

_client = None

DETECTOR_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


def _call_tool(system_prompt: str, user_prompt: str, tool_schema: dict) -> dict:
    client = _get_client()
    tool_name = tool_schema["function"]["name"]
    response = client.chat.completions.create(
        model=DETECTOR_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tools=[tool_schema],
        tool_choice={"type": "function", "function": {"name": tool_name}},
        temperature=0,
    )
    tool_call = response.choices[0].message.tool_calls[0]
    return json.loads(tool_call.function.arguments)


STRUCTURE_DETECTOR_TOOL = {
    "type": "function",
    "function": {
        "name": "report_document_structure",
        "description": "Report the detected structure of a legal document.",
        "parameters": {
            "type": "object",
            "properties": {
                "document_type": {
                    "type": "string",
                    "description": (
                        "Freely-generated label describing what kind of legal document this is "
                        "(e.g. 'Non-Disclosure Agreement', 'Residential Lease', 'Quitclaim Deed'). "
                        "Do not pick from a fixed list — describe what you actually see."
                    ),
                },
                "likely_sections": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Sections/clauses observed or expected in this document, in reading order.",
                },
                "suggested_field_hints": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Candidate field names worth extracting from this specific document. "
                        "Soft suggestions only, not a required schema."
                    ),
                },
            },
            "required": ["document_type", "likely_sections", "suggested_field_hints"],
        },
    },
}

EXTRACTOR_TOOL = {
    "type": "function",
    "function": {
        "name": "report_extracted_fields",
        "description": (
            "Report key-value fields extracted from a legal document. Call this with one argument "
            "per field found — arguments are an open-ended map of field name -> value. Values may be "
            "strings or arrays of strings. Keys are whatever fields the document actually contains — "
            "add or drop fields freely, do not force a fixed schema."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        },
    },
}

VALIDATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "report_validation",
        "description": "Report a confidence assessment of extracted legal document fields.",
        "parameters": {
            "type": "object",
            "properties": {
                "confidence_score": {
                    "type": "integer",
                    "description": "Overall confidence in the extraction, 0-100.",
                },
                "validation_notes": {
                    "type": "object",
                    "description": "Map of field name -> short justification/confidence note for that field.",
                    "additionalProperties": {"type": "string"},
                },
            },
            "required": ["confidence_score", "validation_notes"],
        },
    },
}


def detect_structure(normalized_text: str) -> dict:
    return _call_tool(
        system_prompt=(
            "You are a legal document structure analyst. Read the document text and identify "
            "what type of document it is, what sections it likely contains, and which fields "
            "would be worth extracting. You are not restricted to any predefined list of document "
            "types or fields — describe what is actually in front of you."
        ),
        user_prompt=f"Document text:\n\n{normalized_text}",
        tool_schema=STRUCTURE_DETECTOR_TOOL,
    )


def extract_fields(normalized_text: str, likely_sections: list[str], suggested_field_hints: list[str]) -> dict:
    fields = _call_tool(
        system_prompt=(
            "You are a legal document field extractor. Extract concrete key-value fields from the "
            "document text. Use the suggested field hints as a helpful starting point, but add fields "
            "the hints missed and drop hints that don't apply to this document. Only extract information "
            "actually present in the text."
        ),
        user_prompt=(
            f"Likely sections: {likely_sections}\n"
            f"Suggested field hints: {suggested_field_hints}\n\n"
            f"Document text:\n\n{normalized_text}"
        ),
        tool_schema=EXTRACTOR_TOOL,
    )
    return {"fields": fields}


def validate_extraction(normalized_text: str, extracted_fields: dict) -> dict:
    return _call_tool(
        system_prompt=(
            "You are an independent quality reviewer (LLM-as-judge) for legal document field extraction. "
            "You did not perform the extraction yourself. Compare the extracted fields against the source "
            "text and judge how accurate and complete they are. Be skeptical of unsupported or inferred values."
        ),
        user_prompt=(
            f"Extracted fields:\n{json.dumps(extracted_fields, indent=2)}\n\n"
            f"Source document text:\n\n{normalized_text}"
        ),
        tool_schema=VALIDATOR_TOOL,
    )
