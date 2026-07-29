from typing import TypedDict


class PipelineState(TypedDict, total=False):
    raw_input: bytes | str
    input_type: str  # "text" | "pdf" | "docx" | "image"
    normalized_text: str
    document_type: str
    likely_sections: list[str]
    suggested_field_hints: list[str]
    extracted_fields: dict
    confidence_score: int
    validation_notes: dict
    status: str  # "pass" | "flagged"
