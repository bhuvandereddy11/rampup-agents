import asyncio
import json
import os
import uuid
from typing import Any, Literal

from dotenv import load_dotenv
import httpx
from pydantic import BaseModel, Field

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai.errors import APIError, ServerError


load_dotenv()


MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
MAX_GEMINI_RETRIES = max(1, int(os.getenv("GEMINI_MAX_RETRIES", "3")))


DESTINATION_DATA = {
    "kyoto": {
        "summary": "Historic city with temples, gardens, tea houses, compact transit, and strong seasonal appeal.",
        "best_for": ["culture", "food", "quiet mornings", "walkable neighborhoods"],
        "watchouts": ["popular sites get crowded early", "many temples close by late afternoon"],
        "sample_activities": [
            "Fushimi Inari early-morning walk",
            "Nishiki Market food crawl",
            "Arashiyama bamboo grove and river area",
            "Gion evening stroll",
            "tea ceremony or craft workshop",
        ],
    },
    "lisbon": {
        "summary": "Sunny, hilly coastal capital with trams, neighborhoods suited to slow wandering, and easy day trips.",
        "best_for": ["first Europe trip", "seafood", "viewpoints", "mild weather"],
        "watchouts": ["steep hills", "tram queues", "summer heat in midday"],
        "sample_activities": [
            "Alfama walking day",
            "Belem pastries and monuments",
            "sunset at Miradouro da Senhora do Monte",
            "day trip to Sintra",
            "fado dinner",
        ],
    },
    "vancouver": {
        "summary": "Outdoor-forward city with easy access to mountains, waterfront paths, and varied neighborhoods.",
        "best_for": ["nature", "active travelers", "coffee", "multi-interest groups"],
        "watchouts": ["weather can change quickly", "peak-season hotel prices"],
        "sample_activities": [
            "Stanley Park seawall ride",
            "Granville Island market stop",
            "Capilano or Lynn Canyon outing",
            "North Shore hike",
            "Gastown and waterfront evening",
        ],
    },
}


def get_destination_context(destination: str) -> str:
    """Return mock destination context from local data."""
    key = destination.strip().lower()
    destination_info = DESTINATION_DATA.get(key)
    if not destination_info:
        return (
            f"No custom mock profile exists for {destination}. "
            "Use general trip-planning judgment and be explicit about assumptions."
        )

    return json.dumps(
        {
            "destination": destination.title(),
            "summary": destination_info["summary"],
            "best_for": destination_info["best_for"],
            "watchouts": destination_info["watchouts"],
        },
        indent=2,
    )


def get_activity_catalog(destination: str) -> str:
    """Return mock activity ideas from local data."""
    key = destination.strip().lower()
    destination_info = DESTINATION_DATA.get(key)
    if not destination_info:
        return (
            f"No saved activities for {destination}. "
            "Suggest broadly sensible options and label them as mock ideas."
        )
    return json.dumps(
        {
            "destination": destination.title(),
            "sample_activities": destination_info["sample_activities"],
        },
        indent=2,
    )


class RequestAnalysis(BaseModel):
    intent: Literal["itinerary", "general_question"] = Field(
        description="Whether the user wants a trip itinerary or a general travel answer."
    )
    needs_clarification: bool = Field(
        description="True only when the itinerary request is too vague to draft well."
    )
    clarification_question: str = Field(
        description="Exactly one follow-up question if clarification is needed, else an empty string."
    )
    normalized_brief: str = Field(
        description="Clean summary of the user's travel request or question."
    )


class TripPlannerCoordinator:
    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing GEMINI_API_KEY. Add it to .env before running the sample flows."
            )

        self.analyzer_agent = LlmAgent(
            name="request_analyzer",
            model=MODEL_NAME,
            mode="chat",
            output_schema=RequestAnalysis,
            output_key="analysis",
            instruction=(
                "You triage travel requests.\n"
                "Classify the request as either 'itinerary' or 'general_question'.\n"
                "Set needs_clarification to true only if the user is asking for an itinerary but"
                " the request is too vague to draft a useful plan.\n"
                "A useful itinerary usually needs at least a destination plus some combination of"
                " trip length, dates/season, traveler style, interests, pace, or budget.\n"
                "If clarification is needed, write exactly one concise follow-up question."
                " No bullet list and no multiple questions.\n"
                "If the request is sufficiently specified, leave clarification_question empty.\n"
                "normalized_brief should be a compact, faithful summary."
            ),
        )

        self.clarification_agent = LlmAgent(
            name="clarification_agent",
            model=MODEL_NAME,
            mode="chat",
            output_key="clarification_prompt",
            instruction=(
                "You ask one follow-up question for an underspecified itinerary request.\n"
                "Use the analyst guidance provided in the prompt.\n"
                "Return only the one question, with no preamble and no extra advice."
            ),
        )

        self.general_travel_agent = LlmAgent(
            name="general_travel_agent",
            model=MODEL_NAME,
            mode="chat",
            output_key="general_answer",
            tools=[get_destination_context, get_activity_catalog],
            instruction=(
                "Answer general travel questions clearly and directly.\n"
                "Do not produce a day-by-day itinerary unless the user explicitly asks for one.\n"
                "If destination-specific context helps, use the available tools."
            ),
        )

        self.itinerary_drafter = LlmAgent(
            name="itinerary_drafter",
            model=MODEL_NAME,
            mode="single_turn",
            output_key="draft_itinerary",
            tools=[get_destination_context, get_activity_catalog],
            instruction=(
                "Draft a practical travel itinerary from the user's brief.\n"
                "Use the destination tools when relevant.\n"
                "State reasonable assumptions if the brief leaves minor gaps, but do not ask"
                " another clarifying question.\n"
                "Produce a clean itinerary with:\n"
                "- Assumptions\n"
                "- Day-by-day plan\n"
                "- Food / logistics notes\n"
                "- Budget or pacing notes when relevant"
            ),
        )

        self.itinerary_reviewer = LlmAgent(
            name="itinerary_reviewer",
            model=MODEL_NAME,
            mode="single_turn",
            output_key="review_notes",
            instruction=(
                "You are the review step for a drafted itinerary.\n"
                "Review the draft stored in {draft_itinerary}.\n"
                "Flag issues such as unrealistic pacing, sequencing problems, weak assumptions,"
                " missing logistics, or mismatches to the stated traveler preferences.\n"
                "Return two short sections:\n"
                "1. Verdict: pass or revise\n"
                "2. Review notes: concise bullets"
            ),
        )

        self.itinerary_workflow = LlmAgent(
            name="itinerary_workflow",
            model=MODEL_NAME,
            mode="chat",
            output_key="final_itinerary",
            sub_agents=[self.itinerary_drafter, self.itinerary_reviewer],
            instruction=(
                "You coordinate itinerary creation using your sub-agents.\n"
                "Always call itinerary_drafter first.\n"
                "Then call itinerary_reviewer.\n"
                "After both steps finish, return a final answer with these sections:\n"
                "Review summary\n"
                "Final itinerary\n"
                "If the review found issues, revise the itinerary before presenting the final"
                " itinerary. Keep the review summary visibly separate so the QA step is easy to"
                " explain."
            ),
        )

    @staticmethod
    def _is_transient_gemini_error(exc: Exception) -> bool:
        if isinstance(exc, ServerError):
            return True
        if isinstance(exc, APIError):
            return exc.code in {429, 503}
        return isinstance(exc, httpx.TransportError)

    async def _run_agent(self, agent: LlmAgent, message: str, output_key: str) -> Any:
        runner = InMemoryRunner(agent=agent, app_name="trip-planner-poc")
        session_id = f"{agent.name}-{uuid.uuid4().hex[:8]}"
        first_transient_exc: Exception | None = None

        for attempt in range(1, MAX_GEMINI_RETRIES + 1):
            try:
                events = await runner.run_debug(
                    message,
                    user_id="demo-user",
                    session_id=session_id,
                    quiet=True,
                )
                break
            except Exception as exc:
                is_transient = self._is_transient_gemini_error(exc)
                if is_transient and first_transient_exc is None:
                    first_transient_exc = exc
                if not is_transient:
                    raise
                if attempt == MAX_GEMINI_RETRIES:
                    raise first_transient_exc or exc
                await asyncio.sleep(2 ** (attempt - 1))
        else:
            raise first_transient_exc or RuntimeError(f"Failed to run {agent.name}.")

        for event in reversed(events):
            state_delta = getattr(event.actions, "state_delta", None) or {}
            if output_key in state_delta:
                return state_delta[output_key]

        for event in reversed(events):
            if event.output is not None:
                return event.output

        for event in reversed(events):
            content = getattr(event, "content", None)
            if not content or not content.parts:
                continue
            text = "".join(part.text for part in content.parts if getattr(part, "text", None))
            if text.strip():
                return text

        raise RuntimeError(f"No usable output found for {agent.name}.")

    async def handle(self, user_query: str) -> str:
        analysis = await self._run_agent(self.analyzer_agent, user_query, "analysis")
        if isinstance(analysis, dict):
            analysis = RequestAnalysis.model_validate(analysis)
        elif isinstance(analysis, str):
            analysis = RequestAnalysis.model_validate_json(analysis)

        if analysis.intent == "general_question":
            return await self._run_agent(
                self.general_travel_agent,
                analysis.normalized_brief,
                "general_answer",
            )

        if analysis.needs_clarification:
            clarification_prompt = (
                f"Original request: {user_query}\n"
                f"Analyst summary: {analysis.normalized_brief}\n"
                f"Suggested single follow-up question: {analysis.clarification_question}"
            )
            return await self._run_agent(
                self.clarification_agent,
                clarification_prompt,
                "clarification_prompt",
            )

        return await self._run_agent(
            self.itinerary_workflow,
            analysis.normalized_brief,
            "final_itinerary",
        )


async def demo() -> None:
    planner = TripPlannerCoordinator()

    sample_queries = [
        ("Vague itinerary request", "Help me plan a vacation in Japan."),
        (
            "Well-specified itinerary request",
            "Plan a 4-day Kyoto itinerary for two food-focused travelers in October with a mid-range budget and a relaxed pace.",
        ),
        (
            "General travel question",
            "What are good ways to avoid jet lag on a long flight to Europe?",
        ),
    ]

    for label, query in sample_queries:
        print(f"\n=== {label} ===")
        print(f"User: {query}")
        try:
            response = await planner.handle(query)
            print(f"Planner:\n{response}\n")
        except Exception as exc:
            print(f"Planner error: {exc}\n")


if __name__ == "__main__":
    try:
        asyncio.run(demo())
    except Exception as exc:
        print(f"Demo failed: {exc}")
