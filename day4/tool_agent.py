"""
Graph flow summary:
agent -> conditional route -> specific tool node -> back to agent -> END

The agent node uses a Groq-backed LLM to decide whether to call weather, search,
or calculator. Each tool has its own LangGraph node with explicit error handling.
Tool failures are converted into structured state updates so the agent can respond
gracefully and the graph always terminates cleanly.
"""

from __future__ import annotations

import ast
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Any, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph


ToolName = Literal["weather", "search", "calculator"]
RouteName = Literal["weather", "search", "calculator", "end"]


class AgentState(TypedDict):
    messages: list[BaseMessage]
    user_input: str
    pending_tool: Optional[ToolName]
    last_tool_called: Optional[ToolName]
    tool_input: Optional[str]
    tool_result: Optional[str]
    error_info: Optional[dict[str, str]]
    final_response: Optional[str]
    tool_attempts: int
    simulate_random_failures: bool


class ToolExecutionError(Exception):
    """Base exception for controlled tool failures."""


class WeatherLookupError(ToolExecutionError):
    """Raised when weather data cannot be produced."""


class WeatherTimeoutError(ToolExecutionError):
    """Raised when a simulated weather timeout occurs."""


class SearchIndexError(ToolExecutionError):
    """Raised when the primary search misses."""


class SearchFallbackError(ToolExecutionError):
    """Raised when the fallback search also misses."""


class CalculatorValidationError(ToolExecutionError):
    """Raised when an expression is invalid or unsafe."""


@dataclass(frozen=True)
class WeatherForecast:
    city: str
    forecast: str


KNOWN_WEATHER: dict[str, WeatherForecast] = {
    "austin": WeatherForecast("Austin", "Sunny, 92F, light south wind."),
    "chicago": WeatherForecast("Chicago", "Partly cloudy, 78F, breezy near the lake."),
    "new york": WeatherForecast("New York", "Warm and humid, 84F, chance of evening showers."),
    "san francisco": WeatherForecast("San Francisco", "Cool and foggy, 64F, clearing by afternoon."),
}

SEARCH_INDEX: dict[str, str] = {
    "langgraph retries": "LangGraph supports explicit control flow, retry policies, and stateful error handling.",
    "groq api": "Groq provides low-latency inference APIs that integrate with LangChain via ChatGroq.",
    "python typing": "TypedDict is a lightweight way to define structured state for graph nodes.",
}

FALLBACK_SEARCH_DATASET: list[str] = [
    "LangGraph agents can route between nodes with conditional edges.",
    "Groq is often used as a fast inference backend for chat models.",
    "Python type hints improve maintainability in stateful workflows.",
    "Fallback search can degrade gracefully from exact matches to keyword scans.",
]


def create_llm() -> ChatGroq:
    """Create the Groq-backed chat model from the environment."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    return ChatGroq(
        api_key=api_key,
        model="llama-3.1-8b-instant",
        temperature=0,
    )


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def make_error(tool: str, message: str) -> dict[str, str]:
    return {"tool": tool, "status": "failed", "message": message}


def derive_weather_city(raw_input: str) -> str:
    normalized_input = normalize_text(raw_input)
    for city_key, forecast in KNOWN_WEATHER.items():
        if city_key in normalized_input:
            return forecast.city
    return raw_input


def derive_expression(raw_input: str) -> str:
    matches = re.findall(r"[0-9\.\+\-\*\/\(\)\%\s]+", raw_input)
    candidate = max(matches, key=len).strip() if matches else ""
    return candidate or raw_input


def fake_weather(city: str, simulate_random_failure: bool) -> str:
    normalized_city = normalize_text(city)
    forecast = KNOWN_WEATHER.get(normalized_city)
    if forecast is None:
        raise WeatherLookupError(f"No mock forecast is available for '{city}'.")

    if simulate_random_failure and random.random() < 0.2:
        raise WeatherTimeoutError("Simulated weather provider timeout.")

    return f"Weather for {forecast.city}: {forecast.forecast}"


def primary_search(query: str) -> str:
    normalized_query = normalize_text(query)
    result = SEARCH_INDEX.get(normalized_query)
    if result is None:
        raise SearchIndexError(f"No primary index match for '{query}'.")
    return result


def keyword_fallback_search(query: str) -> str:
    keywords = {token for token in normalize_text(query).split() if token}
    if not keywords:
        raise SearchFallbackError("No searchable keywords were provided.")

    matches = [
        item
        for item in FALLBACK_SEARCH_DATASET
        if any(keyword in item.lower() for keyword in keywords)
    ]
    if not matches:
        raise SearchFallbackError("Fallback keyword search found no results.")

    return "Fallback results: " + " | ".join(matches[:2])


ALLOWED_BINARY_OPERATORS: dict[type[ast.operator], Any] = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.Pow: lambda left, right: left**right,
    ast.Mod: lambda left, right: left % right,
    ast.FloorDiv: lambda left, right: left // right,
}

ALLOWED_UNARY_OPERATORS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: lambda operand: operand,
    ast.USub: lambda operand: -operand,
}


def safe_calculate(expression: str) -> float:
    if not expression.strip():
        raise CalculatorValidationError("Expression cannot be empty.")

    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculatorValidationError(f"Invalid math expression: {exc.msg}.") from exc

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINARY_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            try:
                return float(ALLOWED_BINARY_OPERATORS[type(node.op)](left, right))
            except ZeroDivisionError as exc:
                raise CalculatorValidationError("Division by zero is not allowed.") from exc
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY_OPERATORS:
            return float(ALLOWED_UNARY_OPERATORS[type(node.op)](evaluate(node.operand)))
        raise CalculatorValidationError("Only basic numeric expressions are allowed.")

    return evaluate(parsed)


def parse_tool_decision(content: str) -> tuple[RouteName, Optional[str]]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return "end", None

    action = payload.get("action", "end")
    if action not in {"weather", "search", "calculator", "end"}:
        return "end", None

    action_input = payload.get("action_input")
    return action, action_input if isinstance(action_input, str) else None


def build_reasoning_prompt(state: AgentState) -> list[BaseMessage]:
    system_prompt = SystemMessage(
        content=(
            "You are a routing agent inside a LangGraph workflow. "
            "Decide whether to call one tool or end the conversation. "
            "Reply with JSON only using this schema: "
            '{"action":"weather|search|calculator|end","action_input":"string or empty","response":"short assistant text"}.\n'
            "Rules:\n"
            "- Choose weather for forecast questions.\n"
            "- Choose search for lookup, search, docs, or information questions.\n"
            "- Choose calculator for arithmetic.\n"
            "- If the latest state contains a tool result or error, set action to end and write a helpful response.\n"
            "- If a tool failed, acknowledge it gracefully and use any partial information available.\n"
            "- Never ask to call multiple tools in one step."
        )
    )

    tool_summary = {
        "last_tool_called": state["last_tool_called"],
        "tool_result": state["tool_result"],
        "error_info": state["error_info"],
        "tool_attempts": state["tool_attempts"],
    }
    summary_message = HumanMessage(
        content=(
            f"User request: {state['user_input']}\n"
            f"Current tool state: {json.dumps(tool_summary)}"
        )
    )
    return [system_prompt, summary_message]


def agent_node(state: AgentState) -> AgentState:
    try:
        llm = create_llm()
        llm_response = llm.invoke(build_reasoning_prompt(state))
        content = llm_response.content if isinstance(llm_response.content, str) else str(llm_response.content)
    except (RuntimeError, ValueError) as exc:
        fallback_message = (
            "I hit an internal setup problem while planning the next step. "
            "Please verify the Groq configuration and try again."
        )
        return {
            **state,
            "pending_tool": None,
            "final_response": fallback_message,
            "error_info": make_error("agent", str(exc)),
            "messages": state["messages"] + [AIMessage(content=fallback_message)],
        }
    except Exception as exc:
        fallback_message = (
            "I couldn't reason over that request due to an LLM error, so I'll stop cleanly here."
        )
        return {
            **state,
            "pending_tool": None,
            "final_response": fallback_message,
            "error_info": make_error("agent", f"LLM routing failed: {exc}"),
            "messages": state["messages"] + [AIMessage(content=fallback_message)],
        }

    parsed_route, parsed_input = parse_tool_decision(content)
    if state["tool_result"] is not None or state["error_info"] is not None:
        parsed_route = "end"

    if parsed_route == "end":
        response_text = "I don't need a tool for that."
        try:
            payload = json.loads(content)
            candidate = payload.get("response")
            if isinstance(candidate, str) and candidate.strip():
                response_text = candidate
        except json.JSONDecodeError:
            pass

        return {
            **state,
            "pending_tool": None,
            "final_response": response_text,
            "messages": state["messages"] + [AIMessage(content=response_text)],
        }

    return {
        **state,
        "pending_tool": parsed_route,
        "tool_input": parsed_input or state["user_input"],
        "messages": state["messages"] + [AIMessage(content=content)],
    }


def weather_node(state: AgentState) -> AgentState:
    city = derive_weather_city(state["tool_input"] or state["user_input"])
    try:
        result = fake_weather(city=city, simulate_random_failure=state["simulate_random_failures"])
        return {
            **state,
            "last_tool_called": "weather",
            "tool_result": result,
            "error_info": None,
            "tool_attempts": state["tool_attempts"] + 1,
        }
    except WeatherTimeoutError as exc:
        fallback = f"Weather service timed out for '{city}'. Please try again in a moment."
        return {
            **state,
            "last_tool_called": "weather",
            "tool_result": None,
            "error_info": make_error("weather", f"{fallback} Details: {exc}"),
            "tool_attempts": state["tool_attempts"] + 1,
        }
    except WeatherLookupError as exc:
        return {
            **state,
            "last_tool_called": "weather",
            "tool_result": None,
            "error_info": make_error("weather", str(exc)),
            "tool_attempts": state["tool_attempts"] + 1,
        }


def search_node(state: AgentState) -> AgentState:
    query = state["tool_input"] or state["user_input"]
    try:
        result = primary_search(query)
        return {
            **state,
            "last_tool_called": "search",
            "tool_result": result,
            "error_info": None,
            "tool_attempts": state["tool_attempts"] + 1,
        }
    except SearchIndexError:
        try:
            result = keyword_fallback_search(query)
            return {
                **state,
                "last_tool_called": "search",
                "tool_result": result,
                "error_info": None,
                "tool_attempts": state["tool_attempts"] + 1,
            }
        except SearchFallbackError as exc:
            return {
                **state,
                "last_tool_called": "search",
                "tool_result": None,
                "error_info": make_error("search", f"Lookup failed completely: {exc}"),
                "tool_attempts": state["tool_attempts"] + 1,
            }


def calculator_node(state: AgentState) -> AgentState:
    expression = derive_expression(state["tool_input"] or state["user_input"])
    try:
        result = safe_calculate(expression)
        return {
            **state,
            "last_tool_called": "calculator",
            "tool_result": f"Calculation result: {result}",
            "error_info": None,
            "tool_attempts": state["tool_attempts"] + 1,
        }
    except CalculatorValidationError as exc:
        return {
            **state,
            "last_tool_called": "calculator",
            "tool_result": None,
            "error_info": make_error("calculator", str(exc)),
            "tool_attempts": state["tool_attempts"] + 1,
        }


def route_after_agent(state: AgentState) -> RouteName:
    if state["pending_tool"] == "weather":
        return "weather"
    if state["pending_tool"] == "search":
        return "search"
    if state["pending_tool"] == "calculator":
        return "calculator"
    return "end"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("weather", weather_node)
    graph.add_node("search", search_node)
    graph.add_node("calculator", calculator_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "weather": "weather",
            "search": "search",
            "calculator": "calculator",
            "end": END,
        },
    )
    graph.add_edge("weather", "agent")
    graph.add_edge("search", "agent")
    graph.add_edge("calculator", "agent")
    return graph.compile()


def make_initial_state(user_input: str, simulate_random_failures: bool = False) -> AgentState:
    return AgentState(
        messages=[HumanMessage(content=user_input)],
        user_input=user_input,
        pending_tool=None,
        last_tool_called=None,
        tool_input=None,
        tool_result=None,
        error_info=None,
        final_response=None,
        tool_attempts=0,
        simulate_random_failures=simulate_random_failures,
    )


def run_example(app: Any, title: str, user_input: str, simulate_random_failures: bool = False) -> None:
    print(f"\n=== {title} ===")
    final_state = app.invoke(make_initial_state(user_input, simulate_random_failures))
    print(f"User: {user_input}")
    print(f"Last tool: {final_state['last_tool_called']}")
    print(f"Tool result: {final_state['tool_result']}")
    print(f"Error info: {final_state['error_info']}")
    print(f"Agent response: {final_state['final_response']}")


if __name__ == "__main__":
    load_dotenv()
    random.seed(7)

    try:
        app = build_graph()
    except Exception as exc:
        print(f"Failed to build the graph: {exc}")
        raise

    run_example(
        app,
        title="All tools succeed",
        user_input="What is the weather in Chicago?",
        simulate_random_failures=False,
    )
    run_example(
        app,
        title="Tool fails and fallback succeeds",
        user_input="Search LangGraph fallback behavior",
        simulate_random_failures=False,
    )
    run_example(
        app,
        title="Tool fails completely but agent responds gracefully",
        user_input="Search zxqv unmatched archive",
        simulate_random_failures=False,
    )
