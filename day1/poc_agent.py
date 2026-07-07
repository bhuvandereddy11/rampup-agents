import json
import os
from dotenv import load_dotenv
load_dotenv()

from groq import Groq


# Model selected for this POC: llama-3.3-70b-versatile


def search_documents(query: str) -> str:
    snippets = [
        "Termination: Either party may terminate this Agreement with 30 days' prior written notice.",
        "Limitation of Liability: Neither party will be liable for indirect, incidental, or consequential damages.",
        "Payment Terms: Invoices are due within 15 days of receipt, and late payments accrue interest at 1.5% per month.",
    ]
    return "\n".join(f"- {snippet}" for snippet in snippets)


def main() -> None:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("Missing GROQ_API_KEY environment variable.")

    client = Groq(api_key=api_key)

    # (a) SYSTEM PROMPT: clearly define the agent's role and when to use the tool.
    system_prompt = (
        "You are a legal document assistant. Use the search_documents tool when "
        "you need contract information that is not already present in the conversation. "
        "Answer using the tool results when available."
    )

    # (b) TOOL DEFINITION: JSON schema passed to Groq for tool/function calling.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": "Search stubbed legal contract snippets for relevant clauses.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The legal question or clause to search for.",
                        }
                    },
                    "required": ["query"],
                },
            },
        }
    ]

    user_question = "What does the contract say about termination notice periods?"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_question},
    ]

    print(f"User question: {user_question}\n")

    first_response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )

    assistant_message = first_response.choices[0].message

    # (d) MESSAGE APPEND: add the assistant response so conversation state grows across turns.
    messages.append(assistant_message.model_dump(exclude_none=True))

    # (c) TOOL-CALL BRANCH: check whether the model asked for a tool or answered directly.
    if assistant_message.tool_calls:
        tool_call = assistant_message.tool_calls[0]
        tool_args = json.loads(tool_call.function.arguments)

        print("Tool call triggered:")
        print(f"  name: {tool_call.function.name}")
        print(f"  arguments: {json.dumps(tool_args, indent=2)}\n")

        tool_result = search_documents(tool_args["query"])

        print("Tool result returned:")
        print(tool_result)
        print()

        # (d) MESSAGE APPEND: add the tool result so the model can ground its final answer.
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.function.name,
                "content": tool_result,
            }
        )

        final_response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            tools=tools,
        )
        final_answer = final_response.choices[0].message.content
    else:
        final_answer = assistant_message.content

    print("Final answer:")
    print(final_answer)


if __name__ == "__main__":
    main()
