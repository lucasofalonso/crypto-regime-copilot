import json
import logging
import re
from collections.abc import Callable
from typing import Any

from crypto_regime_copilot.agent.citations import cite_sources
from crypto_regime_copilot.agent.context import AgentContext
from crypto_regime_copilot.agent.instructions import build_instructions
from crypto_regime_copilot.agent.tools import TOOLS, make_call
from crypto_regime_copilot.rag.base import calc_cost

logger = logging.getLogger(__name__)

# Enough for the three main tools on both assets
MAX_TOOL_CALLS = 6

# Without it, the small model started answers with "No" and then explained why
# the answer was yes. Needs an LLM with reasoning, such as the gpt-5 family
REASONING_EFFORT = "low"


# An offer to do more ("If you want, I can..."), which the rules forbid but the
# LLM sometimes writes anyway
OFFER = re.compile(
    r"(?:^|(?<=[.!?]))[ \t]*(?:If you want|If you'd like|Se quiser|Se você quiser)\b[^.!?\n]*[.!?][ \t]*",
    re.IGNORECASE | re.MULTILINE,
)


def remove_offers(answer: str) -> str:
    """Remove every sentence that offers to do more, keeping the rest of the text and its paragraphs."""
    text = OFFER.sub("", answer)
    # Lines left empty by the removal, and spaces left at their ends
    text = re.sub(r"[ \t]+\n", "\n", text)

    return re.sub(r"\n{3,}", "\n\n", text).strip()


def add_default_asset(question: str, asset: str | None) -> str:
    """Tell the LLM which asset is selected in the interface, without overriding the question."""
    if asset is None:
        return question

    return f"{question}\n\nDefault asset: {asset}. If the question names another asset, use that one."


def parse_arguments(arguments: str) -> Any:
    """Read the arguments for the log. A malformed JSON is kept as text instead of breaking the loop."""
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return arguments


def run_agent(
    question: str,
    context: AgentContext,
    client: Any,
    model: str,
    history: list[Any] | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS,
    instructions: str | None = None,
    default_asset: str | None = None,
    finish: Callable[[str, list[dict[str, Any]]], str] | None = None,
) -> dict[str, Any]:
    """
    Answer a question, letting the LLM decide which tools to call and when to stop.

    Each turn of the loop sends the whole history to the LLM. If it asks for
    a tool, the result is appended and the loop goes on; if it does not, its
    text is the answer.

    Args:
        question: Question of the user, in any language.
        context: Session from build_agent_context.
        client: Client with the OpenAI Responses API (responses.create).
        model: LLM model.
        history: History returned by an earlier call, to continue a
            conversation. None starts a new one.
        max_tool_calls: Budget of tool calls for this question.
        instructions: Rules for a new conversation. None uses
            build_instructions.
        default_asset: Asset selected in the interface, used when the
            question names none.
        finish: Change to the text of a finished answer, made by the code
            before the citations are numbered. Gets the text and the call_log.

    Returns:
        answer (with numbered citations and its sources), call_log (tool,
        arguments and result of each call), stop_reason ("end_turn" or
        "max_tool_calls"), removed_citations (citations of chunks that
        search_kb did not return), history, input_tokens, output_tokens,
        cost_usd and as_of_cap.
    """
    if history is None:
        history = [{"role": "developer", "content": instructions or build_instructions(context.as_of_cap)}]
    # A new list: the caller's history is not changed
    history = [*history, {"role": "user", "content": add_default_asset(question, default_asset)}]

    call_log = []
    input_tokens = output_tokens = 0

    while True:
        # The notebook stopped the loop when the budget ended, which left a
        # function_call without its output and the user without an answer. Here
        # the LLM gets a last turn without tools, to answer with what it has
        has_budget = len(call_log) < max_tool_calls
        response = client.responses.create(
            model=model,
            input=history,
            tools=TOOLS,
            tool_choice="auto" if has_budget else "none",
            parallel_tool_calls=False,
            reasoning={"effort": REASONING_EFFORT},
        )
        history.extend(response.output)
        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens

        calls = [item for item in response.output if item.type == "function_call"]
        if not calls or not has_budget:
            break

        for call in calls:
            logger.info("tool call: %s %s", call.name, call.arguments)
            call_output = make_call(call, context)
            history.append(call_output)
            call_log.append({
                "tool": call.name,
                "arguments": parse_arguments(call.arguments),
                "result": json.loads(call_output["output"]),
            })

    stop_reason = "end_turn" if has_budget else "max_tool_calls"
    text = remove_offers(response.output_text)
    if finish is not None and stop_reason == "end_turn":
        text = finish(text, call_log)
    # The history keeps the chunk_ids, so the LLM still reads its own citations
    answer, removed_citations = cite_sources(text, call_log)

    return {
        "answer": answer,
        "call_log": call_log,
        "stop_reason": stop_reason,
        "removed_citations": removed_citations,
        "history": history,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": calc_cost(model, input_tokens, output_tokens),
        "as_of_cap": context.as_of_cap.isoformat(),
    }
