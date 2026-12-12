import json
import logging
from typing import Any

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

    Returns:
        answer, call_log (tool, arguments and result of each call),
        stop_reason ("end_turn" or "max_tool_calls"), history, input_tokens,
        output_tokens, cost_usd and as_of_cap.
    """
    if history is None:
        history = [{"role": "developer", "content": instructions or build_instructions(context.as_of_cap)}]
    # A new list: the caller's history is not changed
    history = [*history, {"role": "user", "content": question}]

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

    return {
        "answer": response.output_text,
        "call_log": call_log,
        "stop_reason": "end_turn" if has_budget else "max_tool_calls",
        "history": history,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": calc_cost(model, input_tokens, output_tokens),
        "as_of_cap": context.as_of_cap.isoformat(),
    }
