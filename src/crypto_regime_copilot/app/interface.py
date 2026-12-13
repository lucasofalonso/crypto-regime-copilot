"""The Gradio page: only layout and events. What is shown comes from backends.py and panel.py."""

import json
import logging
from collections.abc import Callable, Iterator
from datetime import date
from functools import lru_cache
from typing import Any

import gradio as gr
from openai import OpenAIError

from crypto_regime_copilot.agent.context import AgentContext, build_agent_context
from crypto_regime_copilot.agent.tools import TOOL_REGISTRY, execute_tool
from crypto_regime_copilot.app.backends import ASSETS, LANGUAGES, LiveBackend, RecordedBackend, name_analysis
from crypto_regime_copilot.app.panel import ANALYSIS_WARNINGS, EMPTY_PANEL, WAITING_PANEL, render_panel

logger = logging.getLogger(__name__)

HEADER = """
<div class="app-header">
  <svg viewBox="0 0 120 64" aria-hidden="true">
    <g stroke-width="2" stroke-linecap="round">
      <path d="M14 22v34M40 12v34M66 24v32M92 6v34" stroke="#B3D4DB"/>
      <rect x="8" y="30" width="12" height="18" rx="2" fill="#B3D4DB"/>
      <rect x="34" y="18" width="12" height="20" rx="2" fill="#D99E73"/>
      <rect x="60" y="32" width="12" height="16" rx="2" fill="#B3D4DB"/>
      <rect x="86" y="12" width="12" height="20" rx="2" fill="#D99E73"/>
    </g>
  </svg>
  <div>
    <h1>Crypto Regime Copilot</h1>
    <p class="subtitle">Bitcoin and Ethereum: indicators, similar days in the past, a model and notes that explain
    them.</p>
    <span class="badge">Educational project, not investment advice.</span>
  </div>
</div>
"""

MODE_BANNERS = {
    "demo": (
        '<div class="mode demo"><b>Recorded demo.</b> These are real answers of the agent, recorded earlier. Click a '
        "question or ask for a grounded analysis. To write your own questions, set OPENAI_API_KEY and start the app "
        "again.</div>"
    ),
    "live": (
        '<div class="mode live"><b>Live agent.</b> Each answer is written now by the LLM, with the tools reading the '
        "database and the registered models.</div>"
    ),
}

CANDLE_NOTE = (
    "Daily candles close at 00:00 UTC; today's candle is still open, so the latest available candle is yesterday's."
)

WELCOME = """
<div class="welcome">
  <h2>What do you want to know about the market?</h2>
  <p>The agent chooses its tools, reads the numbers of this project and cites its notes. The panel on the right shows
  each step.</p>
</div>
"""

# First arguments of each tool in the explorer
EXPLORER_ARGUMENTS = {
    name: {"query": "How do I read the drawdown?"} if name == "search_kb" else {"asset": "BTC-USD", "as_of": None}
    for name in TOOL_REGISTRY
}


def run_turn(message: str, run: Callable[[], dict[str, Any]], chat: list, history: list | None) -> Iterator[tuple]:
    """
    Show the user's message at once, then the answer and how it was built.

    Args:
        message: Text of the user's side of the chat.
        run: Function without arguments that returns the result of the agent.
        chat: Messages on the screen.
        history: History of the agent, kept as it was if the LLM fails.

    Yields:
        Chat, history, panel and an empty text box.
    """
    chat = [*chat, {"role": "user", "content": message}]
    yield chat, history, WAITING_PANEL, ""

    try:
        result = run()
    except OpenAIError as error:
        logger.exception("The LLM request failed")
        answer, panel = f"⚠️ The request to the LLM failed ({type(error).__name__}). Try again.", EMPTY_PANEL
    else:
        answer = ANALYSIS_WARNINGS.get(result["stop_reason"], result["answer"])
        history, panel = result["history"], render_panel(result)
        # The conversation does not go on from an analysis that was discarded
        if result["stop_reason"] in ANALYSIS_WARNINGS:
            history = None

    yield [*chat, {"role": "assistant", "content": answer}], history, panel, ""


@lru_cache(maxsize=1)
def get_explorer_context() -> AgentContext:
    """Prepare the session of the tools explorer only when it is used: the demo mode opens without a database."""
    return build_agent_context()


def explore_tool(name: str, arguments: str, as_of: str) -> dict[str, Any]:
    """Run a tool exactly as the agent does, date limit included, but with arguments written by the user."""
    try:
        context = build_agent_context(date.fromisoformat(as_of), base=get_explorer_context())
    except Exception as error:
        # Any failure here means that the project was not set up on this machine
        logger.exception("The tools explorer could not start")
        raise gr.Error("The tools need the database and the registered models: see the README.") from error

    return execute_tool(name, arguments, context)


def build_interface(backend: LiveBackend | RecordedBackend) -> gr.Blocks:
    """
    Build the page for a source of answers.

    Args:
        backend: LiveBackend, or RecordedBackend for the demo mode.

    Returns:
        The page, ready to launch.
    """
    is_demo = isinstance(backend, RecordedBackend)

    def ask(question: str, as_of: str, asset: str, chat: list, history: list | None) -> Iterator[tuple]:
        if not question.strip():
            yield chat, history, gr.skip(), ""
            return
        yield from run_turn(question, lambda: backend.ask(question, as_of, history, asset), chat, history)

    def analyze(asset: str, language: str, as_of: str) -> Iterator[tuple]:
        # An analysis has its own rules, so it starts a new conversation
        yield from run_turn(name_analysis(asset, language), lambda: backend.analyze(asset, language, as_of), [], None)

    def change_date(as_of: str) -> tuple:
        """Go to another analysis date: the conversation is cleared, because it may mention a later date."""
        try:
            as_of = min(date.fromisoformat(as_of).isoformat(), backend.last_date)
        except (TypeError, ValueError):
            as_of = backend.last_date
        return as_of, [], None, EMPTY_PANEL

    with gr.Blocks(title="Crypto Regime Copilot", fill_width=True) as page:
        history = gr.State(None)
        gr.HTML(HEADER, padding=False)
        gr.HTML(MODE_BANNERS["demo" if is_demo else "live"], padding=False)

        with gr.Sidebar(position="right", open=True, width=470, elem_id="side"), gr.Tabs():
            with gr.Tab("How the answer was built"):
                panel = gr.HTML(EMPTY_PANEL)
            with gr.Tab("Tools explorer"):
                gr.Markdown(
                    "Call a tool without the LLM. The arguments go through the same contract: try another asset, "
                    "a date after today, one that does not exist or an extra field. Needs the database."
                )
                first_tool = "get_indicators"
                tool = gr.Dropdown(list(TOOL_REGISTRY), value=first_tool, label="Tool")
                arguments = gr.Textbox(json.dumps(EXPLORER_ARGUMENTS[first_tool]), label="Arguments (JSON)", lines=2)
                run_button = gr.Button("Run the tool", variant="primary")
                tool_result = gr.JSON(label="Result")

        with gr.Row(elem_id="controls", equal_height=True):
            if is_demo:
                as_of = gr.Dropdown(backend.dates, value=backend.last_date, label="Analysis date", min_width=140)
            else:
                as_of = gr.DateTime(
                    backend.last_date, include_time=False, type="string", label="Analysis date", min_width=140
                )
            asset = gr.Dropdown(ASSETS, value=ASSETS[0], label="Asset", min_width=120)
            language = gr.Dropdown(list(LANGUAGES), value="English", label="Language", min_width=120)
            analyze_button = gr.Button("Grounded analysis", variant="primary", elem_id="analyze-btn", min_width=160)
        gr.HTML(
            f'<p class="dates-note">Latest available candle: <b>{backend.last_date}</b>. {CANDLE_NOTE}</p>',
            padding=False,
        )

        chatbot = gr.Chatbot(
            elem_id="chatbot",
            # Leaves room for the text box and the example questions on the same screen
            height="max(320px, calc(100vh - 560px))" if is_demo else "max(320px, calc(100vh - 530px))",
            show_label=False,
            placeholder=WELCOME,
            buttons=["copy"],
        )

        with gr.Row(elem_id="composer", equal_height=True):
            textbox = gr.Textbox(
                show_label=False,
                placeholder="Demo mode: click one of the questions below" if is_demo else "Ask about BTC or ETH…",
                interactive=not is_demo,
                container=False,
                scale=8,
            )
            send = gr.Button("Send", variant="primary", elem_id="send-btn", scale=1, interactive=not is_demo)
            clear = gr.Button("Clear", elem_id="clear-btn", scale=0, min_width=72)

        with gr.Row(elem_id="chips"):
            chips = [gr.Button(question, size="sm", elem_classes="chip") for question in backend.examples]

        outputs = [chatbot, history, panel, textbox]
        for event in [textbox.submit, send.click]:
            event(ask, [textbox, as_of, asset, chatbot, history], outputs)
        for chip in chips:
            # A button sends its own text as the question
            chip.click(ask, [chip, as_of, asset, chatbot, history], outputs)
        analyze_button.click(analyze, [asset, language, as_of], outputs)
        clear.click(lambda: ([], None, EMPTY_PANEL, ""), None, outputs)
        as_of.change(change_date, as_of, [as_of, chatbot, history, panel])

        tool.change(lambda name: json.dumps(EXPLORER_ARGUMENTS[name]), tool, arguments)
        run_button.click(explore_tool, [tool, arguments, as_of], tool_result)

    return page
