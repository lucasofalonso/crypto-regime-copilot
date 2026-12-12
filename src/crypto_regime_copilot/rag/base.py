import os
from datetime import date
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from crypto_regime_copilot.paths import PROJECT_ROOT
from crypto_regime_copilot.rag.context import build_context

INSTRUCTIONS = """
You are part of a RAG pipeline that answers questions about the crypto assets tracked by this
project (Bitcoin and Ethereum) and the indicators it computes.

Answer using only the provided context. If the answer is not in the context, say honestly that
you don't know.

The context has two sections:
- "Knowledge base": notes that explain the indicators. Each note starts with its chunk_id in
  square brackets and, for indicators, its status.
- "Indicator values": the values of the indicators for one asset on one date.

Rules:
- After every statement taken from the knowledge base, cite its chunk_id in square brackets,
  for example [drawdown_30d:pitfalls].
- An indicator with status "planned" is not computed by this project, and one with status
  "model_feature" is computed only for the regime model and not stored. You may explain what they
  mean, but never give a value for them.
- Take every number from the "Indicator values" section, exactly as written, and state the date
  it refers to. Never estimate, round differently or calculate new numbers.
- The values refer only to the date shown. If the question asks about another date or period,
  say that those values are not in the context.
- If a value is "not available", say so. Never replace it with the value of another indicator.
- End every answer with a short note that it is not investment advice: the purpose is to ground
  discussions about a crypto asset in statistics and context.
""".strip()

USER_PROMPT_TEMPLATE = """
QUESTION: {question}

CONTEXT:
{context}
""".strip()

# US dollars per million tokens (input, output), from the LLM Zoomcamp materials
# of May 2026. Check the OpenAI pricing page before relying on them.
LLM_PRICES = {"gpt-5.4-mini": (0.75, 4.50)}


def get_llm_client() -> OpenAI:
    """Create an OpenAI client with OPENAI_API_KEY from the environment or the .env file."""
    load_dotenv(PROJECT_ROOT / ".env")
    return OpenAI()


def get_llm_model() -> str:
    """
    Read the LLM model from LLM_MODEL, in the environment or the .env file.

    Unlike the embedding model, the LLM can change freely: nothing stored
    depends on it.

    Raises:
        ValueError: If LLM_MODEL is not set or empty.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    model = os.environ.get("LLM_MODEL")
    if not model:
        raise ValueError("LLM_MODEL is not set: add it to .env, for example LLM_MODEL=gpt-5.4-mini")
    return model


def calc_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost of a call in US dollars, or None for a model without a price in LLM_PRICES."""
    if model not in LLM_PRICES:
        return None
    input_price, output_price = LLM_PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


class RAGBase:
    """
    Fixed RAG pipeline: retrieve chunks and indicator values, build the prompt, call the LLM.

    rag() always runs the same steps in the same order (template method).
    Subclasses define only where the chunks and the values come from, in
    search() and get_indicator_values().
    """

    def __init__(
        self,
        llm_client: Any,
        instructions: str = INSTRUCTIONS,
        user_prompt_template: str = USER_PROMPT_TEMPLATE,
        filters: dict[str, str] | None = None,
        model: str | None = None,
    ):
        """
        Args:
            llm_client: Client with the OpenAI Responses API (responses.create).
            instructions: Rules for the LLM, sent as the developer message.
            user_prompt_template: Template with {question} and {context}.
            filters: Exact matches on kb_chunks columns, passed to the search.
                Empty by default: chunks without a stored value stay in the context, labeled.
            model: LLM model. None reads LLM_MODEL.
        """
        self.llm_client = llm_client
        self.instructions = instructions
        self.user_prompt_template = user_prompt_template
        self.filters = filters or {}
        self.model = model or get_llm_model()

    def search(self, query: str, num_results: int = 5) -> list[dict[str, Any]]:
        raise NotImplementedError("Subclasses define how to retrieve chunks")

    def get_indicator_values(self, asset: str, as_of: date | None = None) -> dict[str, Any] | None:
        raise NotImplementedError("Subclasses define where indicator values come from")

    def build_context(
        self, search_results: list[dict[str, Any]], indicator_values: dict[str, Any] | None
    ) -> str:
        return build_context(search_results, indicator_values)

    def build_prompt(
        self, query: str, search_results: list[dict[str, Any]], indicator_values: dict[str, Any] | None
    ) -> str:
        context = self.build_context(search_results, indicator_values)
        return self.user_prompt_template.format(question=query, context=context)

    def llm(self, prompt: str) -> Any:
        """Call the LLM and return the whole response, with the text and the token usage."""
        return self.llm_client.responses.create(
            model=self.model,
            input=[
                {"role": "developer", "content": self.instructions},
                {"role": "user", "content": prompt},
            ],
        )

    def rag(self, query: str, asset: str, as_of: date | None = None) -> dict[str, Any]:
        """
        Answer a question about an asset with the knowledge base and its indicator values.

        Args:
            query: Question in English.
            asset: Ticker, such as "BTC-USD".
            as_of: Date of the values. None means the latest.

        Returns:
            The answer, the retrieved chunk_ids, the date of the values (None
            without values), the prompt sent, the token usage and the cost.
        """
        search_results = self.search(query)
        indicator_values = self.get_indicator_values(asset, as_of)
        prompt = self.build_prompt(query, search_results, indicator_values)
        response = self.llm(prompt)
        usage = response.usage

        return {
            "answer": response.output_text,
            "chunk_ids": [chunk["chunk_id"] for chunk in search_results],
            "indicator_date": indicator_values["date"] if indicator_values else None,
            "prompt": prompt,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost_usd": calc_cost(self.model, usage.input_tokens, usage.output_tokens),
        }
