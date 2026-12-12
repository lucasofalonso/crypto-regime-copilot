import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from crypto_regime_copilot.app.backends import LiveBackend, RecordedBackend
from crypto_regime_copilot.app.interface import build_interface
from crypto_regime_copilot.app.theme import FORCE_LIGHT, THEME
from crypto_regime_copilot.paths import PROJECT_ROOT

CSS_PATH = Path(__file__).parent / "assets" / "app.css"


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the chat with the agent in the browser.")
    parser.add_argument("--demo", action="store_true", help="Use the recorded answers even if there is an API key")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    load_dotenv(PROJECT_ROOT / ".env")
    is_demo = args.demo or not os.environ.get("OPENAI_API_KEY")
    backend = RecordedBackend() if is_demo else LiveBackend()

    build_interface(backend).launch(
        server_port=args.port,
        theme=THEME,
        css_paths=[CSS_PATH],
        js=FORCE_LIGHT,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
