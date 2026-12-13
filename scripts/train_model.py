from crypto_regime_copilot.db.engine import get_engine
from crypto_regime_copilot.models.dataset import load_prices
from crypto_regime_copilot.models.training import CHAMPION, MODEL_NAME, load_champion, set_up_tracking, train_and_register


def main() -> None:
    set_up_tracking()
    version = train_and_register(load_prices(get_engine()))
    _, metadata = load_champion()

    print(f"Registered {MODEL_NAME} version {version} as {CHAMPION}, labels known until {metadata['labels_known_until']}")


if __name__ == "__main__":
    main()
