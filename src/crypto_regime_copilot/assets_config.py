import yaml

from crypto_regime_copilot.paths import PROJECT_ROOT

ASSETS_CONFIG_PATH = PROJECT_ROOT / "configs" / "assets.yaml"

with ASSETS_CONFIG_PATH.open(encoding="utf-8") as file:
    _assets_config = yaml.safe_load(file)

SOURCE = _assets_config["source"]
START_DATE = _assets_config["start_date"]
TIME_INTERVAL = _assets_config["interval"]

BTC_TICKER = _assets_config["assets"]["BTC"]["ticker"]
ETH_TICKER = _assets_config["assets"]["ETH"]["ticker"]