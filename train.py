import logging

import pandas as pd
import yaml

from src.features import build_features
from src.trainer import train_and_evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    logger.info("Loading data from %s …", cfg["data"]["output_path"])
    df = pd.read_csv(cfg["data"]["output_path"])
    logger.info("Loaded %d transactions  (fraud: %d / %.2f%%)",
                len(df), df["is_fraud"].sum(), df["is_fraud"].mean() * 100)

    logger.info("Building features …")
    df, feature_cols = build_features(df)
    logger.info("Feature columns: %s", feature_cols)

    logger.info("Starting training pipeline …")
    _, _, results = train_and_evaluate(df, feature_cols)

    print("\n" + "=" * 52)
    print("  TRAINING COMPLETE — FINAL RESULTS")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
