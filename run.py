import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file):
    """
    Configure application logging.
    """
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )


def write_error_metrics(output_file, version, message):
    """
    Write error metrics JSON.
    This must be written even when the job fails.
    """
    metrics = {
        "version": version,
        "status": "error",
        "error_message": message
    }

    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


def load_config(config_path):
    """
    Load and validate YAML configuration.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError("Config file not found")

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    except Exception as e:
        raise ValueError(f"Invalid YAML format: {str(e)}")

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure")

    required_fields = ["seed", "window", "version"]

    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing config field: {field}")

    if not isinstance(config["window"], int) or config["window"] <= 0:
        raise ValueError("window must be a positive integer")

    return config


def load_dataset(input_file):
    """
    Load and validate CSV dataset.
    """
    if not os.path.exists(input_file):
        raise FileNotFoundError("Input CSV file not found")

    try:
        df = pd.read_csv(input_file)
    except Exception:
        raise ValueError("Invalid CSV format")

    if df.empty:
        raise ValueError("Input file is empty")

    if "close" not in df.columns:
        raise ValueError("Missing required column: close")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="MLOps Technical Assessment"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-file", required=True)

    args = parser.parse_args()

    version = "v1"

    try:
        start_time = time.time()

        setup_logging(args.log_file)

        logging.info("=" * 50)
        logging.info("Job Started")

        # -------------------------
        # Load Config
        # -------------------------
        config = load_config(args.config)

        seed = config["seed"]
        window = config["window"]
        version = config["version"]

        np.random.seed(seed)

        logging.info(
            f"Config validated | seed={seed}, "
            f"window={window}, version={version}"
        )

        # -------------------------
        # Load Dataset
        # -------------------------
        df = load_dataset(args.input)

        logging.info(f"Rows loaded: {len(df)}")

        # -------------------------
        # Rolling Mean
        # -------------------------
        logging.info("Computing rolling mean")

        df["rolling_mean"] = (
            df["close"]
            .rolling(window=window)
            .mean()
        )

        # -------------------------
        # Signal Generation
        # -------------------------
        logging.info("Generating signals")

        df["signal"] = np.where(
            df["close"] > df["rolling_mean"],
            1,
            0
        )

        # Exclude NaN rolling mean rows
        valid_signals = df["rolling_mean"].notna()

        signal_rate = float(
            df.loc[valid_signals, "signal"].mean()
        )

        logging.info(
            f"Valid rows used for signal_rate: "
            f"{valid_signals.sum()}"
        )

        # -------------------------
        # Metrics
        # -------------------------
        latency_ms = int(
            (time.time() - start_time) * 1000
        )

        metrics = {
            "version": version,
            "rows_processed": int(len(df)),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        # Write metrics file
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)

        logging.info(f"Metrics summary: {metrics}")
        logging.info("Job completed successfully")
        logging.info("=" * 50)

        # Print metrics to stdout
        print(json.dumps(metrics, indent=2))

        sys.exit(0)

    except Exception as e:
        error_message = str(e)

        logging.exception("Job failed")

        write_error_metrics(
            args.output,
            version,
            error_message
        )

        sys.exit(1)


if __name__ == "__main__":
    main()