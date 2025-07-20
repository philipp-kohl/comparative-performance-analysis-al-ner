import os
from pathlib import Path

import pandas as pd

from main import download_results, artifact_store


def main():
    os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"

    data_path = Path("./mlflow/mlflow_metrics_jnlpba.csv")

    df = download_results("./google_sheet/experiments_mlflow_jnlpba.csv")
    df.to_csv(data_path)

    # df_accuracy_per_label = pd.concat(artifact_store["dev/bias_assessment/accuracy_per_label"])
    # df_accuracy_per_label.to_csv(f"./mlflow/accuracy_per_label.csv")
    #
    # df_bias = pd.concat(artifact_store["dev/bias_assessment/bias"])
    # df_bias.to_csv(f"./mlflow/bias.csv")
    #
    # df_bias_distr_diff = pd.concat(artifact_store["dev/bias_assessment/bias_distr_diff"])
    # df_bias_distr_diff.to_csv(f"./mlflow/bias_distr_diff.csv")
    #
    # df_bias_log_distr_diff = pd.concat(artifact_store["dev/bias_assessment/bias_log_distr_diff"])
    # df_bias_log_distr_diff.to_csv(f"./mlflow/bias_log_distr_diff.csv")
    #
    # df_error_per_label = pd.concat(artifact_store["dev/bias_assessment/error_per_label"])
    # df_error_per_label.to_csv(f"./mlflow/error_per_label.csv")
    #
    # df_data_distribution = pd.concat(artifact_store["dev/data_distribution"])
    # df_data_distribution.to_csv(f"./mlflow/data_distribution.csv")
    #
    # df_ece = pd.concat(artifact_store["dev/confidence_assessment/ece"])
    # df_ece.to_csv(f"./mlflow/ece.csv")

main()