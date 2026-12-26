
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]

COLUMNS_WITH_DIFFICULTY = FEATURE_COLUMNS + ["label", "difficulty"]
COLUMNS_WITHOUT_DIFFICULTY = FEATURE_COLUMNS + ["label"]


def load_dataset(filename):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    # Read the tab-separated dataset
    df = pd.read_csv(file_path, sep="\t", header=None)

    print(f"\nLoaded dataset: {filename}")
    print("Original shape:", df.shape)

    # Support both 42-column and 43-column NSL-KDD files
    if df.shape[1] == 43:
        df.columns = COLUMNS_WITH_DIFFICULTY
        df = df.drop(columns=["difficulty"])
    elif df.shape[1] == 42:
        df.columns = COLUMNS_WITHOUT_DIFFICULTY
    else:
        raise ValueError(
            f"Unexpected number of columns: {df.shape[1]}"
        )

    text_columns = ["protocol_type", "service", "flag", "label"]

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    df = df.dropna(subset=["label"]).copy()

    df["label"] = (
        df["label"]
        .str.rstrip(".")
        .str.lower()
        .map(lambda value: "Normal" if value == "normal" else "Attack")
    )

    X = df.drop(columns=["label"])
    y = df["label"]

    assert X.shape[1] == 41, (
        f"Expected 41 features, got {X.shape[1]}"
    )

    print("Cleaned dataset shape:", df.shape)
    print("Input features:", X.shape[1])
    print("Target labels:", y.nunique())
    print("\nClass distribution:")
    print(y.value_counts())

    return X, y


if __name__ == "__main__":
    X_train, y_train = load_dataset("KDDTrain+.TXT")
    X_test, y_test = load_dataset("KDDTest+.TXT")

    print("\nPREPROCESSING COMPLETED")
    print("Training features:", X_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing features:", X_test.shape)
    print("Testing labels:", y_test.shape)
