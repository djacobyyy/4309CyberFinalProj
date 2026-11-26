"""NSL-KDD loading + preprocessing. Fit on train, reuse on test/client."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
PREP_PATH = MODELS / "preprocessor.joblib"

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
        "label", "difficulty"]
CAT = ["protocol_type", "service", "flag"]


def load_raw(name):
    df = pd.read_csv(DATA / name, header=None, names=COLS)
    df = df.drop(columns=["difficulty"])
    y = (df.pop("label") != "normal").astype(int).to_numpy()  # normal=0, attack=1
    return df, y


def make_preprocessor(df):
    num = [c for c in df.columns if c not in CAT]
    ct = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", MinMaxScaler(clip=True), num),  # all features in [0,1] (good for CKKS)
    ])
    return ct.fit(df)


def load_dataset():
    """Returns X_train, y_train, X_test, y_test and saves the fitted preprocessor."""
    tr, ytr = load_raw("KDDTrain+.txt")
    te, yte = load_raw("KDDTest+.txt")
    ct = make_preprocessor(tr)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(ct, PREP_PATH)
    (MODELS / "feature_names.txt").write_text("\n".join(ct.get_feature_names_out()))
    # test columns are aligned to train categories (unseen categories -> all zeros)
    return ct.transform(tr), ytr, ct.transform(te), yte


def load_preprocessor():
    return joblib.load(PREP_PATH)


def preprocess_raw_df(df):
    """Client-side: raw 41-feature DataFrame -> model input matrix."""
    return load_preprocessor().transform(df)


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_dataset()
    print("train", Xtr.shape, "attack frac", ytr.mean())
    print("test ", Xte.shape, "attack frac", yte.mean())
    print("range", Xtr.min(), Xtr.max(), "test range", Xte.min(), Xte.max())
