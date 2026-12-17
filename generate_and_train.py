import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb

os.makedirs("artifacts", exist_ok=True)
np.random.seed(42)

N_SAMPLES = 10000


def generate_synthetic_data(n=N_SAMPLES):
    lead_sources = ["Web", "Referral", "Cold Call", "Inbound", "Outbound"]
    industries = ["Technology", "Healthcare", "Finance", "Retail", "Manufacturing"]
    regions = ["North America", "Europe", "APAC", "MEA"]

    data = {
        "lead_source": np.random.choice(lead_sources, n, p=[0.25, 0.20, 0.15, 0.25, 0.15]),
        "industry": np.random.choice(industries, n),
        "region": np.random.choice(regions, n, p=[0.40, 0.30, 0.20, 0.10]),
        "deal_value": np.round(np.random.uniform(100, 500000, n), 2),
        "sales_cycle_days": np.random.randint(7, 366, n),
        "follow_ups": np.random.randint(0, 51, n),
        "product_demo": np.random.binomial(1, 0.60, n),
        "decision_maker_contacted": np.random.binomial(1, 0.55, n),
        "competitor_present": np.random.binomial(1, 0.45, n),
        "discount_offered": np.round(np.random.uniform(0, 30, n), 1),
        "rep_experience": np.random.randint(0, 31, n),
        "meeting_count": np.random.randint(0, 51, n),
        "proposal_sent": np.random.binomial(1, 0.62, n),
        "budget_confirmed": np.random.binomial(1, 0.52, n),
    }

    df = pd.DataFrame(data)

    # Non-linear latent score modeling realistic B2B deal outcomes (~58% Won, ~42% Lost)
    logit = (
        -2.4
        + 2.1 * df["budget_confirmed"]
        + 1.9 * df["decision_maker_contacted"]
        + 1.3 * (df["budget_confirmed"] & df["decision_maker_contacted"])
        + 1.4 * df["proposal_sent"]
        + 0.9 * df["product_demo"]
        - 1.6 * df["competitor_present"]
        - 0.008 * df["sales_cycle_days"]
        + 0.04 * df["follow_ups"]
        + 0.03 * df["meeting_count"]
        + 0.04 * df["rep_experience"]
        + 0.02 * df["discount_offered"]
        - 0.0000015 * df["deal_value"]
        + np.where(df["lead_source"] == "Referral", 0.7, 0.0)
        + np.where(df["lead_source"] == "Cold Call", -0.5, 0.0)
        + np.random.normal(0, 0.55, n)
    )

    prob = 1 / (1 + np.exp(-logit))
    df["deal_outcome"] = (prob >= 0.5).astype(int)
    return df


def main():
    print("Generating synthetic dataset (10,000 B2B sales opportunities)...")
    df = generate_synthetic_data()
    df.to_csv("artifacts/sales_data.csv", index=False)
    win_rate = df["deal_outcome"].mean() * 100
    print(f"Class Distribution -> Won: {win_rate:.1f}% | Lost: {100 - win_rate:.1f}%\n")

    feature_cols = [
        "lead_source", "industry", "region", "deal_value", "sales_cycle_days",
        "follow_ups", "product_demo", "decision_maker_contacted",
        "competitor_present", "discount_offered", "rep_experience",
        "meeting_count", "proposal_sent", "budget_confirmed"
    ]
    cat_cols = ["lead_source", "industry", "region"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X = df[feature_cols].copy()
    y = df["deal_outcome"].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    label_encoders = {}
    X_train = X_train_raw.copy()
    X_test = X_test_raw.copy()

    for col in cat_cols:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col])
        X_test[col] = le.transform(X_test[col])
        label_encoders[col] = le

    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    discrete_mask = [
        col in cat_cols + [
            "product_demo", "decision_maker_contacted",
            "competitor_present", "proposal_sent", "budget_confirmed"
        ]
        for col in feature_cols
    ]
    ig_scores = mutual_info_classif(X_train, y_train, discrete_features=discrete_mask, random_state=42)
    ig_ranking = sorted(zip(feature_cols, ig_scores), key=lambda x: x[1], reverse=True)

    print("--- Information Gain Feature Ranking ---")
    for feat, score in ig_ranking:
        print(f"  {feat:<26}: {score:.4f}")
    print()

    models = {
       # "Logistic Regression": LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42),
       "Logistic Regression": LogisticRegression(l1_ratio=0, C=1.0, max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss"
        )
    }

    print("--- Held-Out Test Set Performance (N = 2,000) ---")
    print(f"{'Model':<22} | {'Acc':<7} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'AUC-ROC':<7}")
    print("-" * 70)

    trained_models = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        trained_models[name] = clf
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds) * 100
        prec = precision_score(y_test, preds) * 100
        rec = recall_score(y_test, preds) * 100
        f1 = f1_score(y_test, preds) * 100
        auc = roc_auc_score(y_test, probs)
        print(f"{name:<22} | {acc:6.2f}% | {prec:6.2f}% | {rec:6.2f}% | {f1:6.2f}% | {auc:6.2f}")

    bundle = {
        "xgb_model": trained_models["XGBoost"],
        "rf_model": trained_models["Random Forest"],
        "lr_model": trained_models["Logistic Regression"],
        "label_encoders": label_encoders,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "X_train_sample": X_train.iloc[:500].values,
        "X_test": X_test,
        "y_test": y_test,
        "ig_ranking": ig_ranking,
    }

    with open("artifacts/model_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)

    print("\nSaved trained models and preprocessing artifacts to artifacts/model_bundle.pkl")


if __name__ == "__main__":
    main()
