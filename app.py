import os
import io
import base64
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from anthropic import Anthropic
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

load_dotenv()

app = Flask(__name__)

# Load serialized artifacts once at startup
with open("artifacts/model_bundle.pkl", "rb") as f:
    BUNDLE = pickle.load(f)

XGB_MODEL = BUNDLE["xgb_model"]
LABEL_ENCODERS = BUNDLE["label_encoders"]
SCALER = BUNDLE["scaler"]
FEATURE_COLS = BUNDLE["feature_cols"]
CAT_COLS = BUNDLE["cat_cols"]
NUM_COLS = BUNDLE["num_cols"]

SHAP_EXPLAINER = shap.TreeExplainer(XGB_MODEL)
LIME_EXPLAINER = LimeTabularExplainer(
    training_data=BUNDLE["X_train_sample"],
    feature_names=FEATURE_COLS,
    class_names=["Lost", "Won"],
    mode="classification",
    random_state=42
)

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
CLAUDE_CLIENT = Anthropic(api_key=ANTHROPIC_KEY) if (ANTHROPIC_KEY and ANTHROPIC_KEY != "your_anthropic_api_key_here") else None

HUMAN_NAMES = {
    "lead_source": "Lead Source",
    "industry": "Industry",
    "region": "Region",
    "deal_value": "Deal Value ($)",
    "sales_cycle_days": "Sales Cycle (Days)",
    "follow_ups": "Follow-Up Count",
    "product_demo": "Product Demo Given",
    "decision_maker_contacted": "Decision Maker Contacted",
    "competitor_present": "Competitor Present",
    "discount_offered": "Discount Offered (%)",
    "rep_experience": "Rep Experience (Yrs)",
    "meeting_count": "Meeting Count",
    "proposal_sent": "Proposal Sent",
    "budget_confirmed": "Budget Confirmed"
}


def preprocess_input(form_data: dict):
    row = {
        "lead_source": str(form_data["lead_source"]),
        "industry": str(form_data["industry"]),
        "region": str(form_data["region"]),
        "deal_value": float(form_data["deal_value"]),
        "sales_cycle_days": int(form_data["sales_cycle_days"]),
        "follow_ups": int(form_data["follow_ups"]),
        "product_demo": int(form_data["product_demo"]),
        "decision_maker_contacted": int(form_data["decision_maker_contacted"]),
        "competitor_present": int(form_data["competitor_present"]),
        "discount_offered": float(form_data["discount_offered"]),
        "rep_experience": int(form_data["rep_experience"]),
        "meeting_count": int(form_data["meeting_count"]),
        "proposal_sent": int(form_data["proposal_sent"]),
        "budget_confirmed": int(form_data["budget_confirmed"]),
    }
    df = pd.DataFrame([row])[FEATURE_COLS]
    for col in CAT_COLS:
        df[col] = LABEL_ENCODERS[col].transform(df[col])
    df[NUM_COLS] = SCALER.transform(df[NUM_COLS])
    return df, row


def generate_shap_chart(shap_vals: np.ndarray) -> str:
    sorted_idx = np.argsort(np.abs(shap_vals))
    sorted_features = [HUMAN_NAMES[FEATURE_COLS[i]] for i in sorted_idx]
    sorted_values = shap_vals[sorted_idx]
    colors = ["#ef4444" if v < 0 else "#10b981" for v in sorted_values]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=130)
    ax.barh(sorted_features, sorted_values, color=colors, height=0.65)
    ax.axvline(0, color="#64748b", linewidth=1, linestyle="--")
    ax.set_xlabel("SHAP Contribution (Log-Odds Impact on Deal Win)", fontsize=9, fontweight="bold")
    ax.set_title("Per-Prediction Feature Attribution (SHAP TreeExplainer)", fontsize=10.5, fontweight="bold", pad=10)
    ax.tick_params(axis="both", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_coaching_report(raw_input: dict, prediction: str, win_prob: float, top_drivers: list) -> str:
    drivers_text = "\n".join(
        [f"- {d['label']} (Value: {d['raw_value']}): SHAP impact = {d['shap_value']:+.3f}" for d in top_drivers]
    )

    prompt = f"""You are an expert B2B Enterprise Sales Coach. Analyze the following deal prediction and SHAP feature attribution evidence, and produce a structured, actionable coaching report.

Deal Details:
- Outcome Prediction: {prediction} (Win Probability: {win_prob:.1f}%)
- Deal Value: ${raw_input['deal_value']:,.2f} | Industry: {raw_input['industry']} | Region: {raw_input['region']}
- Sales Cycle: {raw_input['sales_cycle_days']} days | Meetings: {raw_input['meeting_count']} | Follow-ups: {raw_input['follow_ups']}
- Budget Confirmed: {'Yes' if raw_input['budget_confirmed'] else 'No'} | Decision Maker Contacted: {'Yes' if raw_input['decision_maker_contacted'] else 'No'}
- Product Demo: {'Yes' if raw_input['product_demo'] else 'No'} | Proposal Sent: {'Yes' if raw_input['proposal_sent'] else 'No'} | Competitor Present: {'Yes' if raw_input['competitor_present'] else 'No'}

Top Three SHAP-Derived Drivers:
{drivers_text}

Provide a clear, concise response strictly organized into these five markdown headings:
### 1. Deal Summary
### 2. Why This Deal Is At Risk
### 3. What Should Have Been Done Differently
### 4. Immediate Action Plan
(Include exactly three numbered, concrete next steps)
### 5. Key Lesson for Future Deals
"""

    if CLAUDE_CLIENT:
        try:
            response = CLAUDE_CLIENT.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        except Exception as e:
            return f"### API Notice\nClaude API error: {str(e)}\n\n" + fallback_report(raw_input, prediction, win_prob, top_drivers)

    return fallback_report(raw_input, prediction, win_prob, top_drivers)


def fallback_report(raw_input: dict, prediction: str, win_prob: float, top_drivers: list) -> str:
    d1, d2, d3 = top_drivers[0], top_drivers[1], top_drivers[2]
    return f"""### 1. Deal Summary
This ${raw_input['deal_value']:,.0f} opportunity in the **{raw_input['industry']}** sector ({raw_input['region']}) is currently predicted as **{prediction}** with a **{win_prob:.1f}%** win probability after {raw_input['sales_cycle_days']} days in the pipeline.

### 2. Why This Deal Is At Risk
SHAP TreeExplainer attribution identifies **{d1['label']}** (`{d1['shap_value']:+.3f}`), **{d2['label']}** (`{d2['shap_value']:+.3f}`), and **{d3['label']}** (`{d3['shap_value']:+.3f}`) as the primary drivers shaping this outcome. When key qualification milestones remain unverified or competitive pressure goes unaddressed, deal momentum stalls.

### 3. What Should Have Been Done Differently
Qualification gates—specifically confirming budget allocation and securing direct access to the economic buyer—should have been established prior to advancing the sales cycle or presenting commercial terms.

### 4. Immediate Action Plan
1. **Address {d1['label']} Immediately:** Schedule a targeted discovery checkpoint to resolve the status of {d1['label'].lower()} before committing further engineering or discounting resources.
2. **Multi-Thread Executive Alignment:** Request an executive sponsor briefing with the decision-maker to align ROI metrics directly with business priorities.
3. **Execute Competitive Differentiation:** Deliver a tailored value-comparison brief countering competitor positioning with verified customer proof points.

### 5. Key Lesson for Future Deals
Never advance opportunities past mid-pipeline without verified budget and decision-maker engagement; early qualification prevents late-stage pipeline attrition."""


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyzer")
def analyzer():
    return render_template("analyzer.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        payload = request.get_json()
        X_proc, raw_input = preprocess_input(payload)

        # Layer 1: Predictive AI (XGBoost)
        win_prob = float(XGB_MODEL.predict_proba(X_proc)[0][1]) * 100
        prediction = "WON" if win_prob >= 50.0 else "LOST"

        # Layer 2: Explainable AI (SHAP + LIME Cross-Validation)
        shap_raw = SHAP_EXPLAINER.shap_values(X_proc)
        if isinstance(shap_raw, list):
            shap_vals = shap_raw[1][0]
        else:
            shap_vals = shap_raw[0]

        lime_exp = LIME_EXPLAINER.explain_instance(
            X_proc.values[0], XGB_MODEL.predict_proba, num_features=14
        )

        factors = []
        for idx, col in enumerate(FEATURE_COLS):
            factors.append({
                "feature": col,
                "label": HUMAN_NAMES[col],
                "raw_value": raw_input[col],
                "shap_value": round(float(shap_vals[idx]), 4),
                "abs_shap": abs(float(shap_vals[idx]))
            })
        factors_sorted = sorted(factors, key=lambda x: x["abs_shap"], reverse=True)

        if prediction == "LOST":
            neg_drivers = [f for f in factors_sorted if f["shap_value"] < 0]
            top_three = neg_drivers[:3] if len(neg_drivers) >= 3 else factors_sorted[:3]
        else:
            top_three = factors_sorted[:3]

        lime_top3 = [item[0].split()[0] for item in lime_exp.as_list()[:3]]
        shap_top3_names = [f["feature"] for f in factors_sorted[:3]]
        overlap = len(set(shap_top3_names).intersection(set(lime_top3)))

        chart_b64 = generate_shap_chart(shap_vals)

        # Layer 3: Generative AI Coaching Report
        coaching_md = generate_coaching_report(raw_input, prediction, win_prob, top_three)

        return jsonify({
            "success": True,
            "prediction": prediction,
            "win_probability": round(win_prob, 1),
            "shap_chart": chart_b64,
            "factors": factors_sorted,
            "lime_agreement": f"{overlap}/3 Top Features Agreed (SHAP vs. LIME)",
            "coaching_report": coaching_md
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
