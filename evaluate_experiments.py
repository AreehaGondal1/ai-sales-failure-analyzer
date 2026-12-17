import pickle
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc

with open("artifacts/model_bundle.pkl", "rb") as f:
    bundle = pickle.load(f)

X_test = bundle["X_test"]
y_test = bundle["y_test"]
models = {
    "XGBoost": bundle["xgb_model"],
    "Random Forest": bundle["rf_model"],
    "Logistic Regression": bundle["lr_model"],
}

# 1. Information Gain Bar Chart (Fig. 2)
feats, scores = zip(*reversed(bundle["ig_ranking"]))
plt.figure(figsize=(8, 5))
plt.barh(feats, scores, color="#4f46e5")
plt.xlabel("Information Gain (Mutual Information)")
plt.title("Feature Ranking via Information Gain")
plt.tight_layout()
plt.savefig("artifacts/fig2_information_gain.png", dpi=150)
plt.close()

# 2. Confusion Matrix for XGBoost (Fig. 3)
ConfusionMatrixDisplay.from_estimator(
    models["XGBoost"], X_test, y_test, display_labels=["Lost", "Won"], cmap="Blues"
)
plt.title("XGBoost Confusion Matrix (Test Set N=2,000)")
plt.tight_layout()
plt.savefig("artifacts/fig3_confusion_matrix.png", dpi=150)
plt.close()

# 3. Comparative ROC Curves (Fig. 4)
plt.figure(figsize=(7, 5))
for name, clf in models.items():
    probs = clf.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves Across Classifiers")
plt.legend()
plt.tight_layout()
plt.savefig("artifacts/fig4_roc_curves.png", dpi=150)
plt.close()

# 4. Global SHAP Summary Plot (Fig. 5)
explainer = shap.TreeExplainer(models["XGBoost"])
shap_values = explainer.shap_values(X_test[:500])
plt.figure()
shap.summary_plot(shap_values, X_test[:500], show=False)
plt.tight_layout()
plt.savefig("artifacts/fig5_global_shap.png", dpi=150)
plt.close()

print("All experimental plots saved in artifacts/ folder.")
