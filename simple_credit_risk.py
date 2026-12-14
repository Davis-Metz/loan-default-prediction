"""
SIMPLE VERSION: Can we predict which loans default, and who should we approve?
Data: Kaggle "Lending Club loan data" (accepted loans CSV).
Packages: pandas, scikit-learn, matplotlib (all preinstalled in Colab/Kaggle).
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

PATH = r"C:\Users\Davis Metz\Downloads\loan-default-predcition\accepted_2007_to_2018Q4.csv.gz"
# 1. Load only the columns we need
cols = ["loan_status", "issue_d", "loan_amnt", "term", "int_rate", "annual_inc",
        "dti", "revol_util", "open_acc", "funded_amnt", "total_pymnt"]
df = pd.read_csv(PATH, usecols=cols)

# 2. Clean: keep finished loans, build the target
df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].dropna()
df["default"] = (df["loan_status"] == "Charged Off").astype(int)
df["term"] = df["term"].str.extract(r"(\d+)").astype(int)
df["year"] = pd.to_datetime(df["issue_d"], format="%b-%Y").dt.year

# 3. Split by TIME (older loans train, newer loans test)
features = ["loan_amnt", "term", "int_rate", "annual_inc", "dti", "revol_util", "open_acc"]
train = df[df["year"] <= 2014].sample(100_000, random_state=42)
test = df[df["year"].between(2015, 2016)].copy()

# 4. Two models: simple baseline vs. a stronger one
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42),
}
for name, m in models.items():
    m.fit(train[features], train["default"])
    test[name] = m.predict_proba(test[features])[:, 1]
    print(name, "ROC-AUC:", round(roc_auc_score(test["default"], test[name]), 3))

# 5. Business question: which approval cutoff makes the most money?
# Real profit per loan = cash received - amount lent (only used to SCORE, never to train)
test["profit"] = test["total_pymnt"] - test["funded_amnt"]
cutoffs = [c / 100 for c in range(5, 61, 5)]
profits = [test.loc[test["Random Forest"] < c, "profit"].sum() / 1e6 for c in cutoffs]

plt.plot(cutoffs, profits, marker="o")
plt.axhline(test["profit"].sum() / 1e6, color="gray", ls="--", label="Approve everyone")
plt.xlabel("Approve if predicted default risk is below")
plt.ylabel("Total profit ($M)")
plt.legend()
plt.title("Profit vs. approval cutoff")
best = max(zip(cutoffs, profits), key=lambda x: x[1])
approval = (test["Random Forest"] < best[0]).mean()
print(f"Best cutoff: {best[0]:.2f} | profit ${best[1]:.0f}M | approval rate {approval:.0%}")
print(f"Approve everyone: ${test['profit'].sum()/1e6:.0f}M | test loans: {len(test):,} | default rate: {test['default'].mean():.1%}")
plt.savefig("profit_vs_cutoff.png", dpi=150)
plt.show()
