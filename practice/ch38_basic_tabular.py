# -*- coding: utf-8 -*-
"""practice/ch38_basic_tabular.py — Chapter 38: from CSV to decision, with a forest.

Usage:    python ch38_basic_tabular.py
Requirements (marked 🔧 in the README):  pip install -r requirements-ch38.txt

What you practice (the chapter's project in miniature):
  1. Baseline BEFORE model: does your 'complex model' beat the dumb one?
  2. A random forest on synthetic data with real signal and noise.
  3. Variable importances: the first look (SHAP comes later).

Break something: lower class_sep to 0.3 (weaker signal) and watch the
importances start to lie. That's the reason for "step 5: explain".
"""

try:
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
except ImportError:
    print("You need scikit-learn:  pip install -r requirements-ch38.txt")
    raise SystemExit(1)

def main():
    X, y = make_classification(
        n_samples=2000, n_features=8, n_informative=4, n_redundant=1,
        class_sep=1.0, flip_y=0.08, random_state=17,
    )
    # The split that simulates the future (step 1 of the chapter's project)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=17,
    )

    print("=" * 62)
    print("FROM CSV TO DECISION: forest vs. baseline (synthetic data)")
    print("=" * 62)

    # Step 3 of the project: the baseline, the yardstick
    trivial = max(sum(y_val) / len(y_val), 1 - sum(y_val) / len(y_val))
    print(f"\n[1] Trivial baseline (always the majority class): {trivial:.3f}")

    # Step 4: linear model and forest
    for name, model in (
        ("Logistic regression", LogisticRegression(max_iter=1000)),
        ("Random forest (300 trees)", RandomForestClassifier(n_estimators=300, random_state=17)),
    ):
        model.fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        print(f"[2] {name:<30} validation accuracy: {acc:.3f}")

    # Step 5: the first interpretable look
    forest = RandomForestClassifier(n_estimators=300, random_state=17).fit(X_train, y_train)
    importances = sorted(enumerate(forest.feature_importances_), key=lambda t: -t[1])
    print("\n[3] Variable importances (top 4):")
    for idx, imp in importances[:4]:
        print(f"    variable {idx}: {imp:.3f}")

    print()
    print("Reading: the forest usually beats the linear model when there are")
    print("interactions; but look at the baseline: if your gain over the trivial")
    print("one is 2%, your problem may be DATA, not the model. That's the honest")
    print("decision matrix of chapter 38.")

if __name__ == "__main__":
    main()
