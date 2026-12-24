# -*- coding: utf-8 -*-
"""practicas/cap38_tabular_basico.py — Capítulo 38: de CSV a decisión, con un bosque.

Uso:      python cap38_tabular_basico.py
Requisitos (marcado 🔧 en el README):  pip install -r requirements-cap38.txt

Qué practicas (el proyecto del capítulo en miniatura):
  1. Baseline ANTES de modelo: ¿tu 'modelo complejo' le gana a lo tonto?
  2. Un bosque aleatorio sobre datos sintéticos con señal real y ruido.
  3. Importancias de variables: la primera mirada (SHAP llega después).

Rompe una cosa: sube class_sep a 0.3 (señal más débil) y mira cómo las
importancias empiezan a mentir. Ese es el motivo del "paso 5: explicar".
"""

try:
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
except ImportError:
    print("Necesitas scikit-learn:  pip install -r requirements-cap38.txt")
    raise SystemExit(1)

def main():
    X, y = make_classification(
        n_samples=2000, n_features=8, n_informative=4, n_redundant=1,
        class_sep=1.0, flip_y=0.08, random_state=17,
    )
    # La división que simula el futuro (paso 1 del proyecto del capítulo)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=17,
    )

    print("=" * 62)
    print("DE CSV A DECISIÓN: bosque vs. baseline (datos sintéticos)")
    print("=" * 62)

    # Paso 3 del proyecto: el baseline, la vara de medir
    trivial = max(sum(y_val) / len(y_val), 1 - sum(y_val) / len(y_val))
    print(f"\n[1] Baseline trivial (siempre la clase mayoritaria): {trivial:.3f}")

    # Paso 4: modelo lineal y bosque
    for nombre, modelo in (
        ("Regresión logística", LogisticRegression(max_iter=1000)),
        ("Bosque aleatorio (300 árboles)", RandomForestClassifier(n_estimators=300, random_state=17)),
    ):
        modelo.fit(X_train, y_train)
        acc = accuracy_score(y_val, modelo.predict(X_val))
        print(f"[2] {nombre:<30} exactitud en validación: {acc:.3f}")

    # Paso 5: la primera mirada interpretable
    bosque = RandomForestClassifier(n_estimators=300, random_state=17).fit(X_train, y_train)
    importancias = sorted(enumerate(bosque.feature_importances_), key=lambda t: -t[1])
    print("\n[3] Importancias de variables (top 4):")
    for idx, imp in importancias[:4]:
        print(f"    variable {idx}: {imp:.3f}")

    print()
    print("Lectura: el bosque suele ganar al lineal cuando hay interacciones;")
    print("pero mira el baseline: si tu mejora sobre lo trivial es del 2%,")
    print("tu problema puede ser de DATOS, no de modelo. Esa es la matriz")
    print("de decisión honesta del capítulo 38.")

if __name__ == "__main__":
    main()
