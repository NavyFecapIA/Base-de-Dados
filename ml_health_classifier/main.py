"""
Classificação de risco de condição médica (dados sintéticos).
Compara Regressão Logística, Random Forest e XGBoost.
"""

# =============================================================================
# PASSO 1: Importar todas as bibliotecas necessárias
# =============================================================================
# numpy/pandas: manipulação numérica e tabelas
# matplotlib: gráficos
# sklearn: dados sintéticos, divisão treino/teste, modelos e métricas
# xgboost: classificador por gradient boosting
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from xgboost import XGBClassifier

# Semente fixa: os mesmos “dados aleatórios” e divisões em cada execução
RANDOM_STATE = 42


# =============================================================================
# PASSO 2: Gerar dataset sintético (1000 amostras, 18 features)
# =============================================================================
# make_classification cria um problema binário artificial controlado.
# - n_informative / n_redundant: parte das colunas tem estrutura útil para separar classes
# - O restante é ruído (como sensores pouco informativos no mundo real)
# - flip_y: pequena percentagem de rótulos trocados → classes menos separáveis
X, y = make_classification(
    n_samples=1000,
    n_features=18,
    n_informative=10,
    n_redundant=4,
    n_repeated=0,
    n_classes=2,
    n_clusters_per_class=2,
    flip_y=0.05,
    random_state=RANDOM_STATE,
)

# Nomes das colunas: apenas ilustrativos (os números não vêm de pacientes reais)
FEATURE_NAMES = [
    "age",
    "bmi",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "glucose_level",
    "cholesterol",
    "heart_rate",
    "oxygen_level",
    "physical_activity",
    "sleep_hours",
    "smoking_index",
    "family_history_score",
    "stress_level",
    "hydration_level",
    "medication_adherence",
    "exercise_minutes",
    "waist_circumference",
    "respiratory_rate",
]

TARGET_NAME = "at_risk"  # 0 = classe “baixo risco”, 1 = “possível risco” (sintético)


# =============================================================================
# PASSO 3: Converter matriz numpy + vetor de rótulos em DataFrame pandas
# =============================================================================
df = pd.DataFrame(X, columns=FEATURE_NAMES)
df[TARGET_NAME] = y


# =============================================================================
# PASSO 4: Análise exploratória básica (head, shape, resumo)
# =============================================================================
print("=" * 60)
print("ANÁLISE EXPLORATÓRIA")
print("=" * 60)
print("\nPrimeiras linhas (head):")
print(df.head())
print("\nDimensões — linhas e colunas (shape):", df.shape)
print("\nResumo estatístico (describe):")
print(df.describe())
print("\nQuantidade de exemplos por classe no alvo:")
print(df[TARGET_NAME].value_counts().sort_index())
print()


# =============================================================================
# PASSO 5: Separar X e y; dividir em treino (80%) e teste (20%)
# =============================================================================
X_data = df[FEATURE_NAMES]
y_data = df[TARGET_NAME]

X_train, X_test, y_train, y_test = train_test_split(
    X_data,
    y_data,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y_data,  # mesma proporção de classes em treino e teste
)

# Escalonamento: regressão logística compara pesos entre variáveis — escalas parecidas ajudam
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =============================================================================
# PASSO 6: Treinar Logistic Regression, Random Forest e XGBoost
# =============================================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    ),
}

# Guardamos acurácia, matriz de confusão e predições para comparar no fim
results = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        # Árvores não exigem as mesmas escalas; usamos os dados brutos de treino/teste
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # Métrica principal: proporção de predições corretas no teste
    acc = accuracy_score(y_test, y_pred)
    # Matriz de confusão: verdadeiros/falsos positivos e negativos
    cm = confusion_matrix(y_test, y_pred)
    results[name] = {"accuracy": acc, "confusion_matrix": cm, "y_pred": y_pred}

    print("=" * 60)
    print(f"MODELO: {name}")
    print("=" * 60)
    print(f"Acurácia no conjunto de teste: {acc:.4f}")
    print("\nMatriz de confusão [[TN, FP], [FN, TP]] em formato sklearn:")
    print(cm)
    print("\nRelatório (precision, recall, F1 por classe):")
    print(classification_report(y_test, y_pred, digits=4))
    print()


# =============================================================================
# PASSO 7: Comparar os três modelos e desenhar gráfico de barras (acurácia)
# =============================================================================
print("=" * 60)
print("COMPARAÇÃO DE ACURÁCIA ENTRE ALGORITMOS")
print("=" * 60)
comparison = pd.DataFrame(
    {"algoritmo": list(results.keys()), "acuracia": [results[k]["accuracy"] for k in results]}
).sort_values("acuracia", ascending=False)
print(comparison.to_string(index=False))
print()

fig, ax = plt.subplots(figsize=(8, 5))
cores = ["#2ecc71", "#3498db", "#9b59b6"]
bars = ax.bar(comparison["algoritmo"], comparison["acuracia"], color=cores)
ax.set_ylabel("Acurácia")
ax.set_xlabel("Algoritmo")
ax.set_title("Comparação de acurácia: Logistic Regression vs Random Forest vs XGBoost")
ax.set_ylim(0, 1.05)
for bar, val in zip(bars, comparison["acuracia"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"{val:.3f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("accuracy_comparison.png", dpi=150)
print("Gráfico guardado como: accuracy_comparison.png")
# Só abre janela interativa se o backend do matplotlib o suportar (evita aviso em servidores/CI)
if matplotlib.get_backend().lower() != "agg":
    plt.show()
