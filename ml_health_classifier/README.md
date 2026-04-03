# Classificador de risco em saúde (ML com dados sintéticos)

## Objetivo do projeto

Este projeto é um experimento introdutório de **aprendizado supervisionado**: a partir de indicadores numéricos (sintéticos) associados a um paciente, o sistema prevê se o indivíduo pode estar **em risco** de uma condição médica (rótulo binário). O foco é **educacional**: estrutura típica de um fluxo de ML (dados → treino → avaliação → comparação de modelos), sem usar dados reais ou dar conselhos clínicos.

## Conjunto de dados sintético

Os dados são gerados com `sklearn.datasets.make_classification`:

- **1000** amostras (linhas)
- **18** variáveis preditoras com nomes inspirados em saúde (idade, IMC, pressão, glicose, etc.)
- **Alvo binário** (`at_risk`): os valores das features são **artificiais**; os nomes servem apenas para tornar o exemplo mais intuitivo. **Não** devem ser interpretados como medições reais de pacientes.

## Algoritmos utilizados

1. **Regressão logística** — modelo linear probabilístico, rápido e interpretável (coeficientes em relação às variáveis). Base forte em estatística e medicina epidemiológica.
2. **Random Forest** — conjunto de árvores de decisão com *bagging*; lida bem com relações não lineares e interações, com menor risco de *overfitting* que uma única árvore profunda.
3. **XGBoost** (*gradient boosting*) — árvores em sequência que corrigem erros das anteriores; muito usado em competições e produção quando se busca alto desempenho preditivo.

## Por que esses algoritmos importam no aprendizado de máquina

- Cobrem **três famílias** comuns: **linear** (logística), **ensemble baseado em árvores paralelas** (floresta aleatória) e **boosting** (XGBoost).
- Permitem comparar **interpretabilidade** (logística) versus **flexibilidade** (florestas e boosting) e ver como métricas como **acurácia** e **matriz de confusão** se comportam no mesmo conjunto de teste.

## Como a IA pode ajudar na análise em saúde

De forma responsável e com dados adequados, técnicas de ML podem apoiar:

- Triagem e priorização de casos para revisão humana  
- Detecção de padrões em grandes volumes de sinais (sempre com validação clínica)  
- Apoio à pesquisa e epidemiologia  

**Limitações:** modelos não substituem diagnóstico médico; vieses nos dados, privacidade e regulamentação devem ser tratados com rigor. Este repositório usa apenas dados sintéticos para estudo.

## Como executar

```bash
cd ml_health_classifier
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Será exibida a análise exploratória, métricas por modelo e o arquivo `accuracy_comparison.png` com o gráfico de barras das acurácias.

## Estrutura

| Ficheiro | Descrição |
|----------|-----------|
| `main.py` | Pipeline completo com comentários passo a passo |
| `requirements.txt` | Dependências Python |
| `README.md` | Esta documentação |
