# 📉 Predição de Churn com Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)  
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-green)  
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Classification-orange)  
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-red)  
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

Projeto de Data Science focado em **previsão de cancelamento de clientes (Customer Churn)**, utilizando modelos supervisionados, otimização de threshold, interpretabilidade com SHAP e simulação de impacto financeiro.

O objetivo é simular um cenário real onde a empresa precisa **antecipar cancelamentos**, reduzir perda de receita e tomar decisões baseadas em risco preditivo.

Este projeto demonstra habilidades em **modelagem supervisionada, validação estatística, interpretabilidade de modelos, arquitetura de pipeline e visão de negócio orientada a impacto financeiro**.

---

## 🎯 Problema de Negócio

Empresas baseadas em assinatura enfrentam desafios como:

- Perda recorrente de clientes  
- Redução de receita previsível (MRR)  
- Alto custo de aquisição de novos clientes  
- Falta de priorização em campanhas de retenção  

**Pergunta central:**

> É possível prever quais clientes têm maior probabilidade de cancelar e estimar o impacto financeiro dessa perda?

---

## 🧠 Técnicas Utilizadas

- Limpeza e preparação de dados  
- Encoding de variáveis categóricas (One-Hot Encoding)  
- Padronização de variáveis numéricas  
- Validação cruzada com Stratified K-Fold  
- Modelos supervisionados:
  - Logistic Regression  
  - Random Forest  
  - XGBoost  
- Avaliação com ROC-AUC  
- Otimização de threshold baseada em F1-Score  
- Matriz de confusão  
- Curva ROC  
- Interpretabilidade com SHAP (global e local)  
- Simulação de impacto financeiro  
- Geração automática de relatório executivo em PDF  
- Logging estruturado  

---

## 🛠️ Tecnologias e Bibliotecas

- Python 3  
- Pandas  
- NumPy  
- Scikit-learn  
- XGBoost  
- Matplotlib  
- SHAP  
- ReportLab
- Logging

---

## 📁 Estrutura do Projeto

telecom-churn-prediction/
│
├── data/
│   └── merged_data.csv
│
├── logs/
│   └── projeto.log
│
├── notebook/
│   └── churn_analysis.ipynb
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── relatorio_churn.pdf
│
├── src/
│   ├── business.py
│   ├── data.py
│   ├── evaluation.py
│   ├── interpretability.py
│   ├── logger_config.py
│   ├── modeling.py
│   ├── pipeline.py
│   ├── preprocessing.py
│   ├── report.py
│   ├── threshold.py
│   └── config.py
│
├── app.py
├── main.py
├── README.md
└── requirements.txt

---

## ▶️ Como Executar o Projeto

### 1️⃣ Clonar o repositório

git clone https://github.com/GabeTheCake/Portfolio-analise-de-dados.git
cd seu-repositorio

### 2️⃣ Criar ambiente virtual

python -m venv venv

### 3️⃣ Ativar o ambiente

Windows:

venv\Scripts\activate

Linux / Mac:

source venv/bin/activate

### 4️⃣ Instalar dependências

pip install -r requirements.txt

---

## 🔎 Executar Pipeline Completo

python main.py

O pipeline executa automaticamente:

- Pré-processamento  
- Treinamento e comparação de modelos  
- Seleção automática do melhor modelo via ROC-AUC  
- Otimização de threshold  
- Avaliação estatística  
- Geração de gráficos  
- Análise de interpretabilidade com SHAP  
- Simulação de impacto financeiro  
- Geração de relatório executivo em PDF  

---

## 📈 Principais Resultados

- Melhor modelo selecionado automaticamente com base em ROC-AUC  
- Threshold otimizado para balancear precisão e recall  
- Identificação clara de clientes de alto risco  
- Estimativa do número de clientes em risco  
- Cálculo do impacto financeiro anual estimado  
- Cálculo de custo de campanha de retenção  

---

## 📊 Métricas do Modelo

- ROC-AUC para avaliação discriminativa  
- Precision, Recall e F1-Score  
- Matriz de confusão  
- Curva ROC  
- Threshold otimizado via maximização do F1-Score  

---

## 🔎 Interpretabilidade (SHAP)

O projeto gera automaticamente:

- SHAP Global: importância geral das variáveis  
- SHAP Local: explicação individual para um cliente específico  

Isso permite justificar decisões do modelo e aumenta a confiabilidade para stakeholders.

---

## 💰 Simulação de Impacto Financeiro

O pipeline calcula automaticamente:

- Número de clientes com alto risco de churn  
- Receita anual potencialmente perdida  
- Custo estimado de campanha de retenção  

Essa abordagem conecta o modelo técnico com decisão estratégica de negócio.

---

## 📄 Relatório Executivo Automático

O projeto gera automaticamente um relatório profissional em PDF contendo:

- Modelo selecionado  
- Métricas principais  
- Matriz de confusão  
- Curva ROC  
- SHAP global e local  
- Impacto financeiro estimado  
- Conclusão estratégica  

Simula entrega real para gestores ou diretoria.

---

## 📚 Notebook da Análise

O notebook com análise exploratória e explicação detalhada está disponível em:

notebook/churn_analysis.ipynb

---

## 🚀 Possíveis Melhorias Futuras

- Deploy como API (FastAPI ou Flask)  
- Dashboard interativo para acompanhamento de churn  
- Monitoramento de drift do modelo  
- Otimização de hiperparâmetros com GridSearch ou Optuna  
- Estratégia de uplift modeling para campanhas direcionadas  

---

## 👤 Autor

Gabriel  
Data Analytics | Data Science | Machine Learning  
Interesse em oportunidades remotas e internacionais  

---

## 📄 Licença

Este projeto está sob a licença MIT.