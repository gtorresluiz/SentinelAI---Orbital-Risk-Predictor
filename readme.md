# 🛰️ SentinelAI — Orbital Risk Predictor

> Previsão de risco de colisão orbital usando Machine Learning aplicado a dados reais de rastreamento espacial.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-F1%2099%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)
![ODS](https://img.shields.io/badge/ODS%209-Inovação%20e%20Infraestrutura-orange)

---

## 📋 Índice

- [Contexto do Problema](#-contexto-do-problema)
- [Objetivos de Desenvolvimento Sustentável](#-objetivos-de-desenvolvimento-sustentável)
- [Fonte dos Dados](#-fonte-dos-dados)
- [Estrutura do Repositório](#-estrutura-do-repositório)
- [Metodologia](#-metodologia)
- [Modelos Testados](#-modelos-testados)
- [Resultados](#-resultados)
- [Interpretabilidade com SHAP](#-interpretabilidade-com-shap)
- [Como Executar](#-como-executar)
- [Exemplos de Uso](#-exemplos-de-uso)
- [Tecnologias Utilizadas](#-tecnologias-utilizadas)
- [Equipe](#-equipe)

---

## 🌌 Contexto do Problema

Há mais de **27.000 objetos rastreados em órbita terrestre**, incluindo satélites ativos, estágios de foguetes e detritos espaciais. Esse número cresce continuamente com cada novo lançamento e cada colisão.

Dois eventos históricos ilustram a gravidade do problema:

| Evento | Ano | Detritos gerados |
|---|---|---|
| Destruição do Fengyun-1C (China) | 2007 | ~3.000 fragmentos rastreáveis |
| Colisão Iridium 33 × Cosmos 2251 | 2009 | ~2.000 fragmentos rastreáveis |

Esses detritos viajam a velocidades de **7 a 8 km/s** em órbita baixa (LEO). Uma colisão com um objeto de apenas **1 cm** pode destruir um satélite completamente. O fenômeno conhecido como **Síndrome de Kessler** descreve um cenário em que colisões em cascata tornam determinadas órbitas completamente inutilizáveis.

### O que o SentinelAI resolve?

O **SentinelAI** aplica Machine Learning a parâmetros orbitais reais (TLE — Two-Line Element sets) para **classificar automaticamente o nível de risco de colisão** de qualquer objeto rastreado em três categorias:

- 🟢 **BAIXO** — objeto em órbita estável, sem indicadores críticos
- 🟡 **MÉDIO** — parâmetros de atenção, monitoramento recomendado
- 🔴 **ALTO** — múltiplos indicadores de instabilidade orbital

---

## 🎯 Objetivos de Desenvolvimento Sustentável

Este projeto está alinhado ao **ODS 9 — Indústria, Inovação e Infraestrutura** da ONU:

> *"Construir infraestruturas resilientes, promover a industrialização inclusiva e sustentável e fomentar a inovação."*

A infraestrutura espacial é crítica para comunicações globais, previsão do tempo, agricultura de precisão, navegação e monitoramento ambiental. Proteger essa infraestrutura contra colisões é um desafio de engenharia com impacto direto na sociedade.

---

## 📡 Fonte dos Dados

### API CelesTrak — General Perturbations (GP)

Os dados foram coletados via **[CelesTrak](https://celestrak.org)**, mantido por T.S. Kelso, que distribui o catálogo oficial de objetos rastreados pelo **US Space Surveillance Network (USSPACECOM)**.

**Endpoint utilizado:**
```
GET https://celestrak.org/NORAD/elements/gp.php?GROUP={grupo}&FORMAT=JSON
```

**Grupos coletados:**

| Grupo | Descrição | Objetos |
|---|---|---|
| `cosmos-2251-debris` | Detritos da colisão de 2009 | ~587 |
| `fengyun-1c-debris` | Detritos do satélite destruído em 2007 | ~1.900 |
| `iridium-33-debris` | Detritos da colisão Iridium 33 | ~108 |
| `stations` | ISS e estações orbitais tripuladas | ~26 |
| `gps-ops` | Satélites GPS operacionais (MEO) | ~32 |

**Total coletado: 2.652 objetos — 28 colunas**

### Parâmetros orbitais (formato OMM)

| Coluna | Tipo | Descrição |
|---|---|---|
| `MEAN_MOTION` | float | Revoluções por dia |
| `ECCENTRICITY` | float | Excentricidade orbital (0=circular) |
| `INCLINATION` | float | Inclinação em graus |
| `BSTAR` | float | Coeficiente de arrasto balístico |
| `MEAN_MOTION_DOT` | float | Taxa de variação do movimento médio |
| `RA_OF_ASC_NODE` | float | Ascensão reta do nodo ascendente |
| `ARG_OF_PERICENTER` | float | Argumento do perigeu |
| `MEAN_ANOMALY` | float | Anomalia média |

### Features derivadas (engenharia de atributos)

Calculadas via **3ª Lei de Kepler** a partir dos elementos orbitais:

| Feature | Fórmula |
|---|---|
| `SEMI_EIXO_KM` | `(μ / n²)^(1/3)` onde `n` em rad/s |
| `ALTITUDE_MEDIA_KM` | `semi_eixo − R_Terra (6371 km)` |
| `PERIGEU_KM` | `a·(1−e) − R_Terra` |
| `APOGEU_KM` | `a·(1+e) − R_Terra` |
| `PERIODO_MIN` | `1440 / MEAN_MOTION` |
| `FAIXA_ORBITAL` | LEO / MEO / GEO / HEO por altitude |
| `OBJECT_TYPE` | DEBRIS / PAYLOAD (inferido pelo grupo) |
| `IDADE_TLE_DIAS` | Dias desde o EPOCH do elemento |

### Label de risco (heurística baseada em física orbital)

Como não existe um label de risco oficial no catálogo, construímos uma **heurística baseada em literatura espacial**:

```python
# Score acumulado por critérios físicos
perigeu < 400 km        → +4 pts  # zona de máxima densidade de tráfego
perigeu < 600 km        → +2 pts
perigeu < 900 km        → +1 pt
eccentricity > 0.05     → +2 pts  # cruza múltiplas faixas de altitude
eccentricity > 0.01     → +1 pt
|BSTAR| > 5e-4          → +3 pts  # arrasto muito alto = trajetória instável
|BSTAR| > 1e-4          → +1 pt
MEAN_MOTION_DOT > 1e-5  → +2 pts  # órbita decaindo rapidamente
MEAN_MOTION_DOT > 0     → +1 pt
OBJECT_TYPE = DEBRIS    → +1 pt   # não manobrável

# Thresholds por percentil (garante distribuição equilibrada)
score ≤ p33 → BAIXO | score ≤ p66 → MEDIO | score > p66 → ALTO
```

**Distribuição final:**

| Classe | Quantidade | Proporção |
|---|---|---|
| MEDIO | 1.015 | 38% |
| BAIXO | 942 | 36% |
| ALTO | 695 | 26% |

---

## 📁 Estrutura do Repositório

```
sentinelai/
│
├── 📓 notebooks/
│   ├── 01_coleta_dados_orbitais.ipynb   # Coleta via API CelesTrak + engenharia de features
│   └── 02_modelo_preditivo.ipynb        # EDA + K-Means + RF + XGBoost + SHAP
│
├── 📊 data/
│   └── dados_orbitais.csv               # Dataset gerado (2.652 × 28)
│
├── 🤖 models/
│   ├── model_rf.pkl                     # Random Forest treinado
│   ├── model_xgb.pkl                    # XGBoost treinado
│   ├── scaler.pkl                       # StandardScaler ajustado
│   └── features.pkl                     # Lista de features na ordem correta
│
├── 🌐 app.py                            # Aplicação Streamlit
├── requirements.txt                     # Dependências do projeto
├── .gitignore
└── README.md
```

---

## 🔬 Metodologia

O projeto segue um pipeline completo de ML:

```
API CelesTrak
     │
     ▼
Coleta de dados (5 grupos, ~2.652 objetos)
     │
     ▼
Engenharia de Features (Lei de Kepler → perigeu, apogeu, semi-eixo)
     │
     ▼
Criação do Label (heurística física → BAIXO / MEDIO / ALTO)
     │
     ▼
EDA (distribuições, correlações, boxplots por classe)
     │
     ├──► Clusterização (K-Means + Elbow + Silhouette + PCA 2D)
     │
     └──► Classificação
              ├── Random Forest
              └── XGBoost
                    │
                    ▼
              Cross-Validation 5-fold
                    │
                    ▼
              Comparação de modelos
                    │
                    ▼
              SHAP (interpretabilidade)
                    │
                    ▼
              Deploy — Streamlit
```

### Pré-processamento

- **Drop** de colunas não informativas: IDs, strings, `FAIXA_ORBITAL` (99% LEO), `OBJECT_TYPE` (98% DEBRIS)
- **Encoding** do target: `BAIXO=0`, `MEDIO=1`, `ALTO=2`
- **StandardScaler** em todas as features numéricas
- **Train/test split**: 80/20 estratificado por classe

### Features utilizadas no modelo (11 features)

```python
FEATURES = [
    'MEAN_MOTION', 'ECCENTRICITY', 'INCLINATION',
    'RA_OF_ASC_NODE', 'ARG_OF_PERICENTER', 'MEAN_ANOMALY',
    'BSTAR', 'MEAN_MOTION_DOT', 'MEAN_MOTION_DDOT',
    'REV_AT_EPOCH', 'PERIODO_MIN', 'SEMI_EIXO_KM',
    'ALTITUDE_MEDIA_KM', 'PERIGEU_KM', 'APOGEU_KM', 'IDADE_TLE_DIAS'
]
```

---

## 🤖 Modelos Testados

### 1. K-Means (Clusterização — não supervisionado)

Objetivo: descobrir agrupamentos naturais nos dados **sem usar o label**, e verificar se o modelo consegue separar perfis de risco apenas pela física orbital.

- Método de seleção do K: **Elbow** + **Silhouette Score**
- Visualização: **PCA 2D** (redução de dimensionalidade)
- Análise: comparação entre clusters encontrados e `NIVEL_RISCO` real

### 2. Random Forest (Classificação — supervisionado)

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=5,
    random_state=42
)
```

### 3. XGBoost (Classificação — supervisionado)

```python
XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',
    random_state=42
)
```

---

## 📊 Resultados

### Comparação dos modelos de classificação

| Modelo | Accuracy | F1-macro | CV F1 mean | CV F1 std |
|---|---|---|---|---|
| Random Forest | 98.68% | 98.68% | 99.09% | ±0.0037 |
| **XGBoost** | **98.87%** | **98.92%** | **99.19%** | ±0.0066 |

✅ **Melhor modelo: XGBoost** — maior F1-macro e CV mean com desvio padrão aceitável.

### Métricas detalhadas — XGBoost

| Classe | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| BAIXO | 0.99 | 0.98 | 0.99 | 189 |
| MEDIO | 0.98 | 0.99 | 0.99 | 203 |
| ALTO | 0.99 | 0.99 | 0.99 | 139 |
| **macro avg** | **0.99** | **0.99** | **0.99** | **531** |

> ⚠️ **Nota sobre a performance:** A accuracy de ~99% reflete o fato de que o label foi gerado por heurística baseada nas mesmas features usadas no modelo. O modelo aprendeu a regra com alta fidelidade. Em produção real, o modelo seria validado com dados de conjunções orbitais reais (ex: CDMs da NASA/ESA).

---

## 🔍 Interpretabilidade com SHAP

O projeto utiliza **SHAP (SHapley Additive exPlanations)** para explicar as decisões do XGBoost.

### Top 5 features mais importantes

| Feature | SHAP importance | Interpretação física |
|---|---|---|
| `BSTAR` | 0.172 | Arrasto balístico alto → trajetória imprevisível → maior risco |
| `MEAN_MOTION_DOT` | 0.109 | Taxa de decaimento positiva → órbita perdendo altitude |
| `ECCENTRICITY` | 0.094 | Órbita elíptica → cruza múltiplas faixas de densidade |
| `PERIGEU_KM` | 0.030 | Altitude mínima baixa → passa pela zona mais congestionada |
| `APOGEU_KM` | 0.029 | Altitude máxima complementa o perfil da excentricidade |

### Interpretação

O SHAP confirma que o modelo aprendeu física orbital real:

- **BSTAR** (arrasto) é o preditor dominante — objetos com alto coeficiente de arrasto têm trajetórias que decaem de forma imprevisível, aumentando a probabilidade de cruzar o caminho de outros objetos
- **MEAN_MOTION_DOT** positivo indica que a órbita está acelerando (decaindo), sinal clássico de reentrada iminente
- **ECCENTRICITY** alta significa que o objeto varia muito de altitude ao longo de cada órbita, cruzando múltiplas faixas de densidade de tráfego

---

## ⚙️ Como Executar

### Pré-requisitos

- Python 3.10+
- pip

### 1. Clone o repositório

```bash
git clone https://github.com/seu-usuario/sentinelai.git
cd sentinelai
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Colete os dados (opcional — dataset já incluído)

```bash
jupyter notebook notebooks/01_coleta_dados_orbitais.ipynb
```

> Execute todas as células. O notebook vai consumir a API do CelesTrak e gerar `data/dados_orbitais.csv` automaticamente. Não requer autenticação.

### 4. Treine os modelos (opcional — modelos já incluídos)

```bash
jupyter notebook notebooks/02_modelo_preditivo.ipynb
```

> Execute todas as células. Gera `model_rf.pkl`, `model_xgb.pkl`, `scaler.pkl` e `features.pkl` na pasta `models/`.

### 5. Execute o app

```bash
streamlit run app.py
```

Acesse em: `http://localhost:8501`

---

## 🧪 Exemplos de Uso

### Exemplo 1 — Detrito de alto risco (FENGYUN 1C DEB)

Parâmetros típicos de um fragmento do evento Fengyun 2007:

| Parâmetro | Valor | Interpretação |
|---|---|---|
| MEAN_MOTION | 13.63 rev/dia | Órbita LEO (~1.030 km) |
| ECCENTRICITY | 0.0283 | Levemente elíptica |
| BSTAR | 0.002788 | Arrasto muito alto |
| MEAN_MOTION_DOT | alto positivo | Decaindo rapidamente |

**Resultado esperado: 🔴 ALTO — 100% de probabilidade**

---

### Exemplo 2 — Satélite GPS operacional (baixo risco)

| Parâmetro | Valor | Interpretação |
|---|---|---|
| MEAN_MOTION | ~2.0 rev/dia | Órbita MEO (~20.200 km) |
| ECCENTRICITY | ~0.001 | Praticamente circular |
| BSTAR | ~0.0 | Arrasto desprezível em MEO |
| MEAN_MOTION_DOT | ~0.0 | Órbita estável |

**Resultado esperado: 🟢 BAIXO — alta confiança**

---

### Exemplo 3 — Botão "Exemplo aleatório"

Na sidebar do app, clique em **🎲 Exemplo aleatório do dataset** para carregar automaticamente os parâmetros de um objeto real do catálogo. O nome do objeto aparece em destaque (ex: `COSMOS 2251 DEB`, `CREW DRAGON 12`, `IRIDIUM 33 DEB`).

---

## 🛠️ Tecnologias Utilizadas

| Categoria | Tecnologia |
|---|---|
| Linguagem | Python 3.10+ |
| Coleta de dados | `requests` + CelesTrak GP API |
| Manipulação de dados | `pandas`, `numpy` |
| Machine Learning | `scikit-learn`, `xgboost` |
| Interpretabilidade | `shap` |
| Visualização | `matplotlib`, `seaborn` |
| Deploy | `streamlit` |
| Persistência de modelos | `joblib` |
| Ambiente | Jupyter Notebook / VS Code |

### requirements.txt

```
pandas>=2.0
numpy>=1.24
requests>=2.31
scikit-learn>=1.3
xgboost>=2.0
shap>=0.44
matplotlib>=3.7
seaborn>=0.12
streamlit>=1.28
joblib>=1.3
jupyter>=1.0
```

---

## 📚 Referências

- **CelesTrak** — T.S. Kelso: https://celestrak.org
- **US Space Surveillance Network** — catálogo oficial: https://www.space-track.org
- **ESA Space Debris Office**: https://www.esa.int/Space_Safety/Space_Debris
- **NASA Orbital Debris Program Office**: https://orbitaldebris.jsc.nasa.gov
- **Lundberg & Lee (2017)** — A Unified Approach to Interpreting Model Predictions (SHAP): https://arxiv.org/abs/1705.07874
- **Kelso, T.S.** — Frequently Asked Questions: Two-Line Element Set Format: https://celestrak.org/columns/v04n03/
- **ODS 9 — ONU**: https://sdgs.un.org/goals/goal9

---

## 👥 Equipe

Desenvolvido como projeto final da disciplina **Generative AI For Engineering (GAIE)** — FIAP

| Nome | RM |
|---|---|
| [Gabriel Torres Luiz] | RM 98600 |
| [Eduardo Fedeli Souza] | RM 550132 |
| [Otavio Vitoriano da Silva] | RM 552012 |
| [Rodrigo Resende Viana] | RM 551057 |
| [Caíque Chagas Nitta] | RM 551943 |

---

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

---

<p align="center">
  🛰️ <strong>SentinelAI</strong> — porque o espaço é de todos, e protegê-lo é responsabilidade de todos.<br>
  <em>Feito com dados reais, física orbital e Machine Learning.</em>
</p>