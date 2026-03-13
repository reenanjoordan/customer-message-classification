# Customer Message Classification Pipeline

## Visão Geral

Este projeto implementa um pipeline automatizado para classificação de mensagens de clientes utilizando técnicas de Processamento de Linguagem Natural (NLP) e Machine Learning.

O objetivo da solução é demonstrar uma abordagem estruturada e escalável para classificação automática de mensagens, algo comum em cenários de atendimento ao cliente, suporte técnico e análise de interações digitais.

O projeto foi desenvolvido como parte de um case técnico para uma posição de **Analista de Automação e IA Sênior**, com foco em:

* automação de pipeline
* organização de projeto
* aplicação de NLP
* boas práticas de engenharia de dados

---

## Estrutura do Projeto

```
customer-message-classification
│
├── assets
│   └── category_distribution.png
│
├── data
│   ├── raw
│   │   └── CASE_TECNICO.xlsx
│   └── processed
│
├── notebooks
│   └── eda_analysis.ipynb
│
├── src
│   ├── data_processing.py
│   ├── train_model.py
│   └── predict.py
│
├── models
│
├── output
│
├── main.py
├── requirements.txt
└── README.md
```

### Descrição das Pastas

**assets**
Contém arquivos de visualização gerados automaticamente pelo pipeline, como gráficos de distribuição de categorias.

**data/raw**
Contém os dados originais utilizados no projeto.

**data/processed**
Reservado para possíveis transformações ou dados intermediários.

**notebooks**
Contém o notebook de análise exploratória (EDA).

**src**
Contém os módulos principais da aplicação:

* carregamento de dados
* treinamento de modelo
* geração de previsões

**models**
Armazena os modelos treinados e o vetor TF-IDF serializado.

**output**
Contém os resultados gerados pelo pipeline de classificação.

---

## Pipeline de Processamento

O pipeline executa as seguintes etapas:

1. Carregamento do dataset
2. Preparação dos dados
3. Vetorização de texto utilizando TF-IDF
4. Treinamento de modelos de classificação
5. Comparação de desempenho entre modelos
6. Seleção automática do melhor modelo
7. Geração de previsões para o dataset de mensagens
8. Exportação dos resultados para Excel

---

## Modelos Testados

Durante o treinamento foram avaliados dois algoritmos de classificação:

* Logistic Regression
* Random Forest

O pipeline compara automaticamente o desempenho entre os modelos e seleciona aquele com maior acurácia.

---

## Tecnologias Utilizadas

Este projeto utiliza as seguintes tecnologias:

* Python
* Pandas
* NumPy
* Scikit-learn
* TF-IDF Vectorization
* Matplotlib
* Seaborn
* OpenPyXL
* Joblib

---

## Instalação

### 1. Criar ambiente virtual

```
python -m venv venv
```

### 2. Ativar ambiente virtual

Windows:

```
venv\Scripts\activate
```

Linux / Mac:

```
source venv/bin/activate
```

---

### 3. Instalar dependências

```
pip install -r requirements.txt
```

---

## Execução do Pipeline

Para executar todo o pipeline de classificação:

```
python main.py
```

Durante a execução o sistema irá:

* carregar os dados
* treinar os modelos
* selecionar o melhor algoritmo
* classificar as mensagens
* salvar os resultados

---

## Saída Gerada

Ao final da execução será criado um arquivo com as mensagens classificadas em:

```
output/classified_messages.xlsx
```

Este arquivo contém:

* mensagem original
* categoria prevista pelo modelo

---

## Distribution of Predicted Categories

O gráfico abaixo mostra a distribuição das categorias previstas pelo modelo após a classificação das mensagens.

![Predicted Category Distribution](assets/category_distribution.png)

Essa visualização permite identificar rapidamente quais tipos de solicitações ou problemas aparecem com maior frequência nas mensagens classificadas.

---

## Análise Exploratória de Dados (EDA)

O projeto inclui um notebook de análise exploratória localizado em:

```
notebooks/eda_analysis.ipynb
```

A análise inclui:

* estrutura dos dados
* distribuição das categorias
* análise de tamanho das mensagens

Essa etapa ajuda a entender o comportamento do dataset antes da modelagem.

---

## Possíveis Melhorias

O projeto pode ser expandido com diversas melhorias, como:

* aplicação de técnicas mais avançadas de limpeza de texto
* uso de embeddings de linguagem
* utilização de modelos baseados em Transformers
* validação cruzada para avaliação mais robusta
* criação de API para inferência em tempo real
* monitoramento de performance do modelo em produção

---

## Autor

Projeto desenvolvido como parte de um case técnico para avaliação em processo seletivo para a posição de **Analista de Automação e IA Sênior**.