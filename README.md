# Reconhecimento de Produtos de Supermercado por Imagem

Projeto Final — Mineração de Dados (FACOM/UFU) — 2026/2

## Objetivo

Dada **uma imagem contendo um produto**, identificar a sua **categoria macro**
(bebidas, mercearia, higiene). A estrutura já fica preparada para um segundo
nível de rótulo (subcategoria / SKU, ex.: "bebida → refrigerante lata"), que
será explorado depois usando este mesmo projeto.

## Requisitos do trabalho → onde cada um é atendido

| Requisito | Onde |
|---|---|
| 1. Dataset com profundidade/complexidade | RPC (200 SKUs, 17 meta-categorias) — ver `data/README.md` |
| 2. Pré-processamento, estatística, visualização | `src/preprocessamento.py`, `notebooks/01_eda` |
| 3. Pelo menos uma técnica de AM + hiperparâmetros + justificativa | Classificação (kNN, SVM, Random Forest) e Clusterização (K-Means) — `src/modelos.py`, `notebooks/03`, `04` |
| 4. Relatório no modelo IEEE + código | `artigo/main.tex` + este repositório |

## Abordagem (pipeline)

```
imagem ──► pré-processamento ──► extração de features ──► DataFrame (pandas)
          (recorte, resize,      (histograma de cor,          │
           normalização)          HOG, embedding de CNN)      ├─► EDA (estatística, PCA, t-SNE, boxplots)
                                                               ├─► Clusterização (K-Means) — as categorias "surgem" sozinhas?
                                                               └─► Classificação (kNN, SVM, RF) com GridSearchCV
```

**Por que assim:** o scikit-learn não trabalha com pixels de forma eficiente,
então a imagem é transformada em um **vetor de características**. Comparamos
dois tipos de vetor:

1. **Features "clássicas"** (histograma de cor + HOG) — simples, fáceis de explicar.
2. **Embeddings de uma CNN pré-treinada** (ex.: ResNet/MobileNet, usada só
   como extratora, sem treinar a rede) — costumam ser muito melhores.

Essa comparação vira uma das discussões do artigo. O kNN com distância de
cosseno sobre os embeddings funciona como um **"match" de imagens**: a imagem
nova é rotulada pelos produtos mais parecidos do conjunto de treino (assunto da
aula de Similaridade).

### Preparado para o futuro (fora do escopo desta entrega)

- **Sub-rótulo (hierarquia):** `config/taxonomia.json` já guarda
  macro → meta-categoria → SKU. O mesmo vetor de features serve para um
  classificador hierárquico (primeiro a macro, depois o SKU dentro dela).
- **Recorte automático:** `recortar_produto()` começa simples (recorte central /
  remoção de fundo). Detectar vários produtos numa foto de prateleira exigiria
  um detector (ex.: YOLO) — fica como trabalho futuro.

## Estrutura

```
projeto/
├── README.md
├── requirements.txt
├── config/taxonomia.json      # hierarquia de rótulos
├── data/
│   ├── README.md              # como baixar o dataset
│   ├── raw/                   # imagens originais (não versionar)
│   └── processed/             # metadados.csv e features (.npz)
├── src/                       # funções reutilizáveis (você implementa)
├── notebooks/                 # experimentos, na ordem 01 → 04
├── resultados/figuras/        # gráficos que vão para o artigo
└── artigo/                    # LaTeX no modelo IEEE (conference)
```

## Ordem sugerida de trabalho

1. Baixar o dataset e montar um **subconjunto** (ex.: ~100–200 imagens por meta-categoria).
2. `dataset.py`: gerar um DataFrame com `caminho, macro, meta, sku`.
3. `notebooks/01_eda`: distribuição de classes, tamanhos das imagens, cores médias por categoria.
4. `features.py`: extrair features e salvar em `data/processed/` (salvar_features gera .npz).
5. `notebooks/03_clusterizacao`: K-Means + PCA/t-SNE.
6. `notebooks/04_classificacao`: kNN, SVM, RF com `GridSearchCV`; matriz de confusão.
7. Escrever o artigo conforme os resultados.

## Ambiente

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
