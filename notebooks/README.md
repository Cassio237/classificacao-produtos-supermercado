# Notebooks de desenvolvimento (rodar na ordem)

> Versão modular do trabalho, que importa as funções de `src/` e não tem saídas salvas.
> A versão de entrega, com tudo em um arquivo e todas as saídas, é o `Projeto_MdD.ipynb` na raiz.

| Notebook | O que faz | Gera | Tempo aprox. |
|---|---|---|---|
| `01_eda.ipynb` | metadados, distribuição das classes, produtos por SKU, tamanho/formato da bbox, exemplos de recortes | `data/processed/metadados.csv`, figuras | ~1 min |
| `02_features.ipynb` | amostra (20 fotos/produto), recorte 128x128, análise de cor HSV, extração cor/HOG/CNN | `amostra128.npy`, `amostra_metadados.csv`, `feat_*.npz` | ~1 min (CNN: +alguns min) |
| `03_clusterizacao.ipynb` | PCA, t-SNE, K-Means (k=2..20), silhouette, ARI/NMI | `resultados/clusters_*.csv`, figuras | ~1–2 min |
| `04_classificacao.ipynb` | kNN, SVM, RF com GridSearchCV, divisão por imagem e por produto, matrizes de confusão, hiperparâmetros, erros | `resultados/resultados_classificacao.csv`, figuras | ~20 min |

Rodar a partir da pasta `notebooks/` (os notebooks acham a raiz do projeto sozinhos):

```bash
cd classificacao-produtos-supermercado
.venv\Scripts\activate
jupyter notebook notebooks/
```

Observações:

- O 02 reaproveita `amostra128.npy` se ele já existir. Para gerar a amostra de novo
  (outro número de fotos por produto, outro tamanho), apague `amostra128.npy` e
  `amostra_metadados.csv` em `data/processed/`.
- Os arquivos `amostra128_parte0..3.npy` são sobras da primeira execução e podem ser apagados.
- A CNN (`USAR_CNN = True` no 02) precisa de `torch` + `torchvision` e de internet na
  primeira vez. Se `feat_cnn.npz` existir, o 03 e o 04 incluem a CNN automaticamente.
- Todas as figuras vão para `resultados/figuras/`, prontas para o artigo.
