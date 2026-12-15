# Classificação de Produtos de Supermercado por Imagem

Projeto final da disciplina de **Mineração de Dados** (FACOM/UFU, 2026/2).
Autor: **Cássio Ramos dos Santos**

Dada a imagem de **um único produto**, o sistema o classifica em **bebidas**, **higiene** ou
**mercearia**, usando características clássicas (histograma de cor e HOG) e classificadores do
scikit-learn. A base já está organizada em três níveis de rótulo
(categoria → meta-categoria → produto), preparada para uma futura sub-rotulação.

> Entrega da disciplina: veja [`LEIAME_ENTREGA.md`](LEIAME_ENTREGA.md).

## Principais resultados

| Avaliação | Melhor modelo | F1-macro |
|---|---|---|
| Divisão por **imagem** (produtos já vistos) | kNN + histograma de cor | 0,947 |
| Divisão por **produto** (produtos inéditos), 5 folds | kNN + HOG | 0,780 ± 0,036 |
| Divisão por **produto**, 5 folds | kNN + histograma de cor | 0,566 ± 0,043 |

Quando fotos do mesmo produto estão no treino e no teste, a cor parece ótima, mas ela só
"reconhece a embalagem". Para produtos novos, a **forma (HOG)** generaliza muito melhor.
O K-Means não recupera as categorias (ARI ≤ 0,11 com k = 3): elas são semânticas, não visuais.

## Estrutura

```
├── Projeto_MdD.ipynb            # notebook ÚNICO de entrega: todo o código + saídas
├── Artigo MdD Cassio Ramos.pdf  # relatório (modelo IEEE de conferência)
├── LEIAME_ENTREGA.md            # explicação da entrega para o professor
├── artigo/                      # fonte LaTeX do artigo (main.tex, referencias.bib, figuras/)
├── notebooks/                   # versão modular em 4 notebooks (01_eda … 04_classificacao)
├── src/                         # funções usadas pelos notebooks modulares
├── config/taxonomia.json        # mapeamento meta-categoria → categoria
├── resultados/                  # figuras, tabelas e resultados de cada busca de hiperparâmetros
└── data/                        # dataset (não versionado) — ver data/README.md
```

## Como executar

1. Baixe o dataset RPC no Kaggle:
   <https://www.kaggle.com/datasets/diyer22/retail-product-checkout-dataset>
   e extraia para `data/raw/retail_product_checkout/` (com `instances_train2019.json` e `train2019/`).
2. Instale as dependências:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Abra e execute o `Projeto_MdD.ipynb` (≈ 25 min em CPU, a maior parte na busca de hiperparâmetros).

## Dataset

**RPC — Retail Product Checkout** (Wei *et al.*, 2019, [arXiv:1901.07249](https://arxiv.org/abs/1901.07249)).
Foram usadas 51.179 imagens de produto isolado (193 produtos, 16 meta-categorias), com uma
amostra de 20 fotos por produto (3.860 imagens) nos experimentos.

## Próximos passos

- Sub-rotulação: identificar a meta-categoria e o produto exato (ex.: bebida → refrigerante → lata de 350 ml).
- Recorte automático com um detector de objetos, para fotos sem anotação ou com vários produtos.
- *Embeddings* de redes convolucionais pré-treinadas no lugar de cor/HOG.
- Base com produtos do mercado brasileiro.
