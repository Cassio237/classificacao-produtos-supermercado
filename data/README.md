# Dados

## Dataset principal: RPC (Retail Product Checkout)

- Site: https://rpc-dataset.github.io/
- Artigo: Wei et al., "RPC: A Large-Scale Retail Product Checkout Dataset", arXiv:1901.07249
- 200 SKUs agrupados em 17 meta-categorias (drink, alcohol, milk, personal_hygiene, tissue, ...).
- Usaremos apenas as **imagens de produto isolado** (exemplar/train), que têm
  **um produto por imagem** — exatamente o caso "identificar com 1 imagem".
- Já traz os três níveis que queremos: macro (mapeado por nós em
  `config/taxonomia.json`) → meta-categoria → SKU.

O dataset completo é grande. Monte um **subconjunto balanceado**
(ex.: 100–200 imagens por meta-categoria) para caber no seu computador e
manter o tempo de extração de features razoável.

## Alternativas (se o RPC não for viável)

- **Freiburg Groceries** — 5000 imagens, 25 classes (soda, juice, water, rice,
  pasta, coffee...). Mais leve, mas **não tem higiene**.
  https://github.com/PhilJd/freiburg_groceries_dataset
- **Grocery Store Dataset** (Klasson et al.) — 5125 imagens, 81 classes finas
  e classes grossas (hierárquico), mas só frutas, legumes e refrigerados.
  https://github.com/marcusklasson/GroceryStoreDataset

## Organização local

```
data/
├── raw/
│   └── retail_product_checkout/   # instances_*.json + train2019/ val2019/ test2019/
└── processed/    # metadados.csv, amostra_metadados.csv, feat_*.npz
```
