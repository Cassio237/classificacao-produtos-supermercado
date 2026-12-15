"""Montagem do DataFrame de metadados (uma linha por imagem).

Colunas geradas: image_id, caminho, largura, altura, bbox_x, bbox_y, bbox_w,
bbox_h, category_id, sku, meta, macro
"""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TAXONOMIA = RAIZ / "config" / "taxonomia.json"

# Onde o RPC foi extraído. Se você guardar o dataset fora do projeto
# (ex.: C:/datasets/rpc), troque aqui ou passe o caminho para montar_metadados().
PASTA_RPC = RAIZ / "data" / "raw" / "retail_product_checkout"


def carregar_taxonomia(caminho: Path = TAXONOMIA) -> dict:
    """Lê o config/taxonomia.json e devolve um dicionário meta -> macro.

    Ex.: {"drink": "bebidas", "alcohol": "bebidas", "tissue": "higiene", ...}
    Meta-categorias que não aparecem em nenhuma macro (ex.: stationery)
    não entram no dicionário — montar_metadados() as descarta.
    """
    with open(caminho, encoding="utf-8") as f:
        taxonomia = json.load(f)
    excluir = set(taxonomia.get("excluir", []))
    meta_para_macro = {}
    for macro, info in taxonomia["macro"].items():
        for meta in info["meta"]:
            if meta in excluir:
                continue
            if meta in meta_para_macro:
                raise ValueError(f"'{meta}' aparece em duas macros: {meta_para_macro[meta]} e {macro}")
            meta_para_macro[meta] = macro
    return meta_para_macro


def carregar_nomes_pt(caminho: Path = TAXONOMIA) -> dict:
    """Nomes em português das meta-categorias (para gráficos e artigo)."""
    with open(caminho, encoding="utf-8") as f:
        return json.load(f).get("nomes_pt", {})


def montar_metadados(pasta_rpc: Path = PASTA_RPC, split: str = "train2019",
                     verificar_arquivos: bool = True) -> pd.DataFrame:
    """Lê a anotação do RPC (formato COCO) e devolve uma linha por imagem.

    Estrutura esperada em `pasta_rpc`:
        instances_train2019.json   <- anotações
        train2019/                 <- imagens de produto isolado

    Usamos só o split "train2019" porque é o único com UM produto por imagem.
    (val2019/test2019 são fotos de checkout com vários produtos.)
    A bbox é guardada para que recortar_produto() possa cortar o produto depois.
    """
    pasta_rpc = Path(pasta_rpc)
    arq_anotacoes = pasta_rpc / f"instances_{split}.json"
    pasta_imagens = pasta_rpc / split

    if not arq_anotacoes.exists():
        raise FileNotFoundError(
            f"Não encontrei {arq_anotacoes}. Confira se o dataset foi extraído em {pasta_rpc}."
        )

    with open(arq_anotacoes, encoding="utf-8") as f:
        coco = json.load(f)

    # 1) Categorias: id -> sku (nome do produto) e meta-categoria
    categorias = pd.DataFrame(coco["categories"]).rename(
        columns={"id": "category_id", "name": "sku"}
    )
    if "supercategory" in categorias.columns:
        meta = categorias["supercategory"]
    else:
        # fallback: nomes no formato "12_puffed_food" -> "puffed_food"
        meta = categorias["sku"].str.split("_", n=1).str[1]
    categorias["meta"] = meta.astype(str).str.strip().str.lower().str.replace(" ", "_")

    # 2) Imagens
    imagens = pd.DataFrame(coco["images"])[["id", "file_name", "width", "height"]]
    imagens = imagens.rename(columns={"id": "image_id", "width": "largura", "height": "altura"})

    # 3) Anotações: categoria + bbox (x, y, largura, altura) de cada imagem
    anot = pd.DataFrame(coco["annotations"])
    por_imagem = anot.groupby("image_id").size()
    n_multiplas = int((por_imagem > 1).sum())
    if n_multiplas:
        print(f"Aviso: {n_multiplas} imagens têm mais de uma anotação; mantendo só a primeira.")
    anot = anot.drop_duplicates(subset="image_id").reset_index(drop=True)
    bbox = pd.DataFrame(anot["bbox"].tolist(), columns=["bbox_x", "bbox_y", "bbox_w", "bbox_h"])
    anot = pd.concat([anot[["image_id", "category_id"]], bbox], axis=1)

    # 4) Junta tudo
    df = (
        imagens.merge(anot, on="image_id", how="inner")
               .merge(categorias[["category_id", "sku", "meta"]], on="category_id", how="left")
    )

    # 5) Nível macro a partir da taxonomia
    meta_para_macro = carregar_taxonomia()
    df["macro"] = df["meta"].map(meta_para_macro)
    sem_macro = sorted(df.loc[df["macro"].isna(), "meta"].dropna().unique())
    if sem_macro:
        print(f"Meta-categorias fora da taxonomia (descartadas): {sem_macro}")
    df = df.dropna(subset=["macro"])

    # 6) Caminho completo de cada imagem
    df["caminho"] = df["file_name"].map(lambda nome: str(pasta_imagens / nome))
    if verificar_arquivos:
        # uma única listagem da pasta é bem mais rápida que 50 mil .exists()
        no_disco = set(os.listdir(pasta_imagens)) if pasta_imagens.exists() else set()
        existe = df["file_name"].isin(no_disco)
        if (~existe).any():
            print(f"Aviso: {(~existe).sum()} imagens listadas no JSON não existem no disco; descartadas.")
        df = df[existe]

    colunas = ["image_id", "caminho", "largura", "altura",
               "bbox_x", "bbox_y", "bbox_w", "bbox_h",
               "category_id", "sku", "meta", "macro"]
    return df[colunas].reset_index(drop=True)


def amostrar_balanceado(df: pd.DataFrame, por_classe: int, coluna: str = "meta",
                        semente: int = 42) -> pd.DataFrame:
    """Subconjunto com no máximo `por_classe` imagens por classe.

    Classes com menos imagens que `por_classe` entram inteiras.
    Ex.: coluna="sku", por_classe=10 -> 10 fotos de cada produto.
    """
    # embaralha tudo e pega as primeiras `por_classe` linhas de cada grupo
    return (
        df.sample(frac=1, random_state=semente)
          .groupby(coluna, sort=False)
          .head(por_classe)
          .sort_values([coluna, "image_id"] if "image_id" in df else coluna)
          .reset_index(drop=True)
    )


def dividir_treino_teste(df: pd.DataFrame, alvo: str = "macro", por: str = "imagem",
                         proporcao_teste: float = 0.2, semente: int = 42):
    """Devolve (indices_treino, indices_teste).

    por="imagem": sorteio estratificado das imagens. O mesmo produto pode
        aparecer no treino e no teste (mede reconhecer produtos já vistos).
    por="sku": todas as fotos de um produto ficam do mesmo lado (mede
        generalizar para produtos nunca vistos).
    """
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split

    indices = np.arange(len(df))
    y = df[alvo].to_numpy()
    if por == "imagem":
        return train_test_split(indices, test_size=proporcao_teste, stratify=y,
                                random_state=semente)
    if por == "sku":
        n_folds = max(2, round(1 / proporcao_teste))
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=semente)
        return next(cv.split(indices, y, groups=df["sku"].to_numpy()))
    raise ValueError("por deve ser 'imagem' ou 'sku'")
