"""Extração de vetores de características a partir das imagens.

Cada extrator recebe uma imagem RGB já pré-processada e devolve um vetor 1D.
"""
from pathlib import Path

import cv2
import numpy as np


def histograma_cor(img: np.ndarray, bins: int = 32, espaco: str = "hsv") -> np.ndarray:
    """Histograma de cada canal, normalizado (cada canal soma 1) e concatenado.

    Em HSV, o canal H (matiz) vai de 0 a 179 no OpenCV; S e V de 0 a 255.
    Tamanho do vetor: 3 * bins.
    """
    if espaco == "hsv":
        conv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        faixas = [(0, 180), (0, 256), (0, 256)]
    elif espaco == "rgb":
        conv = img
        faixas = [(0, 256)] * 3
    else:
        raise ValueError("espaco deve ser 'hsv' ou 'rgb'")

    partes = []
    for canal, faixa in enumerate(faixas):
        h = cv2.calcHist([conv], [canal], None, [bins], list(faixa)).ravel()
        partes.append(h / (h.sum() + 1e-9))
    return np.concatenate(partes).astype(np.float32)


def hog(img: np.ndarray, tamanho=(128, 128), orientacoes: int = 9,
        pixels_por_celula: int = 16) -> np.ndarray:
    """Descritor HOG (forma/bordas) da imagem em tons de cinza.

    Com 128x128, células de 16 px e blocos 2x2: 7*7*2*2*9 = 1764 valores.
    """
    from skimage.feature import hog as _hog

    cinza = cv2.cvtColor(cv2.resize(img, tamanho, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_RGB2GRAY)
    return _hog(cinza, orientations=orientacoes,
                pixels_per_cell=(pixels_por_celula, pixels_por_celula),
                cells_per_block=(2, 2), block_norm="L2-Hys",
                feature_vector=True).astype(np.float32)


def carregar_modelo_cnn(nome: str = "resnet18"):
    """ResNet pré-treinada na ImageNet sem a última camada (vira extratora).

    Na primeira execução o torchvision baixa os pesos (precisa de internet).
    """
    import torch
    from torchvision import models

    if nome == "resnet18":
        modelo = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    elif nome == "resnet50":
        modelo = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    else:
        raise ValueError("use 'resnet18' ou 'resnet50'")
    modelo.fc = torch.nn.Identity()  # saída = vetor da penúltima camada
    modelo.eval()
    return modelo


_MEDIA_IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DESVIO_IMAGENET = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def embedding_cnn(img: np.ndarray, modelo=None) -> np.ndarray:
    """Vetor da penúltima camada da CNN (512 valores na ResNet-18).

    A rede NÃO é treinada: só usamos como extratora (transfer learning).
    Para muitas imagens prefira extrair_lote(..., tipo="cnn"), que carrega
    o modelo uma vez e processa em lotes.
    """
    return _embeddings_lote([img], modelo or carregar_modelo_cnn())[0]


def _embeddings_lote(imagens, modelo) -> np.ndarray:
    import torch

    x = np.stack([cv2.resize(i, (224, 224), interpolation=cv2.INTER_AREA) for i in imagens])
    x = (x.astype(np.float32) / 255.0 - _MEDIA_IMAGENET) / _DESVIO_IMAGENET
    x = torch.from_numpy(x).permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
    with torch.no_grad():
        return modelo(x).numpy().astype(np.float32)


EXTRATORES = {
    "cor": histograma_cor,
    "hog": hog,
}


def extrair_lote(imagens, tipo: str, tamanho_lote: int = 32, mostrar_progresso: bool = True) -> np.ndarray:
    """Aplica o extrator escolhido a uma sequência de imagens já pré-processadas.

    tipo: "cor", "hog", "cor+hog" ou "cnn". Devolve uma matriz (n_imagens, n_features).
    """
    try:
        from tqdm import tqdm
    except ImportError:  # tqdm é opcional
        def tqdm(x, **_):
            return x

    if tipo == "cnn":
        modelo = carregar_modelo_cnn()
        imagens = list(imagens)
        lotes = range(0, len(imagens), tamanho_lote)
        saida = [_embeddings_lote(imagens[i:i + tamanho_lote], modelo)
                 for i in tqdm(lotes, disable=not mostrar_progresso, desc="cnn")]
        return np.vstack(saida)

    nomes = tipo.split("+")
    for n in nomes:
        if n not in EXTRATORES:
            raise ValueError(f"extrator desconhecido: {n}")
    linhas = [np.concatenate([EXTRATORES[n](img) for n in nomes])
              for img in tqdm(imagens, disable=not mostrar_progresso, desc=tipo)]
    return np.vstack(linhas)


def salvar_features(X: np.ndarray, image_ids, caminho) -> None:
    """Salva as features junto com o image_id de cada linha (.npz comprimido)."""
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(caminho, X=X, image_id=np.asarray(image_ids))


def carregar_features(caminho):
    """Devolve (X, image_ids) salvos por salvar_features()."""
    dados = np.load(caminho)
    return dados["X"], dados["image_id"]
