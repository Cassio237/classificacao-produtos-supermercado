"""Pré-processamento das imagens antes da extração de features.

Só depende de numpy + OpenCV, para rodar em qualquer máquina.
"""
from pathlib import Path

import cv2
import numpy as np

TAMANHO_PADRAO = (224, 224)  # entrada típica das CNNs pré-treinadas


def carregar_imagem(caminho) -> np.ndarray:
    """Abre a imagem e devolve um array RGB uint8 (altura, largura, 3).

    Usa np.fromfile + cv2.imdecode porque cv2.imread falha no Windows
    quando o caminho tem acentos.
    """
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    img = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {caminho}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _recorte_por_contorno(img: np.ndarray):
    """Plano B quando não há bbox: maior contorno encontrado pelas bordas (Canny)."""
    cinza = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    cinza = cv2.GaussianBlur(cinza, (5, 5), 0)
    bordas = cv2.Canny(cinza, 50, 150)
    bordas = cv2.dilate(bordas, np.ones((15, 15), np.uint8))
    contornos, _ = cv2.findContours(bordas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    x, y, w, h = cv2.boundingRect(max(contornos, key=cv2.contourArea))
    if w * h < 0.01 * img.shape[0] * img.shape[1]:  # contorno minúsculo = ruído
        return None
    return x, y, w, h


def recortar_produto(img: np.ndarray, bbox=None, margem: float = 0.10) -> np.ndarray:
    """Recorta a região do produto.

    - Com `bbox` (x, y, largura, altura), como vem na anotação do RPC: corta por ela.
    - Sem bbox (imagem nova, sem anotação): usa o maior contorno da imagem;
      se não achar nada, faz um recorte central.
    `margem` aumenta a caixa em 10% de cada lado para não cortar a borda do produto.
    """
    alt, larg = img.shape[:2]
    if bbox is None:
        bbox = _recorte_por_contorno(img)
    if bbox is None:  # recorte central (60% da imagem)
        lado_y, lado_x = int(alt * 0.6), int(larg * 0.6)
        y0, x0 = (alt - lado_y) // 2, (larg - lado_x) // 2
        return img[y0:y0 + lado_y, x0:x0 + lado_x]

    x, y, w, h = bbox
    dx, dy = w * margem, h * margem
    x0 = int(max(0, np.floor(x - dx)))
    y0 = int(max(0, np.floor(y - dy)))
    x1 = int(min(larg, np.ceil(x + w + dx)))
    y1 = int(min(alt, np.ceil(y + h + dy)))
    return img[y0:y1, x0:x1]


def redimensionar(img: np.ndarray, tamanho=TAMANHO_PADRAO,
                  manter_proporcao: bool = True) -> np.ndarray:
    """Redimensiona para `tamanho` (largura, altura).

    Com manter_proporcao=True o recorte vira um quadrado antes (preenchendo as
    bordas com a borda da própria imagem), para o produto não ficar deformado.
    """
    if manter_proporcao:
        alt, larg = img.shape[:2]
        lado = max(alt, larg)
        topo = (lado - alt) // 2
        esq = (lado - larg) // 2
        img = cv2.copyMakeBorder(img, topo, lado - alt - topo, esq, lado - larg - esq,
                                 cv2.BORDER_REPLICATE)
    return cv2.resize(img, tamanho, interpolation=cv2.INTER_AREA)


def preprocessar(caminho, bbox=None, tamanho=TAMANHO_PADRAO) -> np.ndarray:
    """Atalho: carregar -> recortar -> redimensionar."""
    return redimensionar(recortar_produto(carregar_imagem(caminho), bbox), tamanho)
