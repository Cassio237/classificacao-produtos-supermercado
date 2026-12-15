"""Métricas e figuras de avaliação. As figuras vão para resultados/figuras/."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


def _salvar(fig, caminho_saida):
    if caminho_saida:
        Path(caminho_saida).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(caminho_saida, dpi=200, bbox_inches="tight")
    return fig


def relatorio_classificacao(y_true, y_pred, rotulos=None) -> pd.DataFrame:
    """Precisão, revocação, F1 e suporte por classe, mais acurácia e médias."""
    rel = classification_report(y_true, y_pred, labels=rotulos, output_dict=True, zero_division=0)
    return pd.DataFrame(rel).T.round(3)


def plotar_matriz_confusao(y_true, y_pred, rotulos, caminho_saida=None, titulo=""):
    """Matriz de confusão normalizada por linha (cada linha soma 1 = revocação)."""
    mc = confusion_matrix(y_true, y_pred, labels=rotulos, normalize="true")
    tam = max(4, 0.45 * len(rotulos) + 2)
    fig, ax = plt.subplots(figsize=(tam, tam * 0.85))
    sns.heatmap(mc, annot=len(rotulos) <= 20, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=rotulos, yticklabels=rotulos, ax=ax, cbar=False)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    return _salvar(fig, caminho_saida)


def plotar_projecao_2d(X, y, metodo: str = "pca", caminho_saida=None, titulo="",
                       semente: int = 42):
    """Projeção 2D (PCA ou t-SNE) colorida pela categoria."""
    Xp = StandardScaler().fit_transform(X)
    if metodo == "pca":
        Z = PCA(n_components=2, random_state=semente).fit_transform(Xp)
    elif metodo == "tsne":
        if Xp.shape[1] > 50:  # recomendação usual: reduzir com PCA antes do t-SNE
            Xp = PCA(n_components=50, random_state=semente).fit_transform(Xp)
        Z = TSNE(n_components=2, init="pca", random_state=semente).fit_transform(Xp)
    else:
        raise ValueError("metodo deve ser 'pca' ou 'tsne'")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=np.asarray(y), s=12, alpha=0.7, ax=ax, linewidth=0)
    ax.set_xlabel(f"{metodo.upper()} 1")
    ax.set_ylabel(f"{metodo.upper()} 2")
    ax.set_title(titulo)
    ax.legend(fontsize=8, markerscale=1.5)
    return _salvar(fig, caminho_saida)


def plotar_cotovelo(tabela_clusters: pd.DataFrame, caminho_saida=None):
    """Gráfico do cotovelo (inércia) e silhouette a partir de modelos.clusterizar()."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    a1.plot(tabela_clusters["k"], tabela_clusters["inercia"], marker="o")
    a1.set_xlabel("k")
    a1.set_ylabel("Inércia")
    a2.plot(tabela_clusters["k"], tabela_clusters["silhouette"], marker="o", color="tab:orange")
    a2.set_xlabel("k")
    a2.set_ylabel("Silhouette")
    fig.tight_layout()
    return _salvar(fig, caminho_saida)
