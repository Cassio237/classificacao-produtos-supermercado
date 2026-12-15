"""Modelos de clusterização e classificação (scikit-learn)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEMENTE = 42

GRADES = {
    "knn": {
        "clf__n_neighbors": [1, 3, 5, 7, 11],
        "clf__weights": ["uniform", "distance"],
        "clf__metric": ["euclidean", "cosine"],
    },
    "svm": {
        "clf__C": [0.1, 1, 10, 100],
        "clf__kernel": ["linear", "rbf"],
        "clf__gamma": ["scale", 0.01, 0.001],
    },
    "random_forest": {
        "clf__n_estimators": [100, 300],
        "clf__max_depth": [None, 20, 40],
        "clf__min_samples_leaf": [1, 3],
    },
}


def _novo_classificador(nome_modelo: str):
    if nome_modelo == "knn":
        return KNeighborsClassifier()
    if nome_modelo == "svm":
        return SVC(class_weight="balanced", random_state=SEMENTE)
    if nome_modelo == "random_forest":
        return RandomForestClassifier(class_weight="balanced", random_state=SEMENTE, n_jobs=-1)
    raise ValueError(f"modelo desconhecido: {nome_modelo}")


def criar_pipeline(nome_modelo: str, usar_pca: bool = False, variancia_pca: float = 0.95) -> Pipeline:
    """Pipeline: StandardScaler -> (PCA opcional) -> classificador ("clf").

    O scaler fica DENTRO do pipeline para ser ajustado só nos dados de treino
    de cada fold (evita vazamento de informação do teste).
    """
    passos = [("scaler", StandardScaler())]
    if usar_pca:
        passos.append(("pca", PCA(n_components=variancia_pca, random_state=SEMENTE)))
    passos.append(("clf", _novo_classificador(nome_modelo)))
    return Pipeline(passos)


def criar_validacao(cv: int = 5, grupos=None):
    """StratifiedKFold; ou StratifiedGroupKFold quando há grupos (ex.: SKU)."""
    if grupos is None:
        return StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEMENTE)
    return StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=SEMENTE)


def treinar_com_busca(X, y, nome_modelo: str, cv: int = 5, grupos=None,
                      usar_pca: bool = False, grade=None, n_jobs: int = -1) -> GridSearchCV:
    """GridSearchCV com métrica f1_macro (as classes são desbalanceadas).

    Passe `grupos` (ex.: df["sku"]) para que o mesmo produto nunca fique,
    ao mesmo tempo, no treino e na validação de um fold.
    Devolve o objeto GridSearchCV já ajustado (best_estimator_, best_params_, cv_results_).
    """
    busca = GridSearchCV(
        criar_pipeline(nome_modelo, usar_pca=usar_pca),
        grade if grade is not None else GRADES[nome_modelo],
        scoring="f1_macro",
        cv=criar_validacao(cv, grupos),
        n_jobs=n_jobs,
        refit=True,
    )
    busca.fit(X, y, groups=grupos)
    return busca


def resultados_busca(busca: GridSearchCV) -> pd.DataFrame:
    """Tabela com cada combinação de hiperparâmetros testada, da melhor para a pior."""
    res = pd.DataFrame(busca.cv_results_)
    colunas = [c for c in res.columns if c.startswith("param_")]
    return (res[colunas + ["mean_test_score", "std_test_score", "mean_fit_time"]]
            .sort_values("mean_test_score", ascending=False)
            .reset_index(drop=True))


def clusterizar(X, k_valores=range(2, 21), y=None, padronizar: bool = True,
                amostra_silhouette: int = 3000) -> pd.DataFrame:
    """K-Means para vários k: inércia (cotovelo) e silhouette.

    Se `y` (rótulos reais) for passado, calcula também ARI e NMI, que medem
    o quanto os clusters coincidem com as categorias verdadeiras.
    """
    if padronizar:
        X = StandardScaler().fit_transform(X)
    linhas = []
    for k in k_valores:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMENTE)
        rotulos = km.fit_predict(X)
        linha = {
            "k": k,
            "inercia": km.inertia_,
            "silhouette": silhouette_score(X, rotulos, sample_size=min(amostra_silhouette, len(X)),
                                           random_state=SEMENTE),
        }
        if y is not None:
            linha["ari"] = adjusted_rand_score(y, rotulos)
            linha["nmi"] = normalized_mutual_info_score(y, rotulos)
        linhas.append(linha)
    return pd.DataFrame(linhas)
