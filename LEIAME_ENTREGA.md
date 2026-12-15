Nome: Cássio Ramos dos Santos — FACOM/UFU, 2026/2
Repositório: https://github.com/Cassio237/classificacao-produtos-supermercado


Artigo MdD Cassio Ramos.pdf: Relatório no modelo IEEE de conferência: dataset, análise exploratória, metodologia, resultados, análise de hiperparâmetros e discussão.
Projeto_MdD.ipynb: Todo o código, com comentários e as saídas (tabelas e gráficos) já salvas.
Notebooks.zip: os 4 notebooks de desenvolvimento, o pacote src/ com as funções que eles importam, config/ (taxonomia) e requirements.txt (bibliotecas).
LEIAME_ENTREGA: Este arquivo.

***Sobre o notebook***

O projeto foi executado local no ambiente python usando VSCode.
Durante o desenvolvimento, o código foi organizado em *quatro notebooks* (análise exploratória,
extração de características, clusterização e classificação) que importavam funções de um pacote
Python separado (`src/`). Para a entrega, *tudo foi reunido em um único notebook*,
"Projeto_MdD.ipynb", com as funções escritas dentro dele, para que possa ser lido e executado
sem depender de outros arquivos, a versão modular, em 4 notebooks, está no Notebooks.zip. As seções seguem os itens do enunciado com cada seção do notebook:

1. Escolha do dataset: Seção 1
2. Pré-processamento, estatística e visualização: Seção 2, 3 e 4
3. Aprendizado de máquina, hiperparâmetros e justificativa: Seção 5 (K-Means) e 6 (kNN, SVM, Random Forest);
4. Relatório: PDF

A versão modular (4 notebooks + `src/`) continua disponível no repositório.

Para executar o dataset (cerca de 26 GB) não foi incluído. Basta baixá-lo no Kaggle
(<https://www.kaggle.com/datasets/diyer22/retail-product-checkout-dataset>) e extraí-lo em
`data/raw/retail_product_checkout/`, ao lado do notebook. A execução completa leva cerca de 25 minutos em CPU.

## Objetivo do trabalho

A ideia de longo prazo é um sistema que identifique produtos de supermercado em imagens.
Este trabalho é a primeira etapa: dada uma imagem com um único produto, o sistema recorta o
produto e o classifica em uma de três categorias: *bebidas*, *higiene* ou *mercearia*.

Foi usado o dataset *RPC (Retail Product Checkout)*, com 51.179 imagens de 193 produtos.
A base foi organizada em *três níveis de rótulo*: categoria (bebidas, higiene, mercearia),
meta-categoria (ex.: bebida alcoólica, leite, chocolate) e produto exato. Assim, ela já fica preparada
para as etapas seguintes.

## Principais resultados

- Com fotos do mesmo produto no treino e no teste, o kNN com histograma de cor atinge
  *F1-macro de 0,947*. Esse número, porém, é otimista: o modelo apenas encontra outra foto
  do mesmo produto (vazamento de informação).
- Separando treino e teste por produto (produtos nunca vistos), a cor cai para
  *0,566 ± 0,043*, enquanto a forma (HOG) chega a *0,780 ± 0,036*.
- O K-Means não recupera as categorias, o que mostra que elas são semânticas (definidas pelo
  uso do produto), e não visuais.

## Ideias futuras

1. Sub-rotulação: usar o mesmo projeto e a mesma hierarquia para identificar o produto em
   mais detalhe, por exemplo: bebida → refrigerante → Coca-Cola lata, Coca-Cola 2 litros, Fanta;
   ou bebida → cerveja. Para esse caso (reconhecer produtos já cadastrados), o kNN com
   histograma de cor já se mostrou eficaz.
2. Identificação a partir de uma foto qualquer: hoje o recorte usa a caixa anotada no dataset.
   O próximo passo é um detector de objetos que encontre e recorte o produto sozinho,
   inclusive em fotos com vários produtos.
3. Características mais fortes: usar *embeddings* de redes convolucionais pré-treinadas
   no lugar de cor e HOG, mantendo os mesmos classificadores.
4. Base brasileira: montar um dataset com produtos do mercado brasileiro, separado inclusive em
   mais categorias.
