# Análise de sentimentos — IMDB (BOW × TF-IDF com MLP)

Atividade da disciplina de Inteligência Artificial. São 1000 frases de avaliações do IMDB
(500 positivas e 500 negativas), classificadas por uma MLP sobre duas representações
de texto: Bag-of-Words e TF-IDF.

## Estrutura

```
data/
  imdb_labelled.txt            base original (frase \t rótulo)
  textos.txt, labels.txt       etapa 2: textos e rótulos separados
  textos_preprocessados.txt    etapa 3
  imdb_BOW.csv, imdb_TFIDF.csv etapa 4: 905 atributos + coluna "classe"
notebooks/
  01_preprocessamento.ipynb    etapas 1–4
  02_mlp_bow_vs_tfidf.ipynb    etapas 5–6 (grid search, testes, figuras)
  build_02.py                  script que gera o notebook 02
resultados/
  grid_BOW.csv, grid_TFIDF.csv resultados completos do grid (cv_results_)
  top5.csv, testes_wilcoxon.csv, vazamento.csv, ...
  figuras/                     gráficos usados no relatório
relatorio/
  relatorio.pdf
```

## Como reproduzir

```bash
pip install scikit-learn pandas numpy scipy matplotlib nltk jupyter
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_preprocessamento.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_mlp_bow_vs_tfidf.ipynb
```

O notebook 02 reaproveita `resultados/grid_*.csv` se esses arquivos existirem. Para treinar
o grid do zero (cerca de 25 min em 2 núcleos), apague esses arquivos antes de executar.
