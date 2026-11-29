"""Gera notebooks/02_mlp_bow_vs_tfidf.ipynb (executar depois com nbconvert)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 02 — MLP sobre BOW e TF-IDF

Etapas 5 e 6 da metodologia experimental:

5. Aplicar a MLP nos dois arquivos (`imdb_BOW.csv` e `imdb_TFIDF.csv`), variando seus parâmetros
6. Analisar os resultados e verificar qual representação obteve o melhor desempenho

**Protocolo.** As duas bases passam pelo **mesmo grid** de hiperparâmetros e pelos **mesmos folds**
(validação cruzada estratificada 5-fold, repetida 2 vezes = 10 partições de treino/teste).
Como as partições são idênticas, os resultados de BOW e TF-IDF podem ser comparados **fold a fold**
(teste pareado).""")

code("""import ast, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict, cross_validate)
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

warnings.filterwarnings('ignore')   # avisos de não-convergência do SGD
DATA, RES = Path('../data'), Path('../resultados')
FIG = RES / 'figuras'
FIG.mkdir(parents=True, exist_ok=True)

COR = {'BOW': '#257de0', 'TF-IDF': '#f47230'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                     'axes.axisbelow': True, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})""")

md("## Carregando as duas bases")
code("""bases = {}
for nome, arq in [('BOW', 'imdb_BOW.csv'), ('TF-IDF', 'imdb_TFIDF.csv')]:
    d = pd.read_csv(DATA / arq, encoding='utf-8')
    bases[nome] = (d.iloc[:, :-1].values, d.classe.values)   # mesma convenção do MLP_v1
    print(f'{nome:7s} {d.shape}  ->  X {bases[nome][0].shape}, classes {np.bincount(d.classe)}')""")

md("""## Etapa 5 — Grid search da MLP

| Hiperparâmetro | Valores |
|---|---|
| `hidden_layer_sizes` | (50), (100), (50, 50) |
| `activation` | relu, tanh, logistic |
| `solver` | adam, sgd |
| `learning_rate_init` | 0.001, 0.01 |

São 3 × 3 × 2 × 2 = **36 configurações** por base, cada uma avaliada em 10 partições, ou seja,
720 treinamentos no total. `max_iter=1000` e `random_state=1` foram fixados para que os resultados sejam reprodutíveis.

Os resultados ficam salvos em `resultados/grid_*.csv`. Se o arquivo já existir, ele é carregado
em vez de treinar de novo.""")

code("""PARAM_GRID = {
    'hidden_layer_sizes': [(50,), (100,), (50, 50)],
    'activation': ['relu', 'tanh', 'logistic'],
    'solver': ['adam', 'sgd'],
    'learning_rate_init': [0.001, 0.01],
}
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=1)
N_SPLITS = CV.get_n_splits()

def rodar_grid(nome):
    arq = RES / f'grid_{nome.replace("-", "")}.csv'
    if arq.exists():
        return pd.read_csv(arq)
    X, y = bases[nome]
    gs = GridSearchCV(MLPClassifier(max_iter=1000, random_state=1), PARAM_GRID, cv=CV,
                      scoring={'acc': 'accuracy', 'f1': 'f1_macro'}, refit=False, n_jobs=-1)
    t = time.time(); gs.fit(X, y)
    print(f'{nome}: {time.time() - t:.0f} s')
    r = pd.DataFrame(gs.cv_results_)
    r.to_csv(arq, index=False)
    return pd.read_csv(arq)   # mesmo formato nas duas situações (treinado agora ou carregado)

grids = {nome: rodar_grid(nome) for nome in bases}
for r in grids.values():   # no CSV, 'params' fica como texto: converte de volta para dict
    r['params'] = r['params'].apply(ast.literal_eval)""")

code("""def tabela(r):
    t = pd.DataFrame({
        'hidden': r.param_hidden_layer_sizes.astype(str).str.replace(',)', ')'),
        'activation': r.param_activation, 'solver': r.param_solver,
        'lr': r.param_learning_rate_init,
        'acc_media': r.mean_test_acc, 'acc_dp': r.std_test_acc,
        'f1_media': r.mean_test_f1, 'tempo_fit_s': r.mean_fit_time,
        # partições com acurácia < 60% (treino parou cedo, ver seção 6.2)
        'folds_colapsados': sum((r[f'split{k}_test_acc'] < 0.6).astype(int) for k in range(N_SPLITS)),
    })
    return t

tabs = {n: tabela(r) for n, r in grids.items()}
for n, t in tabs.items():
    print(f'\\n===== {n} — top 10 de 36 =====')
    print(t.sort_values('acc_media', ascending=False).head(10).round(4).to_string(index=False))""")

code("""# Top-5 de cada base, salvo para o relatório
top5 = pd.concat([t.sort_values('acc_media', ascending=False).head(5).assign(base=n)
                  for n, t in tabs.items()])
top5.to_csv(RES / 'top5.csv', index=False)

# Tabela completa lado a lado (mesma configuração nas duas bases)
chave = ['hidden', 'activation', 'solver', 'lr']
lado = tabs['BOW'][chave + ['acc_media']].merge(
    tabs['TF-IDF'][chave + ['acc_media']], on=chave, suffixes=('_BOW', '_TFIDF'))
lado['dif_TFIDF_menos_BOW'] = lado.acc_media_TFIDF - lado.acc_media_BOW
lado.to_csv(RES / 'grid_lado_a_lado.csv', index=False)
print('Configurações em que TF-IDF > BOW:', (lado.dif_TFIDF_menos_BOW > 0).sum(), 'de', len(lado))
print('Configurações em que BOW > TF-IDF:', (lado.dif_TFIDF_menos_BOW < 0).sum(), 'de', len(lado))""")

md("""## Etapa 6 — Análise

### 6.1 Melhor configuração de cada base e teste pareado

Para cada base, a melhor configuração é a de maior acurácia média. As 10 acurácias por partição
das duas melhores configurações são comparadas com o **teste de Wilcoxon pareado** (H₀: não há
diferença entre as representações). Como as 10 partições não são independentes entre si
(elas se sobrepõem), o p-valor deve ser lido como indicativo, não como prova.""")

code("""def scores_por_fold(r, idx, met='acc'):
    return np.array([r.loc[idx, f'split{k}_test_{met}'] for k in range(N_SPLITS)])

melhor = {}
for n, r in grids.items():
    i = r.mean_test_acc.idxmax()
    melhor[n] = {'idx': i, 'params': r.loc[i, 'params'], 'acc': scores_por_fold(r, i),
                 'f1': scores_por_fold(r, i, 'f1')}
    p = r.loc[i, 'params']
    print(f'{n:7s} acc = {melhor[n]["acc"].mean():.4f} ± {melhor[n]["acc"].std():.4f} | '
          f'F1 = {melhor[n]["f1"].mean():.4f} | {p}')

a, b = melhor['BOW']['acc'], melhor['TF-IDF']['acc']
stat, pval = wilcoxon(a, b, zero_method='zsplit')
print(f'\\nDiferença média (TF-IDF - BOW) por fold: {np.mean(b - a):+.4f}')
print(f'Wilcoxon pareado (10 folds): W = {stat:.1f}, p = {pval:.4f}')

# Comparação no grid inteiro: mesma configuração, BOW x TF-IDF (36 pares)
s2, p2 = wilcoxon(lado.acc_media_BOW, lado.acc_media_TFIDF)
print(f'Wilcoxon pareado (36 configurações): W = {s2:.1f}, p = {p2:.4f}')

pd.DataFrame({'fold': range(1, N_SPLITS + 1), 'BOW': a, 'TF-IDF': b}).to_csv(
    RES / 'melhores_por_fold.csv', index=False)
pd.DataFrame([
    {'teste': 'melhor config, 10 folds', 'W': stat, 'p': pval, 'dif_media': np.mean(b - a)},
    {'teste': 'grid, 36 configs', 'W': s2, 'p': p2, 'dif_media': lado.dif_TFIDF_menos_BOW.mean()},
]).to_csv(RES / 'testes_wilcoxon.csv', index=False)""")

code("""fig, ax = plt.subplots(figsize=(5.2, 3.6))
nomes = list(melhor)
medias = [melhor[n]['acc'].mean() * 100 for n in nomes]
dps = [melhor[n]['acc'].std() * 100 for n in nomes]
ax.bar(nomes, medias, width=0.5, color=[COR[n] for n in nomes], yerr=dps, capsize=5,
       error_kw={'ecolor': '#191919', 'elinewidth': 1})
for k, n in enumerate(nomes):
    ax.scatter(np.full(N_SPLITS, k) + np.linspace(-0.12, 0.12, N_SPLITS), melhor[n]['acc'] * 100,
               s=14, color='white', edgecolor='#191919', linewidth=0.7, zorder=3)
    ax.text(k, max(melhor[n]['acc'].max() * 100, medias[k] + dps[k]) + 0.8, f'{medias[k]:.1f}%', ha='center', va='bottom',
            color='#191919', fontsize=10)
ax.set_ylim(60, 92)
ax.set_ylabel('Acurácia (%)')
ax.set_title('Melhor configuração de cada base\\n(média ± dp em 10 partições; pontos = partições)',
             fontsize=10, color='#191919')
ax.grid(axis='x', visible=False)
fig.savefig(FIG / 'melhor_bow_vs_tfidf.png'); plt.show()""")

md("""### 6.2 Efeito dos hiperparâmetros

A média da acurácia para cada valor de hiperparâmetro (marginalizando os demais) mostra
quais escolhas mais pesam e se o comportamento das duas representações é parecido.""")

code("""fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), sharey=True)
for ax, (col, titulo) in zip(axes, [('hidden', 'Camadas ocultas'), ('activation', 'Ativação'),
                                    ('solver', 'Solver'), ('lr', 'Taxa de aprendizado')]):
    g = pd.DataFrame({n: t.groupby(col).acc_media.mean() * 100 for n, t in tabs.items()})
    x = np.arange(len(g)); w = 0.36
    for j, n in enumerate(g.columns):
        ax.bar(x + (j - 0.5) * (w + 0.02), g[n], width=w, color=COR[n], label=n)
    ax.set_xticks(x, g.index.astype(str)); ax.set_title(titulo, fontsize=10, color='#191919')
    ax.grid(axis='x', visible=False)
axes[0].set_ylabel('Acurácia média (%)'); axes[0].set_ylim(50, 85)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='upper right',
           ncol=2, bbox_to_anchor=(1.0, 1.08))
fig.suptitle('Acurácia média por valor de hiperparâmetro (36 configurações por base)',
             fontsize=10.5, color='#191919', y=1.06, x=0.4)
fig.savefig(FIG / 'efeito_hiperparametros.png'); plt.show()

efeitos = pd.concat({col: pd.DataFrame({n: t.groupby(col).acc_media.mean() for n, t in tabs.items()})
                     for col in ['hidden', 'activation', 'solver', 'lr']})
efeitos.to_csv(RES / 'efeito_hiperparametros.csv')
efeitos.round(4)""")

code("""# Solver x ativação: onde está a queda do SGD?
pd.concat({n: t.pivot_table(index=['solver', 'lr'], columns='activation', values='acc_media')
           for n, t in tabs.items()}, axis=1).round(3)""")

md("""**Diagnóstico do SGD.** As médias acima escondem um efeito de otimização. Com SGD, uma
partição *colapsa* quando o treino para cedo com acurácia próxima do acaso. O scikit-learn
encerra o treino quando a perda não melhora mais que `tol` por 10 épocas seguidas
(`n_iter_no_change`). Abaixo, uma partição é contada como colapsada quando sua acurácia fica abaixo de 60%.""")

code("""diag = pd.concat({n: t.groupby('solver').agg(
    acc_media=('acc_media', 'mean'), configs_com_colapso=('folds_colapsados', lambda s: (s > 0).sum()),
    folds_colapsados=('folds_colapsados', 'sum')) for n, t in tabs.items()})
diag.to_csv(RES / 'diagnostico_sgd.csv')
print(diag.round(4))
print()
for n, t in tabs.items():
    print(n, '— melhor configuração:', t.loc[t.acc_media.idxmax(), 'folds_colapsados'], 'de 10 folds colapsados')

# Magnitude das entradas: explica por que o SGD sofre mais com TF-IDF
for n, (X, _) in bases.items():
    nz = X[X > 0]
    print(f'{n:7s} valores não nulos: média {nz.mean():.3f}, máx {nz.max():.3f}; '
          f'norma L2 média por frase {np.linalg.norm(X, axis=1).mean():.3f}')""")

code("""# Comparação restrita ao solver Adam (sem o efeito do SGD)
adam = lado.merge(tabs['BOW'][chave], on=chave)
adam = adam[adam.solver == 'adam']
s3, p3 = wilcoxon(adam.acc_media_BOW, adam.acc_media_TFIDF)
print(f'Somente Adam (18 configs): BOW {adam.acc_media_BOW.mean():.4f} x TF-IDF {adam.acc_media_TFIDF.mean():.4f}; '
      f'BOW vence em {(adam.dif_TFIDF_menos_BOW < 0).sum()}/18; Wilcoxon W = {s3:.1f}, p = {p3:.4f}')
testes = pd.read_csv(RES / 'testes_wilcoxon.csv')
testes.loc[len(testes)] = ['somente adam, 18 configs', s3, p3, adam.dif_TFIDF_menos_BOW.mean()]
testes.to_csv(RES / 'testes_wilcoxon.csv', index=False)

# Melhor configuração estável (Adam) de cada base
melhor_adam = {}
for n, r in grids.items():
    i = r[r.param_solver == 'adam'].mean_test_acc.idxmax()
    melhor_adam[n] = {'params': r.loc[i, 'params'], 'acc': scores_por_fold(r, i)}
    print(f'{n:7s} melhor Adam: {melhor_adam[n]["acc"].mean():.4f} ± {melhor_adam[n]["acc"].std():.4f} | {r.loc[i, "params"]}')""")

md("""### 6.3 Matrizes de confusão

As predições vêm de `cross_val_predict` com 5-fold estratificado: cada frase é predita uma vez,
por um modelo que não a viu no treino.""")

code("""fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
cms = {}
for ax, n in zip(axes, bases):
    X, y = bases[n]
    mlp = MLPClassifier(max_iter=1000, random_state=1, **melhor[n]['params'])
    yp = cross_val_predict(mlp, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=1), n_jobs=-1)
    cm = confusion_matrix(y, yp); cms[n] = cm
    print(f'===== {n} =====')
    print(classification_report(y, yp, target_names=['negativo', 'positivo'], digits=3))
    ramp = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        'r', ['#ffffff', COR[n]])
    ax.imshow(cm, cmap=ramp, vmin=0, vmax=500)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > 250 else '#191919')
    ax.set_xticks([0, 1], ['neg', 'pos']); ax.set_yticks([0, 1], ['neg', 'pos'])
    ax.set_xlabel('Predito'); ax.set_ylabel('Real'); ax.grid(False)
    ax.set_title(f'{n} — acc {np.trace(cm) / cm.sum():.1%}', fontsize=10, color='#191919')
fig.savefig(FIG / 'matrizes_confusao.png'); plt.show()
pd.DataFrame({n: cm.ravel() for n, cm in cms.items()}, index=['TN', 'FP', 'FN', 'TP']).to_csv(
    RES / 'matrizes_confusao.csv')""")

md("""### 6.4 Experimento extra — sem vazamento de informação

Os CSVs da etapa 4 foram gerados com **todas** as 1000 frases. Por isso, o vocabulário (`min_df=2`)
e o IDF já "conhecem" as frases que depois aparecem nos folds de teste. Para medir o efeito disso,
duas configurações de cada base são reavaliadas com um `Pipeline(vetorizador → MLP)`, em que
o vetorizador é ajustado **apenas** no treino de cada fold:

- a melhor configuração geral (SGD), que é instável;
- a melhor configuração com Adam, que é estável.

Também é registrado em quantas épocas cada modelo parou (`n_iter_`).""")

code("""textos = (DATA / 'textos_preprocessados.txt').read_text(encoding='utf-8').split('\\n')
y_txt = np.array([int(v) for v in (DATA / 'labels.txt').read_text().split('\\n')])
assert len(textos) == len(y_txt) == 1000

vetorizadores = {'BOW': CountVectorizer(min_df=2), 'TF-IDF': TfidfVectorizer(min_df=2)}
linhas = []
for n in bases:
    for rotulo, ref in [('melhor geral (SGD)', melhor[n]), ('melhor Adam', melhor_adam[n])]:
        pipe = Pipeline([('vet', vetorizadores[n]),
                         ('mlp', MLPClassifier(max_iter=1000, random_state=1, **ref['params']))])
        r = cross_validate(pipe, np.array(textos), y_txt, cv=CV, scoring='accuracy',
                           n_jobs=-1, return_estimator=True)
        s, its = r['test_score'], [e['mlp'].n_iter_ for e in r['estimator']]
        linhas.append({'base': n, 'config': rotulo, 'acc_CSV': ref['acc'].mean(),
                       'acc_pipeline': s.mean(), 'dp_pipeline': s.std(),
                       'folds_colapsados': int((s < 0.6).sum()), 'epocas_min_max': f'{min(its)}–{max(its)}'})
vaz = pd.DataFrame(linhas)
vaz['diferenca'] = vaz.acc_pipeline - vaz.acc_CSV
vaz.to_csv(RES / 'vazamento.csv', index=False)
vaz.round(4)""")

md("""### 6.5 Conclusão

A interpretação dos números acima está no relatório (`relatorio/relatorio.pdf`).""")

nb.cells = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/02_mlp_bow_vs_tfidf.ipynb')
print('ok')
