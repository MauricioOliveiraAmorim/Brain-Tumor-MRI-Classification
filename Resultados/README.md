# Resultados

Métricas e figuras do projeto — do artigo submetido ao CBEB 2026 e do log completo de experimentos.

## Relatório completo

- **`resultados_completos_todas_variacoes.pdf`** — relatório com **todas** as combinações arquitetura × variação testadas ao longo do desenvolvimento (DenseNet-121/169, MobileNetV3, InceptionV3, EfficientNetV2 em Baseline, Variação 1, Variação 2 e Variação 3), com tabelas de classification report, curvas de aprendizado e matrizes de confusão de cada execução. Este documento é material suplementar — o resultado oficial do trabalho é o Ensemble reportado no artigo (ver abaixo).

## Tabelas (resultado oficial do artigo)

- `tabela4_resultados_individuais.csv` — desempenho de cada arquitetura em cada variação experimental (Baseline, Variação 1, Variação 2), como reportado no artigo.
- `tabela5_resultados_ensemble.csv` — desempenho dos três modelos escolhidos para o ensemble e do ensemble final com TTA.

## Figuras (`figuras/`)

| Arquivo | Descrição |
|---|---|
| `fig1_baseline_densenet121_learning_curve.png` | Curva de aprendizado (loss) do modelo baseline DenseNet-121 |
| `fig2_variation2_densenet169_learning_curve.png` | Curva de aprendizado (loss) do DenseNet-169 na Variação 2 (fine-tuning) |
| `fig3_baseline_confusion_matrix.png` | Matriz de confusão normalizada do baseline DenseNet-121 |
| `fig4_ensemble_confusion_matrix.png` | Matriz de confusão (contagem bruta) do modelo Ensemble final |

## Resumo

- **Melhor modelo individual (artigo):** InceptionV3 (Variação 2), Macro F1 = 0.93 na validação.
- **Melhor configuração geral:** Ensemble ponderado (DenseNet-169 + InceptionV3 + EfficientNet-V2-S) + TTA — **Acurácia 93.94% / Macro F1 93.82%** no conjunto de teste (resultado oficial do artigo).
- Maior ganho do ensemble: classe *meningioma*, de 86% → 95% de classificações corretas (comparando Fig. 3 com Fig. 4).
- Principal fonte de erro remanescente: confusão entre *glioma* e *meningioma* (similaridade visual entre as classes).

> **Nota sobre consistência dos números:** o relatório completo (`resultados_completos_todas_variacoes.pdf`) inclui um resultado exploratório do DenseNet-169 na Variação 2 com TTA (Macro F1 = 0.98) medido em um subconjunto de validação (800 imagens). Esse número **não é o oficial** — no artigo final, a mesma configuração foi reavaliada no conjunto de teste completo (1600 imagens), resultando em Acurácia 0.90 / Macro F1 0.8979 (Tabela 4). Use sempre as tabelas 4 e 5 deste diretório como fonte oficial dos números do artigo.

