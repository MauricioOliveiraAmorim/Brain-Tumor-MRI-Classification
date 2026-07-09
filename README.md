# Brain Tumor MRI Classification with CNNs

Classificação automática de tumores cerebrais em imagens de ressonância magnética (MRI) usando um ensemble ponderado de redes convolucionais (DenseNet-169, InceptionV3 e EfficientNetV2-S), com fine-tuning incremental, data augmentation e Test-Time Augmentation (TTA).

Trabalho submetido ao **CBEB 2026** (Congresso Brasileiro de Engenharia Biomédica).

**Resultado final (Ensemble Top-3 + TTA):** **93.94% de acurácia** e **93.82% de Macro F1-Score** no conjunto de teste (1.600 imagens, 4 classes).

## Autores

- Mauricio Oliveira Amorim — [mauricio.amorim13@gmail.com](mailto:mauricio.amorim13@gmail.com)
- Gustavo Chaves Macêdo — [gustavochavesmacedo19@gmail.com](mailto:gustavochavesmacedo19@gmail.com)
- Lucca Limoeiro Tavares Rodrigues — [luccalimoeiro.ltr@gmail.com](mailto:luccalimoeiro.ltr@gmail.com)

Cie. da Computação — Universidade de Fortaleza (UNIFOR)

## Sobre o projeto

Tumores cerebrais estão entre as condições mais graves que afetam o sistema nervoso central, e o diagnóstico precoce por imagem é essencial para o planejamento clínico. Este projeto avalia o uso de CNNs pré-treinadas como ferramenta de apoio ao diagnóstico, classificando exames de MRI em 4 categorias: **glioma**, **meningioma**, **tumor pituitário** e **sem tumor**.

O estudo foi conduzido em três etapas incrementais:

1. **Baseline** — avaliação de 4 arquiteturas pré-treinadas (DenseNet-121, MobileNetV3, InceptionV3, EfficientNetV2) com backbone congelado e augmentation leve.
2. **Fine-tuning** — descongelamento parcial das camadas finais (`denseblock4` + `norm5` no caso da DenseNet), learning rates diferenciais e ajustes de scheduler/early stopping.
3. **Ensemble + TTA** — combinação ponderada (pela Macro F1 de validação) dos três melhores modelos, com Test-Time Augmentation em 4 variações por imagem (original, flip horizontal, flip vertical, rotação de 90°).

## Dataset

- **Fonte:** [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) — `masoudnickparvar/brain-tumor-mri-dataset`
- **Total:** 7.200 imagens, 4 classes balanceadas (1.800 cada)
- **Split:** 5.600 treino (77,8%) / 1.600 teste (22,2%)

| Classe | Total | Treino | Teste |
|---|---|---|---|
| Glioma | 1.800 | 1.400 | 400 |
| Meningioma | 1.800 | 1.400 | 400 |
| No Tumor | 1.800 | 1.400 | 400 |
| Pituitary | 1.800 | 1.400 | 400 |

**Pré-processamento:** resize para 224×224, normalização com média/desvio-padrão do ImageNet, e flip horizontal com 50% de chance aplicado antes do treino.

## Resultados

> Tabelas completas em CSV e figuras (curvas de aprendizado, matrizes de confusão) em [`Resultados/`](Resultados/).

### Modelos individuais (melhor variação de cada)

| Modelo | Acurácia | Precisão | Recall | Macro F1-Score |
|---|---|---|---|---|
| DenseNet-169 | 0.9350 | 0.94 | 0.93 | 0.9338 |
| InceptionV3 | 0.9306 | 0.94 | 0.93 | 0.9292 |
| EfficientNet-V2-S | 0.9038 | 0.89 | 0.89 | 0.9023 |
| **Ensemble Top-3 + TTA** | **0.9394** | **0.94** | **0.94** | **0.9382** |

InceptionV3 foi o melhor modelo individual isolado (F1 0.93 na validação), mas a combinação dos três modelos via **média ponderada das probabilidades** (peso proporcional à Macro F1 de cada um na validação) superou todos os modelos isolados.

### Principais achados

- A confusão entre **glioma e meningioma** foi o maior desafio (maior similaridade visual entre as classes). No baseline, o recall de glioma era de apenas 0.68; no ensemble, subiu para 0.81.
- A classe meningioma teve a maior melhora: de 86% para 95% de classificações corretas após o ensemble.
- O fine-tuning parcial foi a técnica de maior impacto isolado na performance, acelerando e estabilizando a convergência em relação ao baseline totalmente congelado.
- O ensemble aumenta o custo de inferência em ~12× (3 modelos × 4 variações de TTA), custo considerado aceitável para uma aplicação de apoio diagnóstico, onde precisão é mais crítica que velocidade.

## Estrutura do repositório

```
.
├── README.md
├── requirements.txt
├── Artigo/
│   └── Brain_Tumor_MRI_Classification_CBEB2026.pdf   # Artigo submetido ao CBEB 2026
├── Dataset/
│   └── README.md                                     # Origem, distribuição de classes e como baixar
├── Modelos/
│   ├── variacao_0_baseline/
│   │   └── 00_baseline_densenet121.ipynb             # Baseline: backbone congelado, 4 arquiteturas
│   ├── variacao_1/
│   │   ├── 01_densenet169_finetuning_v1.ipynb        # Fine-tuning parcial, augmentation leve
│   │   └── 01_densenet169_finetuning_v1.py            # Versão em script do mesmo notebook
│   ├── variacao_2/
│   │   └── 02_densenet169_finetuning_v2.ipynb        # Fine-tuning + augmentation avançado + TTA
│   └── ensemble/
│       └── 03_ensemble_weighted_tta.ipynb            # Ensemble ponderado (DenseNet169+InceptionV3+EffNetV2-S) + TTA
└── Resultados/
    ├── README.md                                     # Resumo dos resultados e legenda das figuras
    ├── resultados_completos_todas_variacoes.pdf      # Relatório com TODAS as combinações arquitetura × variação testadas
    ├── tabela4_resultados_individuais.csv
    ├── tabela5_resultados_ensemble.csv
    └── figuras/
        ├── fig1_baseline_densenet121_learning_curve.png
        ├── fig2_variation2_densenet169_learning_curve.png
        ├── fig3_baseline_confusion_matrix.png
        └── fig4_ensemble_confusion_matrix.png
```

## Como reproduzir

### 1. Ambiente

```bash
git clone https://github.com/ChangedRuby/Image-Model.git
cd Image-Model
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Requer GPU com CUDA para tempos de treino razoáveis (os experimentos originais foram rodados em uma RTX 3060 12GB).

### 2. Dataset

Veja [`Dataset/README.md`](Dataset/README.md) para instruções completas de download (manual ou via Kaggle API) e a estrutura de pastas esperada. Resumindo: baixe o [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) do Kaggle e extraia dentro de `Dataset/`, mantendo as pastas `Training/` e `Testing/`. Depois, ajuste a variável `DATA_ROOT` no topo de cada notebook para apontar para `Dataset/`.

### 3. Treino

Rode os notebooks em `Modelos/` na ordem: `variacao_0_baseline` → `variacao_1` → `variacao_2` → `ensemble`. Cada notebook é autocontido e salva o melhor checkpoint (`.pth`) com base na menor `val_loss`. O notebook em `Modelos/ensemble/` espera os checkpoints das arquiteturas individuais já treinadas para montar o ensemble.

> Os pesos treinados (`.pth`) não estão versionados neste repositório por tamanho — treine localmente seguindo os passos acima ou entre em contato com os autores.

## Stack técnica

- Python, PyTorch, Torchvision
- DenseNet-169, InceptionV3, EfficientNetV2-S (transfer learning via ImageNet)
- scikit-learn (métricas), Matplotlib (visualizações)
- Treinado localmente com CUDA (RTX 3060 12GB)

## Citação

Se este trabalho for útil para sua pesquisa, considere citar:

```
M. O. Amorim, G. C. Macêdo, and L. L. T. Rodrigues,
"Application of Convolutional Neural Networks for Brain Tumor Classification in MRI Images,"
Congresso Brasileiro de Engenharia Biomédica (CBEB), Fortaleza, 2026.
```

## Licença

Este projeto é disponibilizado para fins acadêmicos e educacionais.
