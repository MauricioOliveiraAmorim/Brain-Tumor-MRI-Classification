# Dataset

As imagens do dataset **não estão versionadas neste repositório** (7.200 imagens MRI, ~90MB+ — inviável para Git/GitHub). Esta pasta documenta a origem, estrutura e como reconstruir os dados localmente.

## Origem

- **Nome:** Brain Tumor MRI Dataset
- **Fonte:** Kaggle — [masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **Licença:** consulte a página do Kaggle para os termos de uso.

## Distribuição das classes

| Classe | Total | Treino | Teste |
|---|---|---|---|
| Glioma | 1.800 | 1.400 | 400 |
| Meningioma | 1.800 | 1.400 | 400 |
| No Tumor | 1.800 | 1.400 | 400 |
| Pituitary | 1.800 | 1.400 | 400 |
| **Total** | **7.200** | **5.600 (77,8%)** | **1.600 (22,2%)** |

## Como baixar

**Opção 1 — manual:**
1. Acesse o link do Kaggle acima e clique em "Download".
2. Extraia o `.zip` dentro desta pasta (`Dataset/`).

**Opção 2 — via Kaggle API:**
```bash
pip install kaggle
# configure seu token em ~/.kaggle/kaggle.json (veja https://www.kaggle.com/docs/api)
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p Dataset/ --unzip
```

## Estrutura esperada após o download

```
Dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

Essa é a estrutura padrão do Kaggle e é o que os notebooks em `Modelos/` esperam ao apontar a variável `DATA_ROOT` para esta pasta.

## Pré-processamento aplicado (feito em código, não nos arquivos)

- Resize para 224×224
- Normalização com média/desvio-padrão do ImageNet
- Flip horizontal com 50% de chance (aplicado antes do treino, na fase de pré-processamento)
- Nas variações mais avançadas: RandomResizedCrop, rotação, ColorJitter e RandomErasing (ver notebooks de cada variação para detalhes exatos)
