# Comparação Empírica: Vanilla GAN vs Wasserstein GAN

Este projeto implementa e compara duas arquiteturas fundamentais de Redes Adversárias Generativas (GANs):

- **Vanilla GAN** (Goodfellow et al., 2014): Utiliza Binary Cross-Entropy Loss e discriminador com sigmoid
- **Wasserstein GAN** (Arjovsky et al., 2017): Emprega Wasserstein Distance e weight clipping para maior estabilidade

## 📋 Requisitos

- Python 3.7+
- PyTorch
- NumPy
- Matplotlib

### Setup com uv (recomendado)

```bash
# Criar ambiente virtual
uv venv

# Ativar ambiente virtual
source .venv/bin/activate

# Instalar dependências
uv pip install torch numpy matplotlib
```

### Setup tradicional (pip)

```bash
pip install torch numpy matplotlib
```

## 🚀 Como Executar

### 1. Geração do Dataset Sintético

Gera 1000 imagens 16×16 pixels com três formas geométricas (círculos, quadrados e triângulos).

```bash
python codigo_1_geracao_dados_sinteticos.py
```

**Saída:** `synthetic_dataset.pkl` e `dataset_samples.png`  
**Tempo estimado:** ~1 minuto

### 2. Treinamento das GANs

Treina ambas as arquiteturas por 100 épocas usando o dataset gerado.

```bash
python codigo_2_vanilla_wgan.py
```

**Saídas:**
- `vanilla_gan_samples/` - Amostras geradas pela Vanilla GAN
- `wgan_samples/` - Amostras geradas pela WGAN
- `metrics/` - Métricas de treinamento (perdas, acurácias, tempo)

**Tempo estimado:** 30-60 minutos (mais rápido com GPU)

### 3. Análise Comparativa

Gera gráficos comparativos e relatório textual dos resultados.

```bash
python codigo_3_analise_comparativa.py
```

**Saídas na pasta `analises/`:**
- `comparacao_perdas.png` - 4 gráficos comparativos
- `velocidade_convergencia.png` - Análise temporal
- `relatorio_comparativo.txt` - Relatório interpretativo

**Tempo estimado:** ~10 segundos

## 🔬 Experimentos Adicionais

Após o baseline, realize pelo menos **3 experimentos** modificando hiperparâmetros no arquivo `codigo_2_vanilla_wgan.py`:

| Hiperparâmetro | Descrição | Valores sugeridos |
|----------------|-----------|-------------------|
| `LATENT_DIM` | Dimensão do espaço latente | 16, 64, 128 |
| `LEARNING_RATE_G` / `LEARNING_RATE_D` | Taxa de aprendizado | 0.0001, 0.0005, 0.001 |
| `N_CRITIC` | Atualizações do critic por gerador (WGAN) | 1, 3, 10 |
| `WEIGHT_CLIP` | Limite de weight clipping (WGAN) | 0.005, 0.05, 0.1 |

> **Dica:** Renomeie as pastas de saída antes de cada experimento para preservar os resultados anteriores.

## 📁 Estrutura do Projeto

```
GAN/
├── codigo_1_geracao_dados_sinteticos.py
├── codigo_2_vanilla_wgan.py
├── codigo_3_analise_comparativa.py
├── gan_notebook.ipynb          # Versão notebook
├── docs/                       # Documentação
├── synthetic_dataset.pkl       # Dataset gerado
├── vanilla_gan_samples/        # Amostras Vanilla GAN
├── wgan_samples/               # Amostras WGAN
├── metrics/                    # Métricas de treinamento
├── outputs/                    # Outputs adicionais
└── analises/                   # Análises comparativas
```

## 📚 Referências

- Goodfellow, I. et al. (2014). *Generative Adversarial Networks*
- Arjovsky, M. et al. (2017). *Wasserstein GAN*
