# Lost in the Middle em modelos pequenos: o que a atenção mostra

O *Lost in the Middle* (Liu et al.) testou modelos de 7 bilhões de parâmetros para cima. Aqui o experimento é repetido, com os
dados do próprio paper, em três modelos pequenos de 3 a 4 bilhões de parâmetros (Qwen3-4B, Phi-4-mini,
SmolLM3-3B), comparando a acurácia por posição do documento relevante com a atenção que o modelo dá a
cada documento.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henrique-voni/lost-in-the-middle-attention/blob/main/notebooks/lost_in_the_middle.ipynb)

![Acurácia e atenção por posição do documento relevante](figures/main.png)

## Rodar localmente

A demo ao vivo precisa de uma GPU com ~7 GB livres (pico de 6,6 GB numa T4; o notebook inteiro leva ~8 min
no Colab). Os resultados completos já estão em `results/`.

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
jupyter notebook notebooks/lost_in_the_middle.ipynb
```

Uma rodada avulsa, por exemplo acurácia com 10 perguntas em 3 posições:

```bash
python scripts/run_experiments.py --model smollm3-3b --exp accuracy --n 10 --positions 1,10,20
```

O notebook é editado em `notebooks/lost_in_the_middle.py` (jupytext). Para regerar o `.ipynb`:
`uvx jupytext --to ipynb notebooks/lost_in_the_middle.py`.

## Referências

- Liu et al. (2023/2024). *Lost in the Middle: How Language Models Use Long Contexts.* TACL. [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)
- Hsieh et al. (2024). *Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization.* [arXiv:2406.16008](https://arxiv.org/abs/2406.16008)
- Xiao et al. (2023). *Efficient Streaming Language Models with Attention Sinks.* [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)

## Dados

Perguntas do NaturalQuestions-Open com 20 documentos da Wikipedia cada, baixadas do
[repositório do paper](https://github.com/nelson-liu/lost-in-the-middle) (`qa_data/20_total_documents`).
