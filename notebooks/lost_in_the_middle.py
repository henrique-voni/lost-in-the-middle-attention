# %% [markdown]
# # Lost in the Middle em modelos pequenos: o que a atenção mostra
#
# Em 2023, Liu et al. mostraram que LLMs usam pior a informação que está **no meio** de um contexto
# longo: com a resposta escondida num de 20 documentos, a acurácia forma uma curva em **U**. É alta
# quando o documento relevante está no começo ou no fim e cai quando ele está no meio. Os modelos
# testados eram grandes (GPT-3.5, Claude 1.3, MPT-30B, LongChat-13B). Na versão final do paper, os
# autores também testaram o Llama-2 em três tamanhos, e o U só apareceu no de 13B e no de 70B: o de 7B
# favorecia apenas o fim do contexto (Seção 4.3).
#
# Este notebook repete o experimento, com os **dados do próprio paper**, em três **modelos pequenos**
# de 2025, de 3 a 4 bilhões de parâmetros e de famílias diferentes: Qwen3-4B, Phi-4-mini e SmolLM3-3B.
# Não é o mesmo cenário do paper (outros modelos, outro tamanho, outra geração), então as conclusões
# daqui valem para esses modelos. Além do comportamento, olhamos **dentro** deles: quanta atenção o
# modelo dá a cada documento no momento de gerar a resposta.
#
# - **Experimento 1 (comportamento):** acurácia × posição do documento relevante.
# - **Experimento 2 (mecanismo):** atenção relativa em cada documento × posição do documento relevante.
#
# **Referências**
# - Liu et al. (2023/2024). *Lost in the Middle: How Language Models Use Long Contexts.* TACL. [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)
# - Hsieh et al. (2024). *Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization.* [arXiv:2406.16008](https://arxiv.org/abs/2406.16008)
# - Xiao et al. (2023). *Efficient Streaming Language Models with Attention Sinks.* [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)

# %% [markdown]
# ## Setup
#
# No Colab, use um runtime com GPU (**Ambiente de execução → Alterar o tipo → T4 GPU**). A célula
# abaixo clona o repositório e instala as dependências. Localmente, rode a partir da raiz do repo.

# %%
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/henrique-voni/lost-in-the-middle-attention"
if "google.colab" in sys.modules and not Path("lost-in-the-middle-attention").exists():
    subprocess.run(["git", "clone", "-q", REPO], check=True)
ROOT = Path("lost-in-the-middle-attention") if Path("lost-in-the-middle-attention").exists() else Path("..").resolve()
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")], check=True)
sys.path.insert(0, str(ROOT))

# %% [markdown]
# `RUN_FULL = False` carrega os resultados pré-computados (rodados no Colab, em T4 e L4) e roda só uma
# demo curta ao vivo. `RUN_FULL = True` refaz tudo, o que leva várias horas: 3 modelos × (300 perguntas
# × 5 posições + 300 sem documentos + 300 só com o documento relevante + 100 × 20 para a atenção).

# %%
RUN_FULL = False
MODELS = ["qwen3-4b", "phi4-mini", "smollm3-3b"]
RESULTS = ROOT / "results"

if RUN_FULL:
    for m in MODELS:
        for exp, n in [("accuracy", "300"), ("closedbook", "300"), ("oracle", "300"), ("attention", "100")]:
            subprocess.run([sys.executable, str(ROOT / "scripts/run_experiments.py"), "--model", m,
                            "--exp", exp, "--n", n, "--out", str(RESULTS)], check=True)

# %% [markdown]
# ## Os dados
#
# Perguntas do NaturalQuestions-Open, cada uma com 20 documentos da Wikipedia: 1 contém a resposta
# (o "ouro") e 19 são distratores recuperados por um retriever, relevantes ao tema mas sem a resposta.
# O paper publica os arquivos com o ouro nas posições 1, 5, 10, 15 e 20. Como o script deles só
# **insere** o ouro numa lista fixa de distratores, geramos qualquer posição a partir do `gold_at_0`
# (há um teste no repo verificando isso contra o arquivo `gold_at_9` do paper).

# %%
from litm.data import build_prompt, download, load_examples, move_gold

examples = load_examples(download(ROOT / "data"))
ex = examples[0]
prompt, docs = build_prompt(ex["question"], move_gold(ex, 10))
print(f"{len(examples)} perguntas. Exemplo com o ouro na posição 10:\n")
print(prompt[:700], "\n[...]\n", prompt[-300:])
print("\nResposta-ouro:", ex["answers"])

# %% [markdown]
# ## Como a atenção é medida
#
# Para cada prompt, olhamos a **atenção do último token** (de onde sai o primeiro token da resposta)
# para todos os tokens anteriores, em cada camada, com média sobre as cabeças.
#
# Dois cuidados:
# 1. **Memória.** O modo `eager` do transformers, o único que devolve os pesos, materializa
#    `cabeças × T × T` por camada (~3 GB com 4k tokens). Registramos uma função de atenção própria
#    que usa `sdpa` para a saída e calcula **só a última linha** `softmax(q_último · Kᵀ)`. Ela é
#    testada contra o `eager` (diferença < 5e-4 com os mesmos q e k).
# 2. **Attention sink.** Os primeiros tokens recebem muita atenção independente do conteúdo
#    (Xiao et al., 2023). Por isso só contamos a atenção que cai **dentro dos documentos** e
#    normalizamos pelo tamanho de cada um: `1,0` = o documento recebe atenção proporcional ao
#    tamanho; `3,0` = três vezes mais.
#
# Usamos fp16 e não bf16: em bf16 a atenção do Qwen3 se desvia até 0,05 da referência em fp32 nas
# camadas finais; em fp16, ~0,001.

# %%
import inspect

from litm import analysis, model

print(inspect.getsource(model.last_row_sdpa))
print(inspect.getsource(analysis.relative_doc_attention))

# %% [markdown]
# ## Experimento 1: acurácia × posição
#
# Mesma métrica do paper: acerta se alguma resposta-ouro normalizada aparece na **primeira linha**
# da resposta. Greedy, até 100 tokens. N = 300 perguntas por posição, as mesmas para todos os
# modelos. Intervalos de confiança de 95% (Wilson).
#
# Duas referências do paper, com as mesmas 300 perguntas: **sem documentos** (só a pergunta: o que o
# modelo sabe de memória) e **só o documento relevante** (o teto, com contexto perfeito).

# %%
import numpy as np
import pandas as pd
from IPython.display import Image, display

from litm.plots import accuracy_table, gold_curve, plot_layer_heatmap, plot_main, positional_bias

tables = {m: accuracy_table(pd.read_csv(RESULTS / f"accuracy_{m}.csv")) for m in MODELS}
acc = pd.concat(tables.values())
acc["acc (IC 95%)"] = acc.apply(lambda r: f"{100 * r.acc:.0f}% ({100 * r.lo:.0f}-{100 * r.hi:.0f})", axis=1)
refs = {m: tuple(pd.read_csv(RESULTS / f"{e}_{m}.csv").correct.mean() for e in ("closedbook", "oracle"))
        for m in MODELS}
tab = acc.pivot(index="model", columns="position", values="acc (IC 95%)")
tab.insert(0, "sem docs", [f"{100 * refs[m][0]:.0f}%" for m in tab.index])
tab["só o relevante"] = [f"{100 * refs[m][1]:.0f}%" for m in tab.index]
tab

# %% [markdown]
# **As diferenças entre posições são reais?** As 300 perguntas são as mesmas em todas as posições, então
# o teste certo é pareado (McNemar exato): só contam as perguntas que o modelo acerta numa posição e
# erra na outra. Os ICs acima, um por posição, subestimam essas diferenças.

# %%
from litm.analysis import mcnemar_p

rows = []
for m in MODELS:
    w = pd.read_csv(RESULTS / f"accuracy_{m}.csv").pivot(index="qid", columns="position", values="correct")
    for a, b in [(1, 10), (20, 10)]:
        x, y = (w[a] > w[b]).sum(), (w[a] < w[b]).sum()
        rows.append((m, f"{a} × {b}", x, y, round(mcnemar_p(x, y), 3)))
pd.DataFrame(rows, columns=["model", "A × B", "acerta só em A", "acerta só em B", "p"])

# %% [markdown]
# **Quanto do ganho do contexto sobra em cada posição?** `(acurácia − sem docs) / (só o relevante − sem
# docs)`: 0 = o modelo só acerta o que já sabia; 1 = usa o documento como se ele estivesse sozinho.

# %%
pd.DataFrame({m: (tables[m].set_index("position").acc - refs[m][0]) / (refs[m][1] - refs[m][0])
              for m in MODELS}).T.round(2)

# %% [markdown]
# ## Experimento 2: atenção × posição
#
# Mesmo prompt, só o forward (sem gerar). N = 100 perguntas (subconjunto das 300) × 20 posições.

# %%
rels = {}
for m in MODELS:
    z = np.load(RESULTS / f"attention_{m}.npz")
    rels[m] = (z["rel"], z["positions"])
curves = {m: gold_curve(*rels[m]) for m in MODELS}

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plot_main(tables, curves, refs, FIG / "main.png")
display(Image(FIG / "main.png", width=700))

# %% [markdown]
# **Viés posicional puro.** Atenção média em cada posição *quando ela não tem o documento relevante*.
# Se o modelo olhasse só o conteúdo, a curva seria plana.

# %%
pd.DataFrame({m: positional_bias(*rels[m]) for m in MODELS}, index=range(1, 21)).round(2).T

# %% [markdown]
# **Em que camadas o viés aparece?** Atenção relativa no documento relevante, por camada.

# %%
for m in MODELS:
    plot_layer_heatmap(*rels[m], m, FIG / f"heatmap_{m}.png")
    display(Image(FIG / f"heatmap_{m}.png", width=600))

# %% [markdown]
# ## Demo ao vivo
#
# Roda uma amostra pequena com o SmolLM3-3B (o menor dos três) para você ver o pipeline funcionando:
# acurácia com 10 perguntas nas posições 1, 10 e 20, e atenção com 5 perguntas nas 20 posições.
# Leva alguns minutos numa T4, incluindo o download do modelo (~6 GB).

# %%
DEMO = ROOT / "results_demo"
for exp, n, pos in [("accuracy", "10", "1,10,20"), ("attention", "5", None)]:
    cmd = [sys.executable, str(ROOT / "scripts/run_experiments.py"), "--model", "smollm3-3b",
           "--exp", exp, "--n", n, "--out", str(DEMO), "--data", str(download(ROOT / "data"))]
    subprocess.run(cmd + (["--positions", pos] if pos else []), check=True)

demo_acc = accuracy_table(pd.read_csv(DEMO / "accuracy_smollm3-3b.csv"))
z = np.load(DEMO / "attention_smollm3-3b.npz")
mean, _ = gold_curve(z["rel"], z["positions"])
print(demo_acc[["position", "acc"]].to_string(index=False))
print("\nAtenção relativa no ouro, posições 1..20:\n", np.round(mean, 2))

# %% [markdown]
# ## Conclusões
#
# 1. **A curva em U da acurácia aparece com clareza em um dos três modelos.** O Phi-4-mini acerta 60%
#    com o documento relevante no começo, 45% no meio e 61% no fim (McNemar p < 0,001 nas duas
#    comparações). O Qwen3-4B só favorece o começo (70% → 62%, p < 0,001), e no SmolLM3-3B o efeito
#    da posição é pequeno.
# 2. **O viés de atenção aparece nos três.** O documento relevante recebe de 3 a 5 vezes a atenção
#    proporcional ao tamanho quando está nas pontas, e de 1,2 a 2 vezes no meio. As pontas recebem
#    mais atenção mesmo quando não têm a resposta.
# 3. **Atenção e acurácia andam juntas.** O Phi-4-mini é o que mais concentra atenção no fim (5,3
#    vezes na posição 20) e é o único que recupera a acurácia ali.
# 4. **Os documentos irrelevantes custam mais que a posição.** Só com o documento relevante, os três
#    acertam de 85% a 90%. Com os 19 distratores, caem para 45% a 70%, em qualquer posição. No meio, o
#    Phi-4-mini mantém só 15% do ganho do contexto (45% contra 37% sem documentos); o Qwen3 e o
#    SmolLM3 mantêm cerca de metade.
#
# Na prática, para RAG e agentes: cortar o que não é relevante ajuda mais do que reordenar, e o que
# sobrar de mais importante vai nas pontas do contexto.
#
# ## Limitações
#
# - **Atenção não é explicação.** Medimos para onde o último token olha, com média sobre cabeças e
#   camadas. Isso acompanha o uso do documento, mas não prova causa.
# - **Modelos pequenos e N moderado.** São modelos de 3 a 4B, com 300 perguntas na acurácia (IC de
#   cerca de ±5 pontos) e 100 na atenção. Modelos maiores podem se comportar de outro jeito.
# - **Métrica de substring.** É a do paper, mas favorece respostas longas, e o Qwen3 e o SmolLM3
#   respondem com cerca de 60 palavras. Pontuar só as primeiras 10 ou 20 palavras baixa a acurácia de
#   todos, mas não muda o formato das curvas: o U do Phi-4-mini continua e os outros seguem sem U.
# - **Hardware misto.** Rodamos no Colab, em T4 e L4, sempre em fp16. A acurácia do SmolLM3-3B ficou
#   dividida entre as duas GPUs. A diferença numérica entre elas só troca uma resposta gerada quando
#   os dois tokens mais prováveis estão praticamente empatados.
