"""Gera uma figura exploratória a partir das tabelas produzidas por camadas.py."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

path = Path(__file__).resolve().parent
with (path / "regras.csv").open() as f:
    scores = {(r["modelo"], r["versao"], r["regra"]): r for r in csv.DictReader(f)}
with (path / "transicoes_configuracao.csv").open() as f:
    switches = {(r["modelo"], r["versao"]): r for r in csv.DictReader(f)}
models = list(dict.fromkeys(k[0] for k in scores))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")

ax = axes[0]
styles = [
    ("olmo_hddx", "Juiz principal", "#136581", "o"),
    ("mistral_hddx", "Mistral com H-DDx", "#136581", "s"),
    ("literal", "Nome literal", "#b44c23", "D"),
    ("categoria_cid", "Categoria CID via Olmo", "#8350a3", "^"),
]
for offset, (method, label, color, marker) in zip(np.linspace(-.25, .25, len(styles)), styles):
    for i, model in enumerate(models):
        row = scores[model, "AO", method]
        values = [float(row[k]) for k in ("ic95_inf", "delta_pp", "ic95_sup")]
        ax.plot([values[0], values[2]], [i+offset]*2, color=color, lw=1)
        ax.plot(values[1], i+offset, marker, ms=5, color=color, label=label if i == 0 else None)
ax.axvline(0, color=".4", lw=.7)
ax.set(title="Diferença de Top-5 ao mudar o formato",
       xlabel="Achados menos perguntas (p.p.)", yticks=range(len(models)), yticklabels=models)
ax.invert_yaxis()
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncols=2, fontsize=8, frameon=False)

ax = axes[1]
measures = [
    ("muda_acerto_repetindo_O", "Repetir perguntas", "#b8bac0"),
    ("muda_acerto_juiz_principal", "Mudar para achados", "#136581"),
    ("troca_olmo_mistral_fixando_resposta_O", "Trocar juiz com resposta fixa", "#b44c23"),
]
for offset, (key, label, color) in zip((-.24, 0, .24), measures):
    vals = [100 * int(switches[m, "AO"][key]) / int(switches[m, "AO"]["pares"]) for m in models]
    ax.barh(np.arange(len(models)) + offset, vals, height=.21, color=color, label=label)
ax.set(title="Com que frequência vira o acerto?",
       xlabel="Comparações com acerto diferente (%)", yticks=range(len(models)), yticklabels=models)
ax.invert_yaxis()
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncols=2, fontsize=8, frameon=False)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.18)
fig.suptitle("Sensibilidade ao formato e à regra de avaliação", fontsize=14)
fig.savefig(path / "sensibilidade_avaliacao.pdf")
