"""Renderiza figuras a partir das tabelas de analisar.py."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DIR = Path(__file__).resolve().parent
BLUE = "#1b637b"
ORANGE = "#ae502b"
GRAY = "#555d64"


def ler(nome):
    with (DIR / nome).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def salvar(fig, nome):
    fig.savefig(DIR / (nome + ".pdf"))
    plt.close(fig)


def estilo(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(alpha=.16)


def ranking():
    """Visualize model rankings under the alternative evaluation configurations."""
    rows = ler("curva_topk.csv")
    modelos = list(dict.fromkeys(row["modelo"] for row in rows))
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(10, 5.7), layout="constrained")
    for i, (ax, model) in enumerate(zip(axes.flat, modelos)):
        for juiz, cor, label in [
            ("olmo_hddx", BLUE, "Olmo"), ("mistral_hddx", ORANGE, "Mistral"),
        ]:
            d = [r for r in rows if (r["modelo"], r["versao"], r["juiz"]) == (model, "AO", juiz)]
            x = [int(r["k"]) for r in d]
            y = [float(r["delta_pp"]) for r in d]
            lo, hi = [[float(r[k]) for r in d] for k in ("inf", "sup")]
            offset = -.045 if juiz == "olmo_hddx" else .045
            ax.errorbar(np.array(x) + offset, y, yerr=[np.array(y)-lo, hi-np.array(y)],
                        color=cor, marker="o", ms=3.5, capsize=2, lw=1, label=label)
        ax.axhline(0, color=GRAY, lw=.8)
        ax.set(title=model, xticks=range(1, 6))
        if i == 2:
            ax.legend(frameon=False, loc="lower left", fontsize=9)
        estilo(ax)
    axes.flat[-1].axis("off")
    fig.suptitle("Efeito do formato ao longo do ranking diagnóstico", fontsize=14)
    fig.supxlabel("Número de hipóteses consideradas (k) · barras indicam ICs marginais de 95%", fontsize=10)
    fig.supylabel("Diferença de acerto achados − perguntas (p.p.)")
    salvar(fig, "efeito_por_posicao")


def ponderacao():
    """Visualize how pathology weighting affects the estimated contrast."""
    rows = ler("ponderacao.csv")
    selected = [r for r in rows if r["versao"] == "AO" and r["juiz"] == "olmo_hddx"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    for i, row in enumerate(selected):
        for key, lo, hi, offset, cor, label in [
            ("delta_amostra_pp", "amostra_ic_inf", "amostra_ic_sup", -.13, BLUE, "Peso igual por paciente"),
            ("delta_patologias_iguais_pp", "iguais_ic_inf", "iguais_ic_sup", .13, ORANGE, "Peso igual por patologia"),
        ]:
            x, a, b = (float(row[k]) for k in (key, lo, hi))
            ax.errorbar(x, i+offset, xerr=[[x-a], [b-x]], fmt="o", ms=5, color=cor, capsize=3,
                        label=label if i == 0 else None)
    ax.axvline(0, color=GRAY, lw=.8)
    ax.set(title="Quanto o efeito do formato depende da composição da amostra?",
           xlabel="Diferença de acerto Top-5 achados − perguntas (p.p.) · ICs marginais de 95%",
           yticks=range(len(selected)), yticklabels=[r["modelo"] for r in selected])
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncols=2, frameon=False)
    estilo(ax)
    salvar(fig, "peso_das_patologias")


def discordancia():
    """Visualize disagreements between binary accuracy and hierarchical agreement."""
    rows = ler("top5_vs_f1_hierarquico.csv")
    selected = [r for r in rows if r["versao"] == "AO" and r["limiar_f1"] == "0.05"]
    modelos = list(dict.fromkeys(r["modelo"] for r in selected))
    by_pair = {(r["modelo"], r["transicao_top5"]): r for r in selected}
    fig, ax = plt.subplots(figsize=(9.7, 4.9), layout="constrained")
    y = 0
    ticks, labels = [], []
    for modelo in modelos:
        for estado, lab in [("perdeu", "perdeu"), ("igual", "igual"), ("ganhou", "ganhou")]:
            row = by_pair[modelo, estado]
            n = int(row["pares"])
            vals = [100*int(row[k])/n for k in ("f1_caiu", "f1_varia_menos_do_limiar", "f1_subiu")]
            left = 0
            for j, (dv, cor, nome) in enumerate(zip(vals, (ORANGE, "#d4d7dc", BLUE),
                                                   ("F1 caiu ≥ 0,05", "Magnitude < 0,05", "F1 subiu ≥ 0,05"))):
                ax.barh(y, dv, left=left, height=.88, color=cor, label=nome if y == 0 else None)
                if dv >= 9:
                    ax.text(left+dv/2, y, f"{dv:.0f}%", ha="center", va="center", fontsize=7,
                            color="white" if j != 1 else "#222222")
                left += dv
            ticks.append(y)
            labels.append(f"{modelo} · {lab} ({n:,})".replace(",", "."))
            y += 1
        y += .45
    ax.set(title="Mudança do F1 hierárquico em cada transição do acerto Top-5",
           xlabel="Percentual dos pares em cada linha", xlim=(0, 100),
           yticks=ticks, yticklabels=labels)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncols=3, frameon=False, fontsize=8)
    estilo(ax)
    salvar(fig, "top5_e_f1_hierarquico")


if __name__ == "__main__":
    ranking()
    ponderacao()
    discordancia()
