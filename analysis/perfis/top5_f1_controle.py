"""Top-5 igual, diferencial diferente: troca de formato contra repetição do mesmo prompt.

Uso: python -B top5_f1_controle.py /caminho/poc2

Para cada paciente e modelo, compara pares de respostas com o MESMO veredito Top-5:
  - repetição: 3 pares entre sementes dentro de perguntas e 3 dentro de achados
    (a referência é a média das duas proporções);
  - formato: os 9 pares perguntas x achados.
IC95%: bootstrap de pacientes dentro de cada patologia (marginal, exploratório).
"""
import sys
from itertools import combinations, product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analisar import carregar, salvar

B, SEMENTE = 10000, 2611
LIMIARES = (0.025, 0.05, 0.10)
DIR = Path(__file__).resolve().parent


def contar(h_a, h_b, f_a, f_b, pares, limiar):
    """Por paciente: pares com Top-5 igual e, entre eles, os com |ΔF1| >= limiar (None: soma |ΔF1|)."""
    num = den = 0
    for i, j in pares:
        igual = h_a[:, i] == h_b[:, j]
        d = np.abs(f_a[:, i] - f_b[:, j])
        valor = d if limiar is None else (d >= limiar - 1e-12)
        num = num + igual * valor
        den = den + igual
    return np.asarray(num, float), np.asarray(den, float)


def main(proj):
    """Run this module's documented analysis using the provided experiment root."""
    modelos, versoes, juizes, casos, ranks, f1 = carregar(proj)
    o, a = versoes.index("O"), versoes.index("AO")
    patologia = np.array([c["patologia"] for c in casos])
    rng = np.random.default_rng(SEMENTE)
    pesos = np.zeros((B, len(casos)))
    for p in np.unique(patologia):
        g = np.flatnonzero(patologia == p)
        pesos[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)

    dentro = list(combinations(range(3), 2))
    entre = list(product(range(3), repeat=2))
    linhas = []
    for j, juiz in enumerate(juizes):
        for m, modelo in enumerate(modelos):
            hit = ranks[m, :, :, :, j] <= 5
            # confere a contagem original (mesma semente nos dois formatos, limiar 0,05)
            if modelo.startswith("Qwen") and juiz == "olmo_hddx":
                igual = hit[o] == hit[a]
                assert (igual.sum(), (igual & (np.abs(f1[m, a] - f1[m, o]) >= .05)).sum()) == (1975, 762)
            for limiar in (*LIMIARES, None):
                estim, boot, n = [], [], []
                for x, y, pares in ((o, o, dentro), (a, a, dentro), (o, a, entre)):
                    num, den = contar(hit[x], hit[y], f1[m, x], f1[m, y], pares, limiar)
                    estim.append(num.sum() / den.sum())
                    boot.append((pesos @ num) / (pesos @ den))
                    n.append(int(den.sum()))
                escala = 1 if limiar is None else 100
                valores = {
                    "repeticao": ((estim[0] + estim[1]) / 2, (boot[0] + boot[1]) / 2),
                    "formato": (estim[2], boot[2]),
                }
                valores["excesso"] = (valores["formato"][0] - valores["repeticao"][0],
                                      valores["formato"][1] - valores["repeticao"][1])
                linha = dict(modelo=modelo, juiz=juiz,
                             medida="media_abs_delta_f1" if limiar is None else "pct_abs_delta_f1_ge",
                             limiar="" if limiar is None else limiar,
                             repeticao_perguntas=escala * estim[0], repeticao_achados=escala * estim[1],
                             pares_rep_perguntas=n[0], pares_rep_achados=n[1], pares_formato=n[2])
                for nome, (e, bs) in valores.items():
                    lo, hi = np.quantile(bs, (.025, .975))
                    linha.update({nome: escala * e, nome + "_inf": escala * lo, nome + "_sup": escala * hi})
                linhas.append(linha)
    salvar(DIR / "top5_f1_controle.csv", linhas)
    figura([r for r in linhas if r["juiz"] == "olmo_hddx" and r["limiar"] == 0.05], modelos)
    for r in linhas:
        if r["limiar"] in (0.05, ""):
            print(r["juiz"], r["modelo"], r["limiar"] or "media", *(
                f"{k}={r[k]:.3f} [{r[k+'_inf']:.3f}; {r[k+'_sup']:.3f}]"
                for k in ("repeticao", "formato", "excesso")))
        else:
            print(r["juiz"], r["modelo"], r["limiar"],
                  f"excesso={r['excesso']:.2f} [{r['excesso_inf']:.2f}; {r['excesso_sup']:.2f}]")


def figura(linhas, modelos):
    """Draw the reported estimates with their corresponding uncertainty intervals."""
    AZUL, LARANJA, TINTA, MUDO = "#2a78d6", "#eb6834", "#1a1a19", "#6b6a65"
    plt.rcParams.update({"font.size": 10, "text.color": TINTA, "axes.labelcolor": TINTA,
                         "xtick.color": MUDO, "ytick.color": TINTA, "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True,
                                 width_ratios=(1.6, 1), layout="constrained")
    y = np.arange(len(modelos))
    virgula = lambda v: f"{v:.1f}".replace(".", ",")
    for i, r in enumerate(linhas):
        ax.plot([r["repeticao"], r["formato"]], [i, i], color="#c9c8c2", lw=2, zorder=1)
        for chave, cor, marca, nome, dy in (
                ("repeticao", AZUL, "o", "Repetir o mesmo prompt (só muda a semente)", 14),
                ("formato", LARANJA, "D", "Trocar perguntas por lista de achados", -14)):
            v = r[chave]
            ax.errorbar(v, i, xerr=[[v - r[chave + "_inf"]], [r[chave + "_sup"] - v]], fmt=marca,
                        ms=8, color=cor, mec="white", mew=1, elinewidth=1.5, zorder=3,
                        label=nome if i == 0 else None)
            ax.annotate(virgula(v) + "%", (v, i), xytext=(0, dy), textcoords="offset points",
                        ha="center", va="center", fontsize=8.5)
        e = r["excesso"]
        bx.errorbar(e, i, xerr=[[e - r["excesso_inf"]], [r["excesso_sup"] - e]], fmt="s", ms=8,
                    color=TINTA, mec="white", mew=1, elinewidth=1.5)
        bx.annotate(("+" if e > 0 else "") + virgula(e), (e, i), xytext=(0, 14), textcoords="offset points",
                    ha="center", va="center", fontsize=8.5)
    ax.set(title="A. Pares com o mesmo Top-5 em que o F1 muda ≥ 0,05", yticks=y,
           yticklabels=modelos, xlabel="% dos pares", ylim=(len(modelos) - .5, -.6))
    ax.set_xlim(left=0, right=max(max(r["formato_sup"], r["repeticao_sup"]) for r in linhas) + 5)
    bx.set(title="B. Excesso atribuível ao formato (laranja − azul)",
           xlabel="pontos percentuais")
    bx.set_xlim(min(0, min(r["excesso_inf"] for r in linhas)) - 2,
                max(r["excesso_sup"] for r in linhas) + 2)
    bx.axvline(0, color=MUDO, lw=1)
    for eixo in (ax, bx):
        eixo.title.set_fontsize(10.5)
        eixo.spines[["top", "right", "left"]].set_visible(False)
        eixo.tick_params(axis="y", length=0)
        eixo.grid(axis="x", color="#e6e5e0", lw=.8)
        eixo.set_axisbelow(True)
    fig.legend(loc="upper center", bbox_to_anchor=(.5, 0), ncols=2, frameon=False)
    fig.suptitle("Mesmo veredito Top-5: o F1 muda bem mais ao trocar o formato do que ao repetir", fontsize=13)
    fig.text(.5, -.1, "Juiz Olmo · F1 hierárquico (CIDs atribuídos pelo Olmo) · barras: IC 95% marginal, "
                  "bootstrap de pacientes por patologia", fontsize=8, color=MUDO, ha="center", va="top")
    fig.savefig(DIR / "top5_f1_controle.pdf", bbox_inches="tight")
    fig.savefig(DIR / "top5_f1_controle.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
