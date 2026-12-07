"""Gera as três figuras da rodada. Uso: python -B gerar.py /caminho/poc2."""
import csv
import sys
from itertools import combinations, permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
sys.path.insert(0, str(BASE / "perfis"))
from analisar import carregar

BLUE, ORANGE, DARK = "#136682", "#b34c23", "#223039"


def read(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=170)
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.18)


def number(x, signed=False):
    return format(x, "+.1f" if signed else ".1f").replace(".", ",").replace("-", "−")


def rq1():
    """Visualize correctness gains and losses after terminology or format changes."""
    rows = read(BASE / "transicoes.csv")
    fig, axs = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10.5, 4.2), layout="constrained")
    for ax, version, title in zip(axs, ("M", "AO"), (
        "Troca de vocabulário nas perguntas\nTermos originais → termos médicos",
        "Troca de formato, com os termos originais\nPerguntas → lista de achados",
    )):
        selected = [r for r in rows if r["base"] == "O" and r["versao"] == version]
        y = np.arange(len(selected))
        denominator = np.array([sum(int(r[f"acerto_{p}"]) for p in ("00","01","10","11"))
                                for r in selected])
        assert (denominator == 2190).all()
        w = np.array([int(r["acerto_01"]) for r in selected]) * 100 / denominator
        l = np.array([int(r["acerto_10"]) for r in selected]) * 100 / denominator
        ax.barh(y, -l, height=.59, color=ORANGE, label="Acerto virou erro")
        ax.barh(y, w, height=.59, color=BLUE, label="Erro virou acerto")
        ax.scatter(w-l, y, color=DARK, marker="D", s=30, edgecolors="white", linewidths=.7,
                   zorder=3, label="Saldo em p.p.")
        for i, (loss, win) in enumerate(zip(l, w)):
            ax.text(-loss-.3, i, number(loss), ha="right", va="center", fontsize=8)
            ax.text(win+.3, i, number(win), ha="left", va="center", fontsize=8)
        ax.axvline(0, color=DARK, lw=.8)
        ax.set(title=title, yticks=y, yticklabels=[r["modelo"] for r in selected], xlim=(-16, 19),
               xticks=[-15,-10,-5,0,5,10,15], xticklabels=["15","10","5","0","5","10","15"])
        style(ax)
    axs[0].invert_yaxis()
    fig.suptitle("RQ1 · O que muda no acerto quando o mesmo caso é apresentado de outra forma?", fontsize=13)
    fig.supxlabel("Percentual de 2.190 pares por modelo · mesmo paciente e mesma semente · Olmo com H-DDx", fontsize=9)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.02,-.14), ncols=3, frameon=False, fontsize=9)
    save(fig, "rq1_ganhos_e_perdas")


def rq2():
    """Plot evaluator-specific format effects and paired contrasts between evaluators."""
    rows = read(BASE / "validade/regras.csv")
    all_rows = {(r["modelo"],r["regra"]): r for r in rows if r["versao"]=="AO"}
    models = list(dict.fromkeys(m for m, _ in all_rows))
    protocols = ("olmo_hddx","olmo_criterio","mistral_hddx","mistral_criterio")
    deltas = np.array([[float(all_rows[m,p]["delta_pp"]) for p in protocols] for m in models])
    contrasts = {(r["modelo"],r["medida"]):r for r in read(BASE/"robustez/contrastes.csv")}
    keys = ("mudanca_juiz_no_efeito_formato","mudanca_criterio_no_efeito_formato_olmo",
            "mudanca_criterio_no_efeito_formato_mistral")
    fig,(a,b) = plt.subplots(1,2,sharey=True,figsize=(11.6,4.6), layout="constrained",
                             gridspec_kw={"width_ratios":[1,1.2]})
    a.imshow(deltas, vmin=-8, vmax=8, cmap="RdBu", aspect="auto", interpolation="nearest")
    for i,j in np.ndindex(deltas.shape):
        x = deltas[i,j]
        label = f"{x:+.2f}".replace(".", ",") if 0 < abs(x) < .1 else number(x,True)
        a.text(j,i,label,ha="center",va="center",
               color="white" if abs(deltas[i,j])>=4.8 else DARK)
    a.set(xticks=np.arange(4), xticklabels=["Olmo\nH-DDx","Olmo\nExplícito","Mistral\nH-DDx","Mistral\nExplícito"],
          yticks=np.arange(len(models)),yticklabels=models,
          title="A. Efeito de trocar perguntas por achados (p.p.)")
    a.tick_params(length=0)
    a.spines[:].set_visible(False)
    for i, model in enumerate(models):
        for j,(k,color,label) in enumerate(zip(keys,(DARK,BLUE,ORANGE),(
            "Olmo → Mistral com H-DDx", "H-DDx → explícito · Olmo","H-DDx → explícito · Mistral",
        ))):
            v = contrasts[model,k]
            x,lo,hi=[float(v[c]) for c in ("estimativa_pp","simult95_inf","simult95_sup")]
            if j:
                assert np.isclose(x, deltas[i, 2*(j-1)+1] - deltas[i, 2*(j-1)])
            else:
                assert np.isclose(x,deltas[i,2]-deltas[i,0])
            b.errorbar(x,i+(j-1)*.22,xerr=[[x-lo],[hi-x]],fmt="o",color=color,
                       capsize=2,ms=4,label=label if i==0 else None)
    b.axvline(0,lw=.8,color="#666666")
    b.set(title="B. Quanto mudar a avaliação desloca esse efeito?",xlabel="Diferença entre efeitos (p.p.)")
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncols=2,fontsize=8.5,frameon=False)
    style(b)
    fig.suptitle("RQ2 · As mesmas respostas levam à mesma conclusão com outros avaliadores?", fontsize=13)
    fig.supxlabel("Mesmos 730 pacientes e respostas em cada comparação · painel B com IC95% simultâneo", fontsize=9)
    save(fig,"rq2_efeito_do_avaliador")


def rq3(proj):
    """Compute and plot hierarchical changes conditional on equal correctness verdicts."""
    models, versions, judges, cases, ranks, f1 = carregar(proj)
    o, a = (versions.index(x) for x in ("O", "AO"))
    rng = np.random.default_rng(2611)
    pathology = np.array([c["patologia"] for c in cases])
    within = list(combinations(range(3), 2))
    across = list(permutations(range(3), 2))
    rows = []
    for mi, model in enumerate(models):
        for ji, judge in enumerate(judges):
            hit = ranks[mi, :, :, :, ji] <= 5
            for correct in (True,False):
                masks, diffs = [], []
                for v,w,pairs in ((o,o,within),(a,a,within),(o,a,across)):
                    masks.append(np.column_stack([(hit[v,:,s]==correct) & (hit[w,:,t]==correct) for s,t in pairs]))
                    diffs.append(np.column_stack([abs(f1[mi,v,:,s]-f1[mi,w,:,t]) for s,t in pairs]))
                common = np.logical_and.reduce([m.any(axis=1) for m in masks])
                p = pathology[common]
                weights = np.zeros((10000,len(p)),dtype=np.float32)
                for px in np.unique(p):
                    ix = np.flatnonzero(p==px)
                    weights[:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(weights))
                for threshold in (.025,.05,.10):
                    vectors = [((d[common]>=threshold-1e-12)&m[common]).sum(axis=1)/m[common].sum(axis=1)
                               for d,m in zip(diffs,masks)]
                    repeat = (vectors[0]+vectors[1])/2
                    format_ = vectors[2]
                    delta = format_ - repeat
                    lo,hi = np.quantile(weights @ delta / len(p),(.025,.975))
                    rows.append(dict(modelo=model,juiz_top5=judge,veredito="acerto" if correct else "erro",
                                     limiar=threshold,pacientes=len(p),
                                     repeticao_pct=100*repeat.mean(),formato_pct=100*format_.mean(),
                                     diferenca_pp=100*delta.mean(),ic95_inf=100*lo,ic95_sup=100*hi,
                                     pares_repeticao_perguntas=int(masks[0][common].sum()),
                                     pares_repeticao_achados=int(masks[1][common].sum()),
                                     pares_entre_formatos=int(masks[2][common].sum())))
    with (OUT/"rq3_f1_por_veredito.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig,axs = plt.subplots(1,2,sharex=True,figsize=(10.8,4.2),layout="constrained")
    for ax,status,title in zip(axs,("acerto","erro"),("Acertou nas duas respostas","Errou nas duas respostas")):
        chosen=[r for r in rows if r["juiz_top5"]=="olmo_hddx" and r["veredito"]==status and r["limiar"]==.05]
        y=np.arange(len(chosen))
        for i,r in enumerate(chosen):
            rep,form = (r[k] for k in ("repeticao_pct","formato_pct"))
            ax.plot([rep,form],[i,i],color="#c7c8cb",lw=1.5)
            for value,color,marker,label,offset in (
                (rep,BLUE,"o","Repetir o mesmo formato",10),
                (form,ORANGE,"D","Comparar perguntas e achados",-10),
            ):
                ax.scatter(value,i,s=44,color=color,marker=marker,label=label if i==0 else None,zorder=3)
                ax.annotate(number(value)+"%",(value,i),xytext=(0,offset),textcoords="offset points",
                            va="center",ha="center",fontsize=8)
        ax.set(title=title, yticks=y, yticklabels=[f'{r["modelo"]} ({r["pacientes"]})' for r in chosen],
               ylim=(len(chosen)-.5,-.55),xlim=(-4,100))
        style(ax)
    axs[0].legend(loc="upper center",bbox_to_anchor=(1.03,-.13),frameon=False,ncols=2,fontsize=9)
    fig.suptitle("RQ3 · O diferencial muda mesmo quando o acerto Top-5 fica igual?", fontsize=13)
    fig.supxlabel("Mudança absoluta do F1 ≥ 0,05 · frequência média por paciente (%) · n de pacientes entre parênteses",fontsize=9)
    save(fig,"rq3_f1_por_veredito")


if __name__ == "__main__":
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42})
    rq1()
    rq2()
    rq3(Path(sys.argv[1]).resolve())
