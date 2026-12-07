"""Figuras da análise exploratória de gravidade."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

P = Path(__file__).resolve().parent


def read(name):
    with (P / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def grave_juizes():
    """Plot severity-specific effects across the four evaluator configurations."""
    rows = read("acerto_por_faixa.csv")
    med = {(r["grupo"], r["juiz"]):r for r in rows if r["modelo"] == "MedGemma-27B" and r["versao"] == "AO"}
    groups = [("1","Nível 1 · 57 pacientes"), ("2","Nível 2 · 153 pacientes"),
              ("3","Nível 3 · 226 pacientes"), ("4","Nível 4 · 211 pacientes"),
              ("5","Nível 5 · 83 pacientes")]
    judges = [("olmo_hddx","Olmo · H-DDx","#19728c","o"),
              ("mistral_hddx","Mistral · H-DDx","#cb6335","o"),
              ("olmo_criterio","Olmo · critério explícito","#19728c","s"),
              ("mistral_criterio","Mistral · critério explícito","#cb6335","s")]
    fig, ax = plt.subplots(figsize=(9,4.2),layout="constrained")
    for i,(group,label) in enumerate(groups):
        for j,(judge,name,color,marker) in enumerate(judges):
            r=med[group,judge]
            a,x,b = (float(r[k]) for k in ("ic95_inf","delta_pp","ic95_sup"))
            ax.errorbar(x,i+(j-1.5)*.16,xerr=[[x-a],[b-x]],fmt=marker,
                        color=color,capsize=2,markersize=4.8,lw=1,
                        label=name if i==0 else None)
    ax.axvline(0,color="#777777",lw=.8)
    ax.set_yticks(range(len(groups)),[label for _,label in groups])
    ax.invert_yaxis()
    ax.set_title("Efeito do formato no acerto do MedGemma")
    ax.set_xlabel("Achados − perguntas, em pontos percentuais · IC95% marginal")
    ax.legend(ncols=2,frameon=False,fontsize=8,loc="upper center", bbox_to_anchor=(.5,-.18))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="x",alpha=.17)
    fig.savefig(P / "efeito_gravidade_cinco_niveis.pdf")
    plt.close(fig)


def perdas():
    """Plot joint losses of reference correctness and emergency-labeled hypotheses."""
    rows = read("perda_correto_e_emergencia.csv")
    selected = [r for r in rows if r["modelo"]=="MedGemma-27B" and r["versao"]=="AO" and r["grupo"]=="1-2"]
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.7),sharey=True,layout="constrained")
    for ax,r in zip(axes,selected):
        values = [int(r["perda_correto_e_urgencia"]),
                  int(r["perda_correto"])-int(r["perda_correto_e_urgencia"]),
                  int(r["pares_avaliaveis"])-int(r["perda_correto"])]
        labels = ["Perdeu o correto e toda emergência",
                  "Perdeu o correto; manteve alguma emergência",
                  "Demais transições"]
        colors = ["#bd522f","#e9aa55","#d9dfe2"]
        bottom=0
        for v, label,color in zip(values,labels,colors):
            ax.bar("630 comparações",v,bottom=bottom,color=color,label=label,width=.55)
            if v >= 10:
                ax.text(0,bottom+v/2,str(v),ha="center",va="center",fontsize=10)
            bottom+=v
        ax.set_title("Urgência avaliada por "+r["juiz_urgencia"].title())
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Pares paciente–semente")
    fig.suptitle("Nos 210 casos graves, o que acontece ao trocar o formato?")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",frameon=False,
               ncols=1,fontsize=8)
    fig.savefig(P / "perdas_corretos_emergencia.pdf")
    plt.close(fig)


if __name__ == "__main__":
    grave_juizes()
    perdas()
