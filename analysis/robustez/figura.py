"""Gera a figura a partir das tabelas de robustez."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
with (p/'contrastes.csv').open() as f:
    res = {(r['modelo'],r['medida']): r for r in csv.DictReader(f)}
modelos = ['Gemma-3-27B','MedGemma-27B','Qwen3.6-27B','MediPhi','Phi-3.5-mini']
fig, axs = plt.subplots(1,2, figsize=(10,3.8),layout='constrained')
for ax,key,titulo in zip(axs,['mudanca_conjunto_formato_menos_registro_categoria','troca_textual_medica_menos_parafrase_leiga'],
                         ['Mudança de categorias CID\nFormato menos vocabulário','Mudança textual da lista\nTermo médico menos paráfrase leiga']):
    ax.axvline(0,color='#444444',linewidth=.8)
    labels = []
    for i,m in enumerate(modelos):
        r = res[m,key]
        est, lo, hi = [float(r[k]) for k in ('estimativa_pp','simult95_inf','simult95_sup')]
        ax.plot([lo,hi],[i,i],color='#16576b',lw=1.7)
        ax.plot(est,i,'o',color='#16576b',ms=6)
        labels.append(f'{m} ({r["casos"]})')
    ax.set(yticks=range(len(modelos)),yticklabels=labels,xlabel='Diferença de frequência (p.p.)',title=titulo)
    ax.invert_yaxis()
    ax.spines[['right','top','left']].set_visible(False)
    ax.grid(axis='x',alpha=.15)
fig.suptitle('Sensibilidade das listas ao formato e à escolha das palavras',fontsize=14)
fig.supxlabel('Pontos = estimativas pareadas por paciente. Barras = intervalos simultâneos de 95%. Entre parênteses, pacientes avaliáveis.',fontsize=9)
fig.savefig(p/'sensibilidade.pdf')
