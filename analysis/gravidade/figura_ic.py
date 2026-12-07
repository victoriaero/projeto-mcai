"""Intervalos exploratórios do efeito de formato no MedGemma, por juiz e gravidade."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

p=Path(__file__).resolve().parent
with (p/'auditoria_ic.csv').open() as f:
    dados={(r['medida'],r['avaliador']):r for r in csv.DictReader(f)
           if r['modelo']=='MedGemma-27B' and r['versao']=='AO'}
fig, axs=plt.subplots(1,3,sharey=True,figsize=(10,3.35),layout='constrained')
juizes=['olmo_hddx','mistral_hddx','olmo_criterio','mistral_criterio']
for ax,grupo,titulo in zip(axs,['acerto_nivel_1','acerto_nivel_2','acerto_grave_1_2'],['Nível 1 · 57 casos','Nível 2 · 153 casos','Níveis 1 e 2 · 210 casos']):
    ax.axvline(0,color='0.6',lw=1)
    for i,j in enumerate(juizes):
        r=dados[grupo,j]
        cor='#0b6378' if j.startswith('olmo') else '#a1501d'
        ax.plot([float(r['boot_inf']),float(r['boot_sup'])],[i,i],color=cor,lw=1.8)
        ax.plot(float(r['delta_pp']),i,'o',color=cor,ms=6)
    ax.set(yticks=range(4),yticklabels=['Olmo · H-DDx','Mistral · H-DDx','Olmo · critério explícito','Mistral · critério explícito'],title=titulo,xlim=(-32,22),xticks=[-30,-15,0,15])
    ax.spines[['right','top','left']].set_visible(False)
axs[0].invert_yaxis()
fig.suptitle('MedGemma: mudança no acerto Top-5 ao passar de perguntas para achados')
fig.supxlabel('Diferença em pontos percentuais. ICs marginais de 95%, bootstrap por paciente dentro da patologia.',fontsize=10)
fig.savefig(p/'ic_medgemma.pdf')
