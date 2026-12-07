"""Generate manuscript figures from existing result tables; no model calls.
Run with the project's .venv-figuras/bin/python. Optional arguments: poc2 root,
measurement directory. Defaults reflect the current shared workspace.
"""
from pathlib import Path
import csv,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
(OUT / 'figuras').mkdir(exist_ok=True)
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else OUT.parent
MED=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT / 'analysis'
result=json.loads((ROOT/'data/rodada_v1/analise/resultados.json').read_text())
models=result['modelos']; short=['Gemma','MedGemma','Qwen','MediPhi','Phi-mini']
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
fig,ax=plt.subplots(figsize=(6.7,2.6),layout='constrained')
colors=['#176b91','#c65d22','#47946e','#92549c']
for j,(key,label) in enumerate([('olmo_hddx','Olmo / binary'),('mistral_hddx','Mistral / binary'),('olmo_criterio','Olmo / explicit'),('mistral_criterio','Mistral / explicit')]):
 a=result['facetas'][key]['acerto']; values=[100*(a[m]['AO']-a[m]['O']) for m in models]
 ax.scatter(values,np.arange(5)+(j-1.5)*.16,label=label,color=colors[j],s=24)
ax.axvline(0,color='0.5',lw=.8);ax.set_yticks(range(5),short);ax.invert_yaxis()
ax.set_xlabel('Format effect on Top-5 accuracy (percentage points)')
ax.legend(ncol=2,fontsize=8,loc='lower left');ax.set_ylim(5.4,-.5)
ax.spines[['top','right']].set_visible(False)
for ext in ['pdf','png']:fig.savefig(OUT/'figuras'/f'evaluator_effects.{ext}',dpi=200)
plt.close(fig)
rows=[r for r in csv.DictReader((MED/'perfis/top5_f1_controle.csv').open()) if r['juiz']=='olmo_hddx' and r['limiar']=='0.05']
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.7,2.6),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
for j,key in enumerate(['repeticao','formato']):
 v=np.array([float(r[key]) for r in rows]);lo=np.array([float(r[key+'_inf']) for r in rows]);hi=np.array([float(r[key+'_sup']) for r in rows]);y=np.arange(5)+(j-.5)*.17
 ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',ms=4,label=['Repeat input','Change format'][j],color=colors[j],capsize=2)
v=np.array([float(r['excesso']) for r in rows]);lo=np.array([float(r['excesso_inf']) for r in rows]);hi=np.array([float(r['excesso_sup']) for r in rows])
bx.errorbar(v,range(5),xerr=[v-lo,hi-v],fmt='o',color=colors[0],capsize=2,ms=4)
ax.set_yticks(range(5),short);bx.set_yticks(range(5),['']*5)
for a in (ax,bx):a.invert_yaxis();a.spines[['top','right']].set_visible(False)
ax.set_xlabel('Pairs with |ΔF1| ≥ 0.05 (%)');bx.set_xlabel('Excess over repetition (p.p.)');ax.legend(fontsize=8, loc='lower left', bbox_to_anchor=(0,1.01), ncol=2, borderaxespad=0)
for ext in ['pdf','png']:fig.savefig(OUT/'figuras'/f'hierarchical_control.{ext}',dpi=200)
plt.close(fig)
# Table values come directly from the primary analysis, not rounded scores.
a=result['facetas']['olmo_hddx'];p=a['contrastes']['primario'];s=a['contrastes']['secundario'];lines=[]
for m in models:
 t=p['Q2a_M_menos_O'].get(m,s[m].get('Q2a_M_menos_O'));f=p['Q2b_AO_menos_O'].get(m,s[m].get('Q2b_AO_menos_O'))
 def interval(d,k):return f"{100*d['media']:+.1f} [{100*d[k][0]:+.1f}, {100*d[k][1]:+.1f}]"
 eq=t.get('equivalente_holm',t['equivalente']);mark=r'\(\dagger\)' if m=='Phi-3.5-mini' else ''
 lines.append(f"{m}{mark} & {100*a['acerto'][m]['O']:.1f} & {interval(t,'ic90')} & {'Yes' if eq else 'No'} & {interval(f,'ic95')} \\")
(OUT/'tabela_primarios.tex').write_text('\n'.join(x.rstrip('\\')+r'\\' for x in lines)+'\n')

# Poster adaptations: keep the poster's estimands and translate labels.
from matplotlib.lines import Line2D
primary=result['facetas']['olmo_hddx']['contrastes']
fig,axs=plt.subplots(1,2,figsize=(6.7,2.5),sharey=True,layout='constrained')
for ax,key,ci,title in zip(axs,['Q2a_M_menos_O','Q2b_AO_menos_O'],['ic90','ic95'],['Original → medical terms','Original → findings list']):
 if ci=='ic90':ax.axvspan(-3,3,color='#e2eff5',zorder=0)
 for i,m in enumerate(models):
  d=primary['primario'][key].get(m,primary['secundario'][m].get(key));v=100*d['media'];lo,hi=np.array(d[ci])*100
  ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color=colors[0],mfc='white' if m=='Phi-3.5-mini' else colors[0],capsize=2,ms=4)
 ax.axvline(0,color='.55',lw=.7);ax.set_title(title,fontsize=10)
 ax.set_xlabel('Top-5 change (p.p.); '+('90%' if ci=='ic90' else '95%')+' CI')
 ax.spines[['top','right']].set_visible(False)
axs[0].set_yticks(range(5),short);axs[0].invert_yaxis()
fig.legend(handles=[Line2D([],[],color='#d1e5ef',lw=7,label='Equivalence margin ±3 p.p.'),Line2D([],[],marker='o',mfc='white',color=colors[0],ls='',label='Phi-mini: secondary')],loc='outside lower center',ncol=2,fontsize=8)
for ext in ['pdf','png']:fig.savefig(OUT/'figuras'/f'poster_primary.{ext}',dpi=200)
plt.close(fig)
protocols=['olmo_hddx','olmo_criterio','mistral_hddx','mistral_criterio']
values=np.array([[100*(result['facetas'][k]['acerto'][m]['AO']-result['facetas'][k]['acerto'][m]['O']) for k in protocols] for m in models])
contrasts={(r['modelo'],r['medida']):r for r in csv.DictReader((MED/'robustez/contrastes.csv').open())}
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.7,2.9),sharey=True,layout='constrained')
ax.imshow(values,vmin=-8,vmax=8,cmap='RdBu',aspect='auto')
for (i,j),v in np.ndenumerate(values):ax.text(j,i,f'{v:+.2f}' if 0<abs(v)<.1 else f'{v:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>4.8 else '#222222')
ax.set_yticks(range(5),short);ax.set_xticks(range(4),['Olmo\nbinary','Olmo\nexplicit','Mistral\nbinary','Mistral\nexplicit'],fontsize=8)
ax.set_title('A. Format effect (p.p.)',fontsize=10)
keys=['mudanca_juiz_no_efeito_formato','mudanca_criterio_no_efeito_formato_olmo','mudanca_criterio_no_efeito_formato_mistral']
for j,(key,label) in enumerate(zip(keys,['Olmo → Mistral (binary)','Binary → explicit (Olmo)','Binary → explicit (Mistral)'])):
 for i,m in enumerate(models):
  r=contrasts[m,key];v,lo,hi=[float(r[k]) for k in ['estimativa_pp','simult95_inf','simult95_sup']]
  bx.errorbar(v,i+(j-1)*.2,xerr=[[v-lo],[hi-v]],fmt='o',color=colors[j],ms=3,capsize=2,label=label if i==0 else None)
bx.axvline(0,color='.55',lw=.7);bx.set_xlabel('Change in format effect (p.p.)');bx.set_title('B. Evaluator contrasts',fontsize=10)
bx.legend(loc='upper center',bbox_to_anchor=(.5,-.25),fontsize=7,frameon=False)
for a in [ax,bx]:a.spines[['top','right']].set_visible(False)
for ext in ['pdf','png']:fig.savefig(OUT/'figuras'/f'poster_evaluators.{ext}',dpi=200)
plt.close(fig)
rows=list(csv.DictReader((MED/'figuras_artigo/rq3_f1_por_veredito.csv').open()))
fig,axs=plt.subplots(1,2,figsize=(6.7,2.8),layout='constrained',sharex=True)
for ax,status,title in zip(axs,['acerto','erro'],['Correct in both responses','Incorrect in both responses']):
 selected=[next(r for r in rows if r['modelo']==m and r['juiz_top5']=='olmo_hddx' and r['veredito']==status and r['limiar']=='0.05') for m in models]
 for i,r in enumerate(selected):
  rep,change=[float(r[k]) for k in ['repeticao_pct','formato_pct']]
  ax.plot([rep,change],[i,i],color='.75',lw=1)
  for v,col,marker,dy in [(rep,colors[0],'o',9),(change,colors[1],'D',-9)]:
   ax.scatter(v,i,color=col,marker=marker,s=18);ax.annotate(f'{v:.1f}%',(v,i),xytext=(0,dy),textcoords='offset points',ha='center',va='center',fontsize=6.5)
 ax.set_yticks(range(5),[f'{s} ({r["pacientes"]})' for s,r in zip(short,selected)],fontsize=8)
 ax.set_ylim(4.6,-.6);ax.set_xlim(0,100);ax.set_title(title,fontsize=9);ax.set_xlabel('Patients with |ΔF1| ≥ 0.05 (%)',fontsize=8);ax.spines[['top','right']].set_visible(False)
fig.legend(handles=[Line2D([],[],color=colors[0],marker='o',ls='',label='Repeat format'),Line2D([],[],color=colors[1],marker='D',ls='',label='Compare formats')],loc='outside lower center',ncol=2,fontsize=8)
for ext in ['pdf','png']:fig.savefig(OUT/'figuras'/f'poster_hierarchical_status.{ext}',dpi=200)
plt.close(fig)
