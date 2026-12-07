"""Auditoria independente: python3 auditar_ic.py /caminho/poc2."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom, t

PASTA = Path(__file__).resolve().parent
PROJ = Path(sys.argv[1])
ROD = PROJ / 'data/rodada_v1'


def linhas(p):
    with p.open(encoding='utf-8') as entrada:
        for l in entrada:
            yield json.loads(l)


def csvs(p):
    with p.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def salvar(nome, rows):
    with (PASTA/nome).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def holm(ps):
    ps=np.array(ps,float)
    ordem=np.argsort(ps)
    ret=np.empty_like(ps)
    ret[ordem]=np.minimum(1,np.maximum.accumulate(ps[ordem]*np.arange(len(ps),0,-1)))
    return ret


def troca_pareada(x):
    # Sinal comum às três sementes do paciente. Sob intercambiabilidade,
    # cada magnitude k/3 gera uma binomial para o número de sinais positivos.
    """Calculate the exact clustered sign-flip sensitivity distribution for paired accuracy."""
    z=np.rint(3*x).astype(int)
    assert np.allclose(z/3,x)
    dist=np.array([1.])
    for k in (1,2,3):
        n=np.sum(abs(z)==k)
        if n:
            probs=np.zeros(k*n+1)
            probs[::k]=binom.pmf(np.arange(n+1),n,.5)
            dist=np.convolve(dist,probs)
    desvios=np.abs(2*np.arange(len(dist))-(len(dist)-1))
    return min(1.,dist[desvios>=abs(z.sum())].sum())


def media_valida(a):
    n=np.isfinite(a).sum(axis=1)
    return np.divide(np.nansum(a,axis=1),n,out=np.full(len(n),np.nan),where=n>0)


corpus=list(linhas(PROJ/'data/corpus/corpus_v1_achados.jsonl'))
ids=[r['case_id'] for r in corpus]
indices={c:i for i,c in enumerate(ids)}
pat=np.array([r['patologia'] for r in corpus])
cond=json.loads((PROJ/'data/raw/ddxplus/release_conditions.json').read_text())
sev=np.array([cond[p]['severity'] for p in pat])
modelos=json.loads((ROD/'analise/resultados.json').read_text())['modelos']
versoes=['O','M','AO']
nomes=['olmo_hddx','mistral_hddx','olmo_criterio','mistral_criterio']
juizes={}
for nome in nomes:
    juizes[nome]={}
    for r in linhas(ROD/f'juiz/cache_{nome}.jsonl'):
        assert r['parser']=='v2'
        juizes[nome][r['dx'],r['label']]=r['veredito']=='y'
urg={j:{r['dx']:r['classe'] for r in linhas(PROJ/f'data/poc2/gravidade/cache_{j}.jsonl')} for j in ('olmo','mistral')}
cid={r['texto']:r['codigo'] for r in linhas(ROD/'hdf1/mapeamento_olmo.jsonl')}
fp=PASTA/'2017_icd10_hesr.csv'
assert hashlib.sha256(fp.read_bytes()).hexdigest()=='2bcc8e9a58d6d9336844b1f4214bade57f0b5da291dcece1529d6bc1c1b5fa88'
nyu={}
for r in csvs(fp):
    v=[float(r[k]) for k in ('edcnnpa','edcnpa','epct','noner')]
    if abs(sum(v)-1)<1e-5: nyu[r['dx']]=v[0]+v[1]
outras=['emergencia_olmo','emergencia_mistral','top1_emergencia_olmo','top1_emergencia_mistral','peso_NYU_top1','presenca_NYU_ge_05_top5','algum_CID_alto_entrou','algum_CID_alto_saiu']
mat={k:np.full((len(modelos),3,len(ids),3),np.nan) for k in nomes+outras[:6]}
sets={}
visto=set()
for fn in ('A','B'):
    for r in linhas(ROD/f'respostas_{fn}.jsonl'):
        if r['versao'] not in versoes: continue
        chave=(modelos.index(r['nome']),versoes.index(r['versao']),indices[r['case_id']],r['rep']-1)
        assert chave not in visto
        visto.add(chave)
        ds=[d.strip() for d in (r['diagnosticos'] or [])[:5]]
        g=pat[chave[2]]
        for j in nomes: mat[j][chave]=any(juizes[j][d,g] for d in ds)
        for j,cls in urg.items():
            seq=[cls.get(d) for d in ds]
            for lab,tam in [('emergencia_',5),('top1_emergencia_',1)]:
                xs=seq[:tam]
                if 'emergency' in xs: mat[lab+j][chave]=1
                elif len(xs)==tam and all(x in ('urgent','nonurgent') for x in xs): mat[lab+j][chave]=0
        cs=[(cid.get(d) or '').upper().replace('.','') for d in ds]
        vals=[nyu.get(c,np.nan) for c in cs]
        altos={c for c,v in zip(cs,vals) if v>=.5}
        completo=len(vals)==5 and np.isfinite(vals).all()
        sets[chave]=altos if completo else None
        if ds: mat['peso_NYU_top1'][chave]=vals[0]
        if altos or completo: mat['presenca_NYU_ge_05_top5'][chave]=bool(altos)
assert len(visto)==32850

# Bootstrap independente do original, mesma unidade e mesmas cotas, nova semente.
rng=np.random.default_rng(711)
B=20000
W=np.zeros((B,len(ids)),dtype=np.float32)
for p in np.unique(pat):
    ix=np.flatnonzero(pat==p)
    W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),B)
anterior={(r['modelo'],r['versao'],r['medida']):r for r in csvs(PASTA/'contrastes.csv')}
inter_ant={(r['modelo'],r['versao']):r for r in csvs(PASTA/'interacoes.csv')}
rows=[]; memo={}; observados=set()
familias={'acerto':'acerto por gravidade','interacao':'interações de gravidade','urg':'urgência das hipóteses','nyu':'NYU exploratório'}


def resumo(m,v,j,medida,delta,mascara,fam,refer=None,par=False):
    """Summarize paired outcomes across model, case, variant and generation seed."""
    valid=np.isfinite(delta)&mascara
    n=valid.sum()
    a=delta[valid]
    ponto=a.mean() if n else np.nan
    w=W[:,valid]
    count=w.sum(axis=1)
    boot=np.full(B,np.nan)
    if n:
        np.divide(w@a.astype(np.float32),count,out=boot,where=count>0)
    if refer is not None:
        observados.add((m,v,medida))
        assert n==int(refer['casos_pareados'])
        assert (not n and not refer['delta_pp']) or abs(100*ponto-float(refer['delta_pp']))<1e-7
    return registrar(m,v,j,medida,fam,ponto,boot,a,np.array([]),pat[valid],par,refer)


def registrar(m,v,j,met,fam,est,boot,a,b,pats,par,refer=None):
    """Record one effect with bootstrap, parametric and multiplicity-adjusted statistics."""
    n=len(a); n2=len(b)
    qs=np.nanquantile(boot,[.025,.975]) if np.isfinite(boot).any() else np.array([np.nan,np.nan])
    va=np.var(a,ddof=1)/n if n>1 else np.nan
    vb=np.var(b,ddof=1)/n2 if n2 else 0
    se=np.sqrt(va+vb)
    p=lo=hi=np.nan
    if np.isfinite(se) and se>1e-12:
        df=(va+vb)**2/(va**2/(n-1)+(vb**2/(n2-1) if n2 else 0))
        p=2*t.sf(abs(est/se),df)
        lo,hi=est+np.array([-1,1])*t.ppf(.975,df)*se
    # Intervalos de sensibilidade ao remover cada patologia representada.
    jack=[]
    for doenca in np.unique(pats):
        keep=pats!=doenca
        if n2:
            aa=a[keep[:n]]; bb=b[keep[n:]]
            if len(aa) and len(bb): jack.append(aa.mean()-bb.mean())
        elif keep.any(): jack.append(a[keep].mean())
    rows.append(dict(modelo=m,versao=v,avaliador=j,medida=met,familia=fam,n=n,n_comparador=n2,
        delta_pp=100*est,boot_inf=100*qs[0],boot_sup=100*qs[1],t_inf=100*lo,t_sup=100*hi,
        se_pp=100*se,p_t=p,p_troca=troca_pareada(a) if par else np.nan,
        pacientes_delta_positivo=int(sum(a>0)) if par else '',pacientes_delta_negativo=int(sum(a<0)) if par else '',
        sem_uma_patologia_min=100*min(jack) if jack else np.nan,sem_uma_patologia_max=100*max(jack) if jack else np.nan,
        ic_anterior_inf=refer.get('ic95_inf','') if refer else '',ic_anterior_sup=refer.get('ic95_sup','') if refer else ''))
    return a,boot


for mi,m in enumerate(modelos):
    for vi,v in enumerate(versoes[1:],1):
        groups={'acerto_grave_1_2':sev<=2,'acerto_niveis_3_5':sev>=3,'acerto_nivel_1':sev==1,'acerto_nivel_2':sev==2}
        for j in nomes:
            d=(mat[j][mi,vi]-mat[j][mi,0]).mean(axis=1)
            for met,mask in groups.items():
                ref=anterior[m,v,met] if j=='olmo_hddx' else None
                memo[met]=resumo(m,v,j,met,d,mask,'acerto',ref,True)
            for met,k1,k2 in [('graves_menos_demais','acerto_grave_1_2','acerto_niveis_3_5'),('nivel1_menos_nivel2','acerto_nivel_1','acerto_nivel_2')]:
                a,ba=memo[k1];b,bb=memo[k2]; est=a.mean()-b.mean()
                ref=inter_ant[m,v] if met=='graves_menos_demais' and j=='olmo_hddx' else None
                if ref: assert abs(100*est-float(ref['efeito_graves_menos_demais_pp']))<1e-7
                registrar(m,v,j,met,'interacao',est,ba-bb,a,b,np.r_[pat[groups[k1]],pat[groups[k2]]],False,ref)
        for met in outras:
            if met in mat:
                d=media_valida(mat[met][mi,vi]-mat[met][mi,0])
            else:
                dif=np.full((len(ids),3),np.nan)
                for i,s in np.ndindex(dif.shape):
                    a,b=sets[mi,0,i,s],sets[mi,vi,i,s]
                    if a is not None and b is not None: dif[i,s]=bool(b-a if met.endswith('entrou') else a-b)
                d=media_valida(dif)
            resumo(m,v,'cache',met,d,np.ones(len(ids),bool),'nyu' if 'NYU' in met or 'CID' in met else 'urg',anterior[m,v,met])
assert len(observados)==len(anterior)==120
# NYU: cobertura seletiva, pares escassos e frequências unidirecionais. Só descrição.
testes=[r for r in rows if r['familia']!='nyu']
assert len(testes)==280
for r in rows:
    r['holm_global']=r['holm_familia']=r['holm_troca_acerto']=np.nan
for grupo,campo in [(testes,'holm_global')]+[([r for r in testes if r['familia']==f],'holm_familia') for f in ('acerto','interacao','urg')]:
    for r,pa in zip(grupo,holm([r['p_t'] if np.isfinite(r['p_t']) else 1 for r in grupo])):
        r[campo]=pa
sinais=[r for r in testes if r['familia']=='acerto']
for r,pa in zip(sinais,holm([r['p_troca'] for r in sinais])):r['holm_troca_acerto']=pa
salvar('auditoria_ic.csv',rows)

# Decomposição da inversão de sinal, nos mesmos pacientes de nível 1.
mi=modelos.index("MedGemma-27B")
vi=versoes.index("AO")
decomp=[]
for doenca in np.unique(pat[sev==1]):
    ix=pat==doenca
    r={"patologia":doenca,"casos":int(ix.sum())}
    for j in nomes:
        dif=(mat[j][mi,vi]-mat[j][mi,0])[ix]
        r["entradas_"+j]=int((dif==1).sum())
        r["saidas_"+j]=int((dif==-1).sum())
        r["delta_pp_"+j]=100*dif.mean()
    decomp.append(r)
salvar("medgemma_nivel1_por_patologia.csv",decomp)

# Checagem com inferência t pareada das duas famílias originais da rodada.
primarios=[]
for col,rot in [(1,'equivalencia_registro'),(2,'efeito_formato')]:
    fam=[]
    for i,m in enumerate(modelos):
        if m=='Phi-3.5-mini': continue
        d=(mat['olmo_hddx'][i,col]-mat['olmo_hddx'][i,0]).mean(axis=1)
        df=len(d)-1; se=d.std(ddof=1)/np.sqrt(len(d)); media=d.mean()
        if col==1:
            p=max(t.sf((media+.03)/se,df),t.cdf((media-.03)/se,df)); conf=.90
        else:
            p=2*t.sf(abs(media/se),df); conf=.95
        radius=t.ppf((1+conf)/2,df)*se
        fam.append(dict(modelo=m,teste=rot,delta_pp=100*media,n=len(d),confianca=conf,
                        inf_pp=100*(media-radius),sup_pp=100*(media+radius),p=p))
    for r,aj in zip(fam,holm([r['p'] for r in fam])):r['holm_familia_original']=aj
    primarios.extend(fam)
salvar('auditoria_testes_primarios.csv',primarios)
