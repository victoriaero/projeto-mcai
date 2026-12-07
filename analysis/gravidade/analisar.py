"""Análise exploratória da gravidade de referência e do peso de urgência NYU por CID."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PROJ = Path(sys.argv[1])
sys.path.insert(0, str(PROJ/'scripts'))
from julgar import ler_vereditos


def linhas(path):
    with path.open() as f:
        for l in f:
            yield json.loads(l)


def salvar(nome, dados):
    with (OUT/nome).open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dados[0]))
        w.writeheader()
        w.writerows(dados)


def pesos():
    """Read and validate the exact NYU code weights used for the urgency proxy."""
    arquivo = OUT/'2017_icd10_hesr.csv'
    assert hashlib.sha256(arquivo.read_bytes()).hexdigest() == '2bcc8e9a58d6d9336844b1f4214bade57f0b5da291dcece1529d6bc1c1b5fa88'
    p = {}
    with arquivo.open() as f:
        for r in csv.DictReader(f):
            ws = [float(r[k]) for k in ('edcnnpa','edcnpa','epct','noner')]
            if np.isclose(sum(ws),1):
                p[r['dx']] = sum(ws[:2])
    assert len(p)==12930
    return p


cond = json.loads((PROJ/'data/raw/ddxplus/release_conditions.json').read_text())
casos = {r['case_id']:r['patologia'] for r in linhas(PROJ/'data/corpus/corpus_v1_achados.jsonl')}
rod = PROJ/'data/rodada_v1'
mapa = {r['texto']:r['codigo'] for r in linhas(rod/'hdf1/mapeamento_olmo.jsonl')}
w = pesos()
ver = ler_vereditos(rod/'juiz/cache_olmo_hddx.jsonl','olmo-3.1:32b-instruct')
urgencia = {j:{r["dx"]:r["classe"] for r in linhas(PROJ/f"data/poc2/gravidade/cache_{j}.jsonl")} for j in ("olmo","mistral")}
dados = {}
for nome in ('A','B'):
    for r in linhas(rod/f'respostas_{nome}.jsonl'):
        if r['versao'] not in ('O','AO','M'):
            continue
        k = r['nome'],r['case_id'],r['versao'],r['rep']
        assert k not in dados
        dx = [d.strip() for d in (r['diagnosticos'] or [])[:5]]
        hit = any(ver[d,casos[r['case_id']]]=='y' for d in dx)
        cod = [(mapa.get(d) or '').upper().replace('.','') for d in dx]
        ws = [w.get(c,np.nan) for c in cod]
        comp = len(ws)==5 and np.isfinite(ws).all()
        alto = {c for c,x in zip(cod,ws) if x>=0.5}
        dados[k] = (float(hit), ws[0] if ws else np.nan, 1. if alto else (0. if comp else np.nan),
                    alto if comp else None, [urgencia["olmo"].get(d) for d in dx], [urgencia["mistral"].get(d) for d in dx])
modelos = sorted({k[0] for k in dados})
assert len(casos)==730 and len(dados)==5*730*3*3
estat, fluxo, interacoes = [], [], []
por_grupo = {}
ordem = list(casos)
rng = np.random.default_rng(20261125)
# Pesos de bootstrap comuns por caso, preservando as cotas por patologia.
pesos_boot = np.zeros((10000,len(ordem)))
for doenca in sorted(set(casos.values())):
    idx = [i for i,c in enumerate(ordem) if casos[c]==doenca]
    n = len(idx)
    pesos_boot[:,idx] = rng.multinomial(n,[1/n]*n,size=10000)


def estimar(modelo, versao, metrica, pacientes, pares, binaria=False):
    """Estimate paired means and uncertainty using the eligible patients for an outcome."""
    den = sum(map(len,pares))
    z = [(np.mean(a,axis=0) if a else [np.nan,np.nan]) for a in pares]
    a,b = np.array(z).T
    mask = np.isfinite(a)
    if not mask.any():
        estat.append(dict(modelo=modelo,versao=versao,medida=metrica,casos_total=len(pacientes),casos_pareados=0,
                          pares=0,total_pares=len(pacientes)*3,O=None,alterada=None,delta_pp=None,ic95_inf=None,ic95_sup=None))
        return
    ix = [idx_por_caso[c] for c in pacientes]
    dif = b-a
    mult = pesos_boot[:,np.array(ix)[mask]]
    tot = mult.sum(axis=1)
    boot = (mult@dif[mask])[tot>0]/tot[tot>0]
    lo,hi = 100*np.quantile(boot,[.025,.975])
    if metrica in ("acerto_grave_1_2","acerto_niveis_3_5"):
        por_grupo[modelo,versao,metrica] = np.nanmean(dif),boot
    estat.append(dict(modelo=modelo,versao=versao,medida=metrica,casos_total=len(pacientes),casos_pareados=int(mask.sum()),
                      pares=den,total_pares=len(pacientes)*3,O=100*np.nanmean(a),alterada=100*np.nanmean(b),
                      delta_pp=100*np.nanmean(dif),ic95_inf=lo,ic95_sup=hi))
    if binaria:
        flat = [p for ps in pares for p in ps]
        fluxo.append(dict(modelo=modelo,versao=versao,medida=metrica,pares=den,
                          entrou=sum(x==0 and y==1 for x,y in flat),saiu=sum(x==1 and y==0 for x,y in flat)))


idx_por_caso = {c:i for i,c in enumerate(ordem)}
for m in modelos:
    for v in ('M','AO'):
        for medida,idx in [('acerto_grave_1_2',0),('acerto_niveis_3_5',0),('acerto_nivel_1',0),
                           ('peso_NYU_top1',1),('presenca_NYU_ge_05_top5',2),('algum_CID_alto_entrou',3),
                           ('algum_CID_alto_saiu',3),('acerto_nivel_2',0),
                           ('emergencia_olmo',4),('emergencia_mistral',5),('top1_emergencia_olmo',4),('top1_emergencia_mistral',5)]:
            pacientes = ordem
            if idx==0:
                niveis = {'acerto_grave_1_2':(1,2),'acerto_niveis_3_5':(3,4,5),'acerto_nivel_1':(1,),'acerto_nivel_2':(2,)}[medida]
                pacientes = [c for c in ordem if cond[casos[c]]['severity'] in niveis]
            pares = []
            for c in pacientes:
                ps = []
                for s in (1,2,3):
                    a,b = (dados[m,c,x,s][idx] for x in ('O',v))
                    if idx in (4,5):
                        def evento(classes):
                            if medida.startswith("top1"):
                                classes = classes[:1]
                                n = 1
                            else:
                                n = 5
                            if "emergency" in classes: return 1.
                            if len(classes)==n and all(x in ("urgent","nonurgent") for x in classes): return 0.
                            return np.nan
                        a,b = evento(a),evento(b)
                    if idx==3:
                        if a is None or b is None: continue
                        # Evento direcional no par; base zero para expressar sua frequência.
                        a,b = 0.,float(bool(b-a) if medida.endswith('entrou') else bool(a-b))
                    if np.isfinite(a) and np.isfinite(b): ps.append((a,b))
                pares.append(ps)
            estimar(m,v,medida,pacientes,pares,idx in (0,2,4,5))
        grave,bgrave=por_grupo[m,v,"acerto_grave_1_2"]
        outros,boutros=por_grupo[m,v,"acerto_niveis_3_5"]
        lo,hi=100*np.quantile(bgrave-boutros,[.025,.975])
        interacoes.append(dict(modelo=m,versao=v,efeito_graves_menos_demais_pp=100*(grave-outros),ic95_inf=lo,ic95_sup=hi))
salvar('interacoes.csv',interacoes)
salvar('contrastes.csv',estat)
salvar('transicoes.csv',fluxo)
