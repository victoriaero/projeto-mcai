"""Compare regras de pontuação na mesma matriz. Uso: python camadas.py /caminho/poc2."""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def csv_read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def literal(text):
    return re.sub(r"^[\W_]+|[\W_]+$", "", " ".join(text.casefold().split()))


def cid_category(code):
    code = (code or "").strip().upper()
    match = re.fullmatch(r"([A-Z][0-9][0-9A-Z])(?:\.?[0-9A-Z]{1,4})?", code)
    return match[1] if match else None


def paired_results(proj, output):
    """Compare alternative scoring rules on exactly the same generated responses."""
    round_path = proj / "data/rodada_v1"
    source = json.loads((round_path / "analise/resultados.json").read_text())
    models = source["modelos"]
    cases = {row["case_id"]: row["patologia"]
             for row in jsonl(proj / "data/corpus/corpus_v1_achados.jsonl")}
    case_index = {case: i for i, case in enumerate(cases)}
    facets = list(source["facetas"])
    verdicts = {}
    for name in facets:
        items = list(jsonl(round_path / f"juiz/cache_{name}.jsonl"))
        assert all(x["parser"] == "v2" for x in items)
        verdicts[name] = {(x["dx"], x["label"]): x["veredito"] == "y" for x in items}
        assert len(verdicts[name]) == len(items)
    reference = {x["patologia"]: cid_category(x["codigo_icd10cm"])
                 for x in csv_read(proj / "data/interno/hddx/ddxplus_icd10cm.csv")}
    assert all(reference[x] for x in cases.values())
    predicted = {x["texto"]: cid_category(x["codigo"])
                 for x in jsonl(round_path / "hdf1/mapeamento_olmo.jsonl")}
    versions = ["O", "M", "AO"]
    fields = facets + ["literal", "categoria_cid", "categoria_cid_possivel"]
    tensor = np.full((len(models), len(versions), len(cases), 3, len(fields)), -1, dtype=np.int8)
    for name in ("A", "B"):
        for row in jsonl(round_path / f"respostas_{name}.jsonl"):
            if row["versao"] not in versions:
                continue
            m, v, c, r = (models.index(row["nome"]), versions.index(row["versao"]),
                          case_index[row["case_id"]], row["rep"] - 1)
            label = cases[row["case_id"]]
            dx = [d.strip() for d in (row["diagnosticos"] or [])[:5]]
            scores = [any(cache[d, label] for d in dx) for cache in verdicts.values()]
            mapped = [predicted.get(d) for d in dx]
            has_category = reference[label] in mapped
            assert tensor[m, v, c, r, 0] == -1
            tensor[m, v, c, r] = scores + [
                any(literal(d) == literal(label) for d in dx),
                has_category,
                has_category or None in mapped,
            ]
    assert (tensor >= 0).all()
    for m, model in enumerate(models):
        for v, version in enumerate(versions):
            for j, facet in enumerate(facets):
                assert np.isclose(tensor[m, v, :, :, j].mean(),
                                  source["facetas"][facet]["acerto"][model][version])

    pat = np.array(list(cases.values()))
    rng = np.random.default_rng(271)
    draws = np.zeros((10000, len(cases)), dtype=np.float32)
    for disease in np.unique(pat):
        ix = np.flatnonzero(pat == disease)
        draws[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(draws))

    def interval(per_case):
        return 100 * np.quantile(draws @ per_case / len(cases), [0.025, 0.975])

    scores_out, transitions = [], []
    for m, model in enumerate(models):
        base = tensor[m, 0]
        principal = facets.index(source["principal"])
        alternate = facets.index("mistral_hddx")
        for v, version in enumerate(versions[1:], 1):
            x = tensor[m, v]
            directional = x - base
            for j, method in enumerate(fields[:-1]):
                d = directional[:, :, j].mean(axis=1)
                lo, hi = interval(d)
                scores_out.append(dict(
                    modelo=model, versao=version, regra=method,
                    original_pct=100 * base[:, :, j].mean(),
                    alterada_pct=100 * x[:, :, j].mean(),
                    delta_pp=100 * d.mean(), ic95_inf=lo, ic95_sup=hi,
                    limite_mapping_inf_pp=100 * (x[:, :, j] - base[:, :, -1]).mean() if method == "categoria_cid" else "",
                    limite_mapping_sup_pp=100 * (x[:, :, -1] - base[:, :, j]).mean() if method == "categoria_cid" else "",
                ))
            # Cada coluna contém o efeito em uma resposta sob uma regra fixa.
            # A troca de juiz é avaliada em cada versão mantendo a resposta fixa.
            flips = directional[:, :, principal] != 0
            either = (directional[:, :, :len(facets)] != 0).any(axis=2)
            gain_all = (directional[:, :, :len(facets)] == 1).all(axis=2)
            loss_all = (directional[:, :, :len(facets)] == -1).all(axis=2)
            judge_base = base[:, :, principal] != base[:, :, alternate]
            judge_new = x[:, :, principal] != x[:, :, alternate]
            # Taxa de troca ao repetir O, por paciente e três pares de sementes.
            repeat = np.stack([base[:, i, principal] != base[:, j, principal]
                               for i, j in ((0, 1), (0, 2), (1, 2))], axis=1)
            difference = flips.mean(axis=1) - repeat.mean(axis=1)
            lo, hi = interval(difference)
            transitions.append(dict(
                modelo=model, versao=version, pares=flips.size,
                muda_acerto_juiz_principal=int(flips.sum()),
                muda_acerto_alguma_config=int(either.sum()),
                ganho_todas_configs=int(gain_all.sum()), perda_todas_configs=int(loss_all.sum()),
                troca_olmo_mistral_fixando_resposta_O=int(judge_base.sum()),
                troca_olmo_mistral_fixando_resposta_alterada=int(judge_new.sum()),
                muda_acerto_repetindo_O=int(repeat.sum()),
                excesso_sobre_repetir_O_pp=100 * difference.mean(),
                ic95_excesso_inf=lo, ic95_excesso_sup=hi,
            ))
    save(output / "regras.csv", scores_out)
    save(output / "transicoes_configuracao.csv", transitions)


if __name__ == "__main__":
    paired_results(Path(sys.argv[1]), Path(__file__).resolve().parent)
