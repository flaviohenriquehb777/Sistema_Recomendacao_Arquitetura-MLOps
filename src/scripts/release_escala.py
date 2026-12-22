"""Publica, restaura e verifica a versão de escala (sem retreino)."""

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np

from serving.escala import MANIFESTO, PACOTE, ServicoEscala, conferir_pacote
from src.config.clearml_tracking import _git_commit, _register_model, setup_clearml
from src.config.model_utils import top_k_indices
from src.config.paths import REPORTS_DIR

TITULO = "teste (dois produtos reservados)"


def escalares_remotos(model_id):
    from clearml.backend_api.session import Session

    resposta = Session().send_request(
        service="events", action="scalar_metrics_iter_histogram",
        json={"task": model_id, "model_events": True},
    )
    resposta.raise_for_status()
    dados = resposta.json()["data"].get(TITULO, {})
    return {nome: serie["y"][-1] for nome, serie in dados.items() if serie.get("y")}


def reavaliar(servico):
    """Recalcula as três métricas pelos rankings do serving, sem usar scores salvos."""
    p = servico.p
    k = p["k"]
    dcg = ap = hits = 0.0
    for inicio in range(0, servico.num_customers, 32):
        bloco = np.arange(inicio, min(inicio + 32, servico.num_customers))
        for i, scores in zip(bloco, servico.scorer(bloco), strict=True):
            ranking = top_k_indices(scores, servico.vistos(i), k)
            pos = np.flatnonzero(ranking == p["teste"][i])
            if len(pos):
                dcg += 1 / math.log2(2 + int(pos[0]))
                ap += 1 / (1 + int(pos[0]))
                hits += 1
    n = servico.num_customers
    return {f"ndcg@{k}": dcg / n, f"map@{k}": ap / n, f"hit_rate@{k}": hits / n}


def comparar(medido, esperado):
    if medido.keys() != esperado.keys() or not all(
        math.isclose(valor, esperado[chave], rel_tol=0, abs_tol=1e-8)
        for chave, valor in medido.items()
    ):
        raise ValueError(
            f"Métricas fora da tolerância absoluta de 1e-8: {medido} != {esperado}"
        )


def hash_ranking(ids):
    return hashlib.sha256(
        json.dumps(list(ids), separators=(",", ":")).encode()
    ).hexdigest()


def publicar():
    from clearml import Model

    pacote = joblib.load(PACOTE)  # Saída local do estágio DVC, não um download.
    servico = ServicoEscala(pacote)
    metricas = reavaliar(servico)
    comparar(metricas, pacote["metricas"])
    relatorio = json.loads(
        (REPORTS_DIR / "benchmark_sc_base_04_metricas.json").read_text("utf-8")
    )
    if relatorio["selecionado_na_validacao"] != servico.algoritmo:
        raise ValueError("Algoritmo do relatório difere do pacote.")
    comparar(
        metricas, {k: relatorio["metricas"][servico.algoritmo][k] for k in metricas}
    )
    with PACOTE.open("rb") as fh:
        sha = hashlib.file_digest(fh, "sha256").hexdigest()
    referencia = {
        "sha256": sha,
        "bytes": PACOTE.stat().st_size,
        "metricas": metricas,
        "algoritmo": servico.algoritmo,
        "protocolo": 2,
        "commit": _git_commit(),
    }
    referencia["rankings"] = {}
    for chave, scores, vistos in (
        ("conhecido", servico.scorer(np.array([0]))[0], servico.vistos(0)),
        ("novo", pacote["popularidade"], ()),
    ):
        indices = top_k_indices(scores, vistos, pacote["k"])
        referencia["rankings"][chave] = hash_ranking(
            str(pacote["itens"][i]) for i in indices
        )
    if MANIFESTO.exists():
        anterior = json.loads(MANIFESTO.read_text("utf-8"))
        if anterior["sha256"] == sha and escalares_remotos(anterior["model_id"]).keys() == metricas.keys():
            comparar(escalares_remotos(anterior["model_id"]), metricas)
            conferir_pacote(
                Model(model_id=anterior["model_id"]).get_weights(
                    raise_on_error=True, force_download=True
                ),
                anterior,
            )
            print(f"Versão já registrada: {anterior['model_id']}")
            return
    task = setup_clearml("publicar_escala_v2")
    if task is None:
        raise RuntimeError("ClearML indisponível; publicação não confirmada.")
    try:
        task.connect(referencia.copy(), name="release")
        for nome, valores in relatorio["metricas"].items():
            for k in metricas:
                task.get_logger().report_scalar(
                    "teste", f"{nome}/{k}", valores[k], iteration=0
                )
        modelo = _register_model(
            task,
            PACOTE,
            "best_model_escala",
            tags=["base:sc_base_04"],
            framework="ScikitLearn",
        )
        conferir_pacote(
            Path(
                Model(model_id=modelo.id).get_weights(
                    raise_on_error=True, force_download=True
                )
            ),
            referencia,
        )
        for k, v in metricas.items():
            modelo.report_scalar(
                title=TITULO, series=k, value=v, iteration=0
            )
        # No SDK 2.3, o reporter do modelo tem fila distinta da Task. O servidor
        # recusa eventos pendentes depois de publish() bloquear a versão.
        modelo._reporter.flush()
        modelo._reporter.wait_for_events(timeout=60)
        for _ in range(15):
            valores = escalares_remotos(modelo.id)
            if valores.keys() == metricas.keys():
                break
            time.sleep(2)
        comparar(valores, metricas)
        for k in ("sha256", "algoritmo", "commit", "protocolo"):
            modelo.set_metadata(k, str(referencia[k]))
        modelo.set_metadata("seed", "42")
        modelo.set_metadata("holdout", relatorio["protocolo"]["split"])
        modelo.tags = [*modelo.tags, "champion"]
        modelo.publish()
        referencia.update(model_id=modelo.id, task_id=task.id)
        task.flush(wait_for_uploads=True)
    finally:
        task.close()
    MANIFESTO.write_text(json.dumps(referencia, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(referencia, indent=2))


def verificar():
    from clearml import Model
    from fastapi.testclient import TestClient

    from serving.app import create_app

    referencia = json.loads(MANIFESTO.read_text("utf-8"))
    if not PACOTE.exists():
        baixado = Path(
            Model(model_id=referencia["model_id"]).get_weights(raise_on_error=True)
        )
        conferir_pacote(baixado, referencia)
        with tempfile.TemporaryDirectory(dir=PACOTE.parent) as tmp:
            copia = Path(tmp) / PACOTE.name
            shutil.copyfile(baixado, copia)
            conferir_pacote(copia, referencia)
            os.replace(copia, PACOTE)
    servico = ServicoEscala.load()
    resultados = reavaliar(servico)
    comparar(resultados, referencia["metricas"])
    with TestClient(create_app()) as client:
        saude = client.get("/health")
        saude.raise_for_status()
        if saude.json()["algoritmo"] != referencia["algoritmo"]:
            raise RuntimeError("Algoritmo servido diverge do manifesto.")
        for cliente, frio in [(str(servico.p["usuarios"][0]), False), ("novo", True)]:
            r = client.post("/recommend", json={"customer_name": cliente, "top_k": 10})
            r.raise_for_status()
            if r.json()["cold_start"] != frio or not r.json()["recommendations"]:
                raise RuntimeError("Falha no teste funcional de recomendação.")
            ids = (item["product_id"] for item in r.json()["recommendations"])
            if (
                hash_ranking(ids)
                != referencia["rankings"]["novo" if frio else "conhecido"]
            ):
                raise RuntimeError("Ranking servido diferente da referência congelada.")
    print(json.dumps(resultados, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acao", choices=["publicar", "verificar"])
    args = parser.parse_args()
    (publicar if args.acao == "publicar" else verificar)()
