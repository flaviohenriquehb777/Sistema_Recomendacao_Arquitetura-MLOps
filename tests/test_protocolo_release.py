import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import sparse
from sklearn.preprocessing import LabelEncoder

from serving.app import create_app
from serving.escala import ServicoEscala, conferir_pacote
from src.config import sync_clearml_artifacts as sync
from src.config.avaliacao_ranking import _topk_com_exclusao
from src.config.model_utils import top_k_indices, train_validation_test_split
from src.scripts import benchmark_sc_base_04 as escala
from src.scripts.release_escala import comparar


def test_ranking_finito_com_empates_e_exclusoes():
    scores = np.array([2, 2, 2, 3, np.inf, np.nan, 0])
    assert top_k_indices(scores, iter([0]), 2).tolist() == [3, 1]
    assert _topk_com_exclusao(scores, np.array([0, 3]), 10).tolist() == [1, 2, 6]
    assert scores[0] == 2


def test_split_nao_depende_da_ordem_fisica():
    df = pd.DataFrame({"u": [0] * 6, "p": [4, 1, 2, 1, 3, 0], "d": ["01/01/2020"] * 6})
    enc_u, enc_p = LabelEncoder().fit(df.u), LabelEncoder().fit(df.p)

    def dividir(dados):
        return train_validation_test_split(dados, enc_u, enc_p, "u", "p", "d")

    a = dividir(df)
    b = dividir(df.sample(frac=1, random_state=7))
    for x, y in zip(a, b, strict=True):
        pd.testing.assert_frame_equal(x, y)
    assert a[1].p.tolist() == [3] and a[2].p.tolist() == [4]


def test_coorte_reserva_dois_produtos_distintos(monkeypatch):
    monkeypatch.setattr(escala, "MIN_EVENTOS_ITEM", 1)
    monkeypatch.setattr(escala, "MIN_ITENS_USUARIO", 2)
    u = np.repeat([0, 1], 8)
    p = np.array([0, 1, 2, 3, 4, 3, 4, 4, 3, 4, 5, 6, 0, 1, 1, 1])
    t = np.tile(np.arange(8), 2)
    ids, te, va = escala._evento_por_usuario(u, p, t)
    d = escala._montar_coorte(u, p, t, ids, te, va)
    for i in range(2):
        assert d["relevantes"][i].isdisjoint(d["relevantes_validacao"][i])
        assert d["vistos"][i].isdisjoint(
            d["relevantes"][i] | d["relevantes_validacao"][i]
        )


def test_rejeita_release_incompleta_ou_adulterada(tmp_path):
    with pytest.raises(ValueError, match="ausentes"):
        sync._arquivos(tmp_path)
    arquivo = tmp_path / "pacote"
    arquivo.write_bytes(b"abc")
    ref = sync._identidade(arquivo)
    conferir_pacote(arquivo, ref)
    arquivo.write_bytes(b"abd")
    with pytest.raises(ValueError):
        conferir_pacote(arquivo, ref)
    with pytest.raises(ValueError):
        comparar({"ndcg@10": 0.1}, {"ndcg@10": 0.09})


def test_readiness_falha_quando_modelo_nao_carrega(monkeypatch):
    monkeypatch.setenv("MODEL_VARIANT", "invalida")
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503
        assert (
            client.post("/recommend", json={"customer_name": "novo"}).status_code == 503
        )


@pytest.mark.parametrize(
    "algoritmo",
    [
        "recencia",
        "mais_populares",
        "item_knn",
        "als",
        "hibrido_popularity_first",
        "hibrido_knn_als",
    ],
)
def test_contrato_api_todas_as_familias(algoritmo):
    matriz = sparse.csr_matrix([[1, 0, 0, 0]])
    pacote = {
        "versao": 2,
        "algoritmo": algoritmo,
        "k": 2,
        "matriz": matriz,
        "usuarios": np.array([12]),
        "itens": np.arange(100, 104),
        "categorias": np.ones(4),
        "popularidade": np.array([3, 1, 1, 1]),
        "recencia": np.arange(4),
        "validacao": np.array([1]),
        "similaridade": sparse.eye(4, format="csr"),
        "alpha": 1.0,
        "beta": 0.5,
        "fatores": (np.ones((1, 1)), np.arange(4).reshape(-1, 1)),
    }
    with TestClient(create_app(service=ServicoEscala(pacote))) as client:
        resp = client.post("/recommend", json={"customer_name": "12", "top_k": 2})
        resp.raise_for_status()
        assert resp.json()["ranking_mode"] == algoritmo
        assert {item["product_id"] for item in resp.json()["recommendations"]} == {
            "102",
            "103",
        }
        frio = client.post("/recommend", json={"customer_name": "novo", "top_k": 1})
        assert (
            frio.json()["cold_start"]
            and frio.json()["recommendations"][0]["product_id"] == "100"
        )
