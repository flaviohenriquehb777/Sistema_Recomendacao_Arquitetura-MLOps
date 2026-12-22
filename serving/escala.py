"""Inferência offline do pacote de escala congelado no instante do teste."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from src.config.model_utils import top_k_indices
from src.scripts.benchmark_sc_base_04 import (
    _scorer_hibrido,
    _scorer_hibrido_knn_als,
    _zscore,
    scorer_constante,
    scorer_fatores,
    scorer_item_knn,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFESTO = ROOT / "release-escala.json"
PACOTE = ROOT / "models" / "best_model_escala.joblib"


def conferir_pacote(path, manifesto):
    with Path(path).open("rb") as arquivo:
        digest = hashlib.file_digest(arquivo, "sha256").hexdigest()
    if digest != manifesto["sha256"] or Path(path).stat().st_size != manifesto["bytes"]:
        raise ValueError("O pacote não corresponde à versão aprovada no Git.")


class ServicoEscala:
    base_code = "sc_base_04"
    variant = "principal"

    @classmethod
    def load(cls, caminho=PACOTE):
        manifesto = json.loads(MANIFESTO.read_text(encoding="utf-8"))
        conferir_pacote(caminho, manifesto)
        return cls(joblib.load(caminho))

    def __init__(self, pacote):
        if pacote["versao"] != 2:
            raise ValueError("Formato do pacote de escala não suportado.")
        self.p = pacote
        self.algoritmo = nome = pacote["algoritmo"]
        self.num_customers, self.num_products = pacote["matriz"].shape
        self.alpha = 0.0
        pop = _zscore(np.log1p(pacote["popularidade"]))
        if nome in ("mais_populares", "recencia"):
            chave = "popularidade" if nome == "mais_populares" else "recencia"
            self.scorer = scorer_constante(pacote[chave])
        elif nome == "item_knn":
            self.scorer = scorer_item_knn(pacote["matriz"], pacote["similaridade"])
        elif nome == "als":
            self.scorer = scorer_fatores(*pacote["fatores"])
        elif nome == "hibrido_popularity_first":
            self.alpha = pacote["alpha"]
            self.scorer = _scorer_hibrido(*pacote["fatores"], pop, self.alpha)
        elif nome == "hibrido_knn_als":
            self.alpha = pacote["alpha"]
            self.scorer = _scorer_hibrido_knn_als(
                pacote["matriz"],
                pacote["similaridade"],
                *pacote["fatores"],
                pop,
                self.alpha,
                pacote["beta"],
            )
        else:
            raise ValueError(f"Algoritmo desconhecido: {nome}")

    def vistos(self, i):
        matriz = self.p["matriz"]
        return np.append(
            matriz.indices[matriz.indptr[i] : matriz.indptr[i + 1]],
            self.p["validacao"][i],
        )

    def recommend(self, customer_name, top_k=10, explain=False):
        # Identificador textual evita arredondamento de IDs em clientes JavaScript.
        usuarios = self.p["usuarios"]
        idx = -1
        if (
            customer_name.isascii()
            and customer_name.isdigit()
            and len(customer_name) <= 19
        ):
            codigo = int(customer_name)
            pos = int(np.searchsorted(usuarios, codigo))
            if pos < len(usuarios) and int(usuarios[pos]) == codigo:
                idx = pos
        frio = idx < 0
        scores = self.p["popularidade"] if frio else self.scorer(np.array([idx]))[0]
        ranking = top_k_indices(scores, () if frio else self.vistos(idx), top_k)
        return {
            "customer_name": customer_name,
            "cold_start": frio,
            "alpha": self.alpha,
            "ranking_mode": "popularity" if frio else self.algoritmo,
            "top_k": top_k,
            "base_value": None,
            "recommendations": [
                {
                    "ranking": pos,
                    "product_id": str(self.p["itens"][i]),
                    "product_name": str(self.p["itens"][i]),
                    "category": str(self.p["categorias"][i]),
                    "subcategory": "",
                    "score": float(scores[i]),
                    "shap": {},
                }
                for pos, i in enumerate(ranking, 1)
            ],
        }
