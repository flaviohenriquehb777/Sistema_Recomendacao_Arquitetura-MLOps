"""
Publicação do campeão no ClearML a partir dos artefatos **congelados**.

Este script **não retreina**: carrega o modelo campeão já aprovado
(``models/best_model_recomendacao_otimizado.keras``), os encoders e a config do
híbrido (``alpha`` + prior de popularidade), **reavalia o holdout de teste de
forma determinística** e publica no ClearML:

    * TASK  (TASKS  → SCALARS): conjunto completo de métricas + baselines;
    * MODEL (MODELS → SCALARS): resumo enxuto do campeão + metadados.

Por que não retreinar? O artefato é auditado e reprodutível; um retreino poderia
produzir números ligeiramente diferentes (efeitos de hardware/versão) e
substituir os resultados congelados — o que é proibido neste projeto. Reavaliar
o modelo salvo reproduz exatamente as métricas auditadas.

Uso:
    python -m src.scripts.publicar_campeao
"""

from __future__ import annotations

import joblib
import pandas as pd
import tensorflow as tf

from src.config.clearml_tracking import log_final_model_to_clearml
from src.config.model_utils import (
    RANDOM_SEED,
    TOP_K,
    build_item_catalog,
    evaluate_hybrid,
    evaluate_most_popular,
    evaluate_random_baseline,
    evaluate_ranking,
    train_validation_test_split,
)
from src.config.paths import DADOS_TRATADOS, MODELS_DIR

COLUNAS = [
    "Customer Name",
    "Product ID",
    "Product Name",
    "Category",
    "Sub-Category",
    "Order Date",
]
MODEL_FILENAME = "best_model_recomendacao_otimizado.keras"
HYBRID_FILENAME = "hybrid_config_otimizado.pkl"
ENCODER_FILENAMES = {
    "customer": "customer_encoder_otimizado.pkl",
    "product": "product_encoder_otimizado.pkl",
    "category": "category_encoder_otimizado.pkl",
    "subcategory": "subcategory_encoder_otimizado.pkl",
}


def _carregar_artefatos_congelados():
    """Carrega o modelo, os encoders e a config do híbrido (artefatos congelados)."""
    modelo = tf.keras.models.load_model(MODELS_DIR / MODEL_FILENAME)
    config = joblib.load(MODELS_DIR / HYBRID_FILENAME)
    encoders = {
        nome: joblib.load(MODELS_DIR / arquivo)
        for nome, arquivo in ENCODER_FILENAMES.items()
    }
    return modelo, encoders, config


def main() -> None:
    print("=" * 70)
    print("PUBLICAÇÃO DO CAMPEÃO NO CLEARML (a partir dos artefatos congelados)")
    print("=" * 70)

    df = pd.read_parquet(DADOS_TRATADOS)[COLUNAS].copy()
    modelo, encoders, config = _carregar_artefatos_congelados()
    alpha = float(config["alpha"])
    popularity = config["popularity"]

    catalog = build_item_catalog(
        df, encoders["product"], encoders["category"], encoders["subcategory"]
    )
    num_produtos = len(catalog[0])
    train_pairs, _, test_pairs = train_validation_test_split(
        df, encoders["customer"], encoders["product"]
    )

    # Reavaliação determinística do holdout de teste do modelo congelado.
    metricas_hybrid = evaluate_hybrid(
        modelo, test_pairs, train_pairs, catalog, popularity, alpha, k=TOP_K
    )
    metricas_modelo = evaluate_ranking(
        modelo, test_pairs, train_pairs, catalog, k=TOP_K
    )
    metricas_populares = evaluate_most_popular(
        test_pairs, train_pairs, num_produtos, k=TOP_K
    )
    metricas_aleatorio = evaluate_random_baseline(
        test_pairs, train_pairs, num_produtos, k=TOP_K
    )

    ganho_pop = (
        metricas_hybrid[f"ndcg@{TOP_K}"] / metricas_populares[f"ndcg@{TOP_K}"] - 1
    )

    metricas_log = {
        **metricas_hybrid,
        "alpha": alpha,
        "ndcg_neumf_puro": metricas_modelo[f"ndcg@{TOP_K}"],
        "ndcg_baseline_populares": metricas_populares[f"ndcg@{TOP_K}"],
        "ndcg_baseline_aleatorio": metricas_aleatorio[f"ndcg@{TOP_K}"],
        "ganho_ndcg_sobre_populares": float(ganho_pop),
    }
    params_log = {"base": "sc_base_01", "seed": RANDOM_SEED, "top_k": TOP_K}

    print(f"\nResumo do campeão (teste — holdout leave-last-out, k={TOP_K}):")
    for chave in (
        "ndcg@7",
        "hit_rate@7",
        "map@7",
        "ganho_ndcg_sobre_populares",
    ):
        print(f"  {chave:<28}: {metricas_log[chave]:.4f}")

    artefatos = [
        MODELS_DIR / MODEL_FILENAME,
        MODELS_DIR / HYBRID_FILENAME,
        *(MODELS_DIR / arquivo for arquivo in ENCODER_FILENAMES.values()),
    ]
    task_id = log_final_model_to_clearml(
        params=params_log,
        metrics=metricas_log,
        artifacts=artefatos,
        model_path=MODELS_DIR / MODEL_FILENAME,
    )
    if task_id:
        print(f"\nPublicado no ClearML. Task ID: {task_id}")
    else:
        print(
            "\nPublicação no ClearML indisponível (sem credenciais). Nada foi enviado."
        )


if __name__ == "__main__":
    main()
