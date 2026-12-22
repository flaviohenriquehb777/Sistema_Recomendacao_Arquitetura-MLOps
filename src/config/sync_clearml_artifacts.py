"""
Sincroniza os artefatos rastreados pelo DVC com o armazenamento do ClearML.

Este script substitui o *remote* remoto do DVC (antes no DagsHub): os dados
tratados, os modelos e os relatórios passam a ser versionados como um
**ClearML Dataset**. O DVC continua versionando o *pipeline* (dvc.yaml/dvc.lock),
mas o conteúdo binário vive no ClearML.

Uso:
    python -m src.config.sync_clearml_artifacts upload     # publica no ClearML
    python -m src.config.sync_clearml_artifacts download   # restaura do ClearML

Depois do ``download``, rode ``uv run dvc status`` para conferir que o workspace
voltou "up to date".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from src.config.clearml_tracking import CLEARML_PROJECT_NAME
from src.config.paths import PROJECT_ROOT

# Nome do Dataset no ClearML.
DATASET_NAME = "artifacts"

# Artefatos rastreados pelo DVC que devem ser versionados no ClearML.
# Diretórios e arquivos convivem na mesma lista (o tratamento difere; ver abaixo).
ARTEFATOS = [
    "dados/sc_base_01/sc_base_01_bruto.csv",
    "dados/sc_base_01/sc_base_01_tratado.parquet",
    "dados/sc_base_03/benchmark_sc_base_03.parquet",
    "models",   # modelo + encoders + config do híbrido + ensemble/
    "report",   # métricas (JSON) + figuras (PNG)
]


def upload(project_name: str) -> None:
    """Publica os artefatos do DVC como um novo Dataset do ClearML."""
    from clearml import Dataset

    arquivos = _arquivos(PROJECT_ROOT)
    manifesto = {nome: _identidade(caminho) for nome, caminho in arquivos.items()}
    dataset = Dataset.create(dataset_name=DATASET_NAME, dataset_project=project_name)
    enviados = 0
    for rel, caminho in arquivos.items():
        dataset.add_files(path=str(caminho), dataset_path=Path(rel).parent.as_posix())
        enviados += 1
        print(f"Adicionado: {rel}")

    if enviados == 0:
        raise SystemExit("Nenhum artefato encontrado para enviar.")

    dataset.upload()
    dataset.finalize()
    _gravar_referencia(dataset.id, manifesto)
    print(f"Dataset '{DATASET_NAME}' publicado no projeto '{project_name}' ({enviados} artefatos).")


REFERENCIA = PROJECT_ROOT / "release-dataset.json"
OBRIGATORIOS = (
    *ARTEFATOS[:3], "models/best_model_recomendacao_otimizado.keras",
    "models/hybrid_config_otimizado.pkl",
    *(f"models/{tipo}_encoder_otimizado.pkl" for tipo in ("customer", "product", "category", "subcategory")),
    "report/benchmark_sc_base_03_metricas.json", "report/benchmark_sc_base_04_metricas.json",
)


def _arquivos(raiz):
    arquivos = {}
    for rel in ARTEFATOS:
        caminho = raiz / rel
        for arquivo in (caminho.rglob("*") if caminho.is_dir() else [caminho]):
            if arquivo.is_file() and arquivo.name != "best_model_escala.joblib" and arquivo.suffix in {
                ".pkl", ".keras", ".csv", ".parquet", ".json", ".png"
            }:
                arquivos[arquivo.relative_to(raiz).as_posix()] = arquivo
    ausentes = set(OBRIGATORIOS) - arquivos.keys()
    if ausentes:
        raise ValueError(f"Artefatos obrigatórios ausentes: {sorted(ausentes)}")
    return arquivos


def _identidade(caminho):
    with caminho.open("rb") as fh:
        return {"bytes": caminho.stat().st_size, "sha256": hashlib.file_digest(fh, "sha256").hexdigest()}


def _gravar_referencia(dataset_id, arquivos):
    REFERENCIA.write_text(json.dumps({"id": dataset_id, "arquivos": arquivos}, sort_keys=True, indent=2) + "\n", "utf-8")


def download(project_name: str) -> None:
    """Restaura somente arquivos da versão fixada no Git, após verificar todos."""
    from clearml import Dataset

    referencia = json.loads(REFERENCIA.read_text("utf-8"))
    dataset = Dataset.get(dataset_id=referencia["id"])
    if dataset is None:
        raise SystemExit(
            f"Dataset '{DATASET_NAME}' não encontrado no projeto '{project_name}'."
        )

    # ⚠️ Baixamos para um diretório TEMPORÁRIO — nunca apontando para PROJECT_ROOT
    # (get_mutable_local_copy limpa o diretório de destino, o que apagaria o projeto).
    with tempfile.TemporaryDirectory(prefix="clearml_artifacts_") as tmp:
        # Dataset.get_local_copy() não aceita `target_folder`; usamos o mutável.
        local = Path(dataset.get_mutable_local_copy(target_folder=tmp, overwrite=True))
        arquivos = _arquivos(local)
        if {rel: _identidade(path) for rel, path in arquivos.items()} != referencia["arquivos"]:
            raise ValueError("Dataset incompatível com os hashes e tamanhos fixados no Git.")
        for rel, origem in arquivos.items():
            destino = PROJECT_ROOT / rel
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origem, destino)
            print(f"Restaurado: {rel}")
    print(f"{len(arquivos)} arquivos verificados: dataset_id={dataset.id}.")


def main() -> None:
    # O SDK arredonda o total em MiB na barra. O progresso por arquivo abaixo
    # não depende dessa estimativa; erros e avisos do SDK continuam visíveis.
    os.environ.setdefault("TQDM_DISABLE", "1")
    parser = argparse.ArgumentParser(
        description="Sincroniza os artefatos do DVC com o ClearML Datasets."
    )
    parser.add_argument("comando", choices=["upload", "download"], help="Ação a executar.")
    parser.add_argument(
        "--project",
        default=CLEARML_PROJECT_NAME,
        help=f"Projeto do ClearML (padrão: {CLEARML_PROJECT_NAME}).",
    )
    args = parser.parse_args()

    if args.comando == "upload":
        upload(args.project)
    else:
        download(args.project)


if __name__ == "__main__":
    main()
