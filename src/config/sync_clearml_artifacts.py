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

    dataset = Dataset.create(dataset_name=DATASET_NAME, dataset_project=project_name)
    enviados = 0
    for rel in ARTEFATOS:
        caminho = PROJECT_ROOT / rel
        if not caminho.exists():
            print(f"[aviso] Ignorado (ausente no workspace): {rel}")
            continue
        if caminho.is_dir():
            # DIRETÓRIO: `dataset_path` = caminho relativo COMPLETO da pasta.
            dataset.add_files(path=str(caminho), dataset_path=rel)
        else:
            # ARQUIVO: `dataset_path` = APENAS o diretório pai (não o nome do
            # arquivo) — caso contrário o ClearML duplica o nome no destino.
            dataset.add_files(path=str(caminho), dataset_path=str(Path(rel).parent.as_posix()))
        enviados += 1
        print(f"Adicionado: {rel}")

    if enviados == 0:
        raise SystemExit("Nenhum artefato encontrado para enviar.")

    dataset.upload()
    dataset.finalize()
    print(f"Dataset '{DATASET_NAME}' publicado no projeto '{project_name}' ({enviados} artefatos).")


def download(project_name: str) -> None:
    """Restaura os artefatos do último Dataset do ClearML para o workspace."""
    from clearml import Dataset

    dataset = Dataset.get(dataset_project=project_name, dataset_name=DATASET_NAME)
    if dataset is None:
        raise SystemExit(
            f"Dataset '{DATASET_NAME}' não encontrado no projeto '{project_name}'."
        )

    # ⚠️ Baixamos para um diretório TEMPORÁRIO — nunca apontando para PROJECT_ROOT
    # (get_mutable_local_copy limpa o diretório de destino, o que apagaria o projeto).
    with tempfile.TemporaryDirectory(prefix="clearml_artifacts_") as tmp:
        # Dataset.get_local_copy() não aceita `target_folder`; usamos o mutável.
        local = Path(dataset.get_mutable_local_copy(target_folder=tmp, overwrite=True))
        restaurados = 0
        for rel in ARTEFATOS:
            origem = local / rel
            if not origem.exists():
                print(f"[aviso] Ausente no dataset: {rel}")
                continue
            destino = PROJECT_ROOT / rel
            destino.parent.mkdir(parents=True, exist_ok=True)
            if origem.is_dir():
                shutil.copytree(origem, destino, dirs_exist_ok=True)
            else:
                shutil.copy2(origem, destino)
            restaurados += 1
            print(f"Restaurado: {rel}")
    print(f"{restaurados} artefatos restaurados de '{project_name}/{DATASET_NAME}'.")


def main() -> None:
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
