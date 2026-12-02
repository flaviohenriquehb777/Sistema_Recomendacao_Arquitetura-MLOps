"""
Módulo de integração com o ClearML — tracking de experimentos e Model Registry.

Este módulo substitui o DagsHub como backend de rastreamento do projeto. O
tracking é OPCIONAL e NÃO-BLOQUEANTE: qualquer falha (rede, credencial ausente,
servidor indisponível) é avisada e ignorada, sem interromper o pipeline de ML.

Configuração:
    O SDK lê as credenciais do arquivo ``~/clearml.conf`` (raiz do HOME — NÃO em
    ``~/.clearml/clearml.conf``). Gere-o localmente com ``clearml-init`` ou, no
    CI, a partir dos secrets ``CLEARML_API_ACCESS_KEY`` / ``CLEARML_API_SECRET_KEY``.

Uso:
    from src.config.clearml_tracking import log_final_model_to_clearml
    log_final_model_to_clearml(params, metrics, artifacts=[...], model_path=...)
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from src.config.paths import PROJECT_ROOT

# Carrega as variáveis do arquivo .env do projeto (se existir) antes de lê-las.
load_dotenv(str(PROJECT_ROOT / ".env"))

# Nome do projeto no ClearML = nome deste repositório.
CLEARML_PROJECT_NAME = os.getenv(
    "RECOMENDACAO_CLEARML_PROJECT", "Sistema_Recomendacao_Arquitetura-MLOps"
)


def setup_clearml(task_name: str, project_name: str | None = None):
    """
    Inicializa uma Task do ClearML para o projeto deste repositório.

    Não levanta exceção: em caso de falha, avisa e retorna None para que o
    treino prossiga sem tracking.

    Args:
        task_name: nome da task (run) no ClearML.
        project_name: projeto de destino. Se None, usa o nome do repositório.

    Returns:
        Task | None: a Task inicializada, ou None se o tracking falhar.
    """
    nome_projeto = project_name or CLEARML_PROJECT_NAME
    try:
        from clearml import Task

        task = Task.init(project_name=nome_projeto, task_name=task_name)
        print(f"ClearML configurado | Projeto: {nome_projeto} | Task: {task_name} ({task.id})")
        return task
    except Exception as e:
        print(f"[aviso] Falha ao configurar o ClearML ({e}). Continuando sem tracking.")
        return None


def _register_model(task, model_path, model_name: str):
    """
    Registra o modelo no Model Registry do ClearML (``OutputModel``).

    ⚠️ BUG CONHECIDO: ``OutputModel.update_weights()`` MOVE o arquivo de origem
    (apaga o original). Para preservar o artefato gerenciado pelo DVC, enviamos
    sempre uma CÓPIA temporária — o arquivo original nunca é tocado.
    """
    from clearml import OutputModel

    origem = Path(model_path)
    temp_dir = tempfile.mkdtemp(prefix="clearml_model_")
    copia = Path(temp_dir) / origem.name
    try:
        shutil.copy2(origem, copia)
        output_model = OutputModel(task=task, name=model_name, framework="TensorFlow")
        output_model.update_weights(weights_filename=str(copia))
        return output_model
    finally:
        # Descarta a cópia temporária (e a pasta) após o upload.
        shutil.rmtree(temp_dir, ignore_errors=True)


def log_final_model_to_clearml(
    params: dict,
    metrics: dict,
    artifacts=None,
    model_path=None,
    model_name: str = "recomendador_neumf_hibrido",
    task_name: str = "producao_neumf_hibrido",
    project_name: str | None = None,
):
    """
    Registra no ClearML o run final: hiperparâmetros, métricas, artefatos e o
    modelo no Model Registry.

    Equivale ao ``log_run`` do MLflow (mantido ativo durante a transição),
    acrescentando o registro do modelo via ``OutputModel``.

    Não-bloqueante: qualquer falha é avisada e ignorada, sem interromper o treino.

    Args:
        params: hiperparâmetros/metadados (registrados via ``task.connect``).
        metrics: métricas numéricas (registradas via ``logger.report_scalar``).
        artifacts: iterável de caminhos de arquivos a enviar (``upload_artifact``).
        model_path: caminho do modelo a registrar no Model Registry (``OutputModel``).
        model_name: nome do modelo no Model Registry.
        task_name: nome da task (run) no ClearML.
        project_name: projeto de destino. Se None, usa o nome do repositório.

    Returns:
        str | None: ID da task em caso de sucesso; None se o tracking falhar.
    """
    try:
        task = setup_clearml(task_name=task_name, project_name=project_name)
        if task is None:
            return None

        # 1) Hiperparâmetros/metadados.
        task.connect(dict(params or {}), name="hiperparametros")

        # 2) Métricas (séries escalares).
        logger = task.get_logger()
        for chave, valor in (metrics or {}).items():
            logger.report_scalar(
                title="metricas", series=str(chave), value=float(valor), iteration=0
            )

        # 3) Artefatos relevantes (encoders, config do híbrido, relatórios, etc.).
        for caminho in (artifacts or []):
            arquivo = Path(caminho)
            if arquivo.exists():
                task.upload_artifact(name=arquivo.name, artifact_object=str(arquivo))

        # 4) Modelo no Model Registry.
        if model_path is not None and Path(model_path).exists():
            _register_model(task, model_path, model_name)

        print(f"ClearML: task '{task_name}' registrada (id={task.id}).")
        return task.id
    except Exception as e:
        print(f"[aviso] Falha ao registrar no ClearML ({e}). Continuando sem tracking.")
        return None


if __name__ == "__main__":
    # Teste da configuração (cria uma task simples, sem modelo).
    task_id = log_final_model_to_clearml(
        params={"exemplo": True}, metrics={"exemplo_metrica": 1.0}, task_name="teste_config"
    )
    print(f"ClearML task ID: {task_id}")
