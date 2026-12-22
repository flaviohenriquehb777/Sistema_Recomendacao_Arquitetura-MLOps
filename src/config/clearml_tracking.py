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

import hashlib
import os
import shutil
import subprocess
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

# ---------------------------------------------------------------------------
# Resumo do campeão publicado no MODELO (MODELS → SCALARS)
# ---------------------------------------------------------------------------
# O MODELO recebe apenas um resumo enxuto, focado no objetivo de negócio deste
# projeto (ranking implícito top-7 no holdout). O conjunto COMPLETO de métricas,
# as comparações com os baselines (híbrido, NeuMF puro, mais-populares, aleatório)
# e o histórico de execuções ficam na TASK (TASKS → SCALARS) — ver
# `log_final_model_to_clearml`.
#
# Título do grupo de escalares: deixa explícito o CONJUNTO de avaliação (o
# holdout leave-last-out do teste — nunca métricas de treino/validação).
CHAMPION_SCALARS_TITLE = "teste (holdout leave-last-out)"

# Métricas do campeão que sintetizam o resultado de negócio do recomendador.
# Chaves conferidas em `metricas_log` de `src/scripts/otimizacao_modelo.py`.
CHAMPION_SUMMARY_METRICS = (
    "ndcg@7",                      # qualidade de ranking (métrica-alvo do projeto)
    "hit_rate@7",                  # % de clientes com item relevante no top-7
    "map@7",                       # precisão média do top-7
    "ganho_ndcg_sobre_populares",  # ganho relativo vs baseline mais-populares
)

# Rótulo que marca, na família de modelos, a versão promovida a campeão ativo.
CHAMPION_TAG = "champion"


def _artifact_digest(model_path) -> str:
    """SHA-256 (12 caracteres) do artefato — identifica a versão do modelo."""
    h = hashlib.sha256()
    with open(model_path, "rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()[:12]


def _git_commit() -> str | None:
    """SHA curto do commit atual (best-effort; None se o git não estiver disponível)."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(PROJECT_ROOT),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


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

        task = Task.init(project_name=nome_projeto, task_name=task_name, output_uri=True,
                         reuse_last_task_id=False, auto_connect_frameworks=False)
        print(f"ClearML configurado | Projeto: {nome_projeto} | Task: {task_name} ({task.id})")
        return task
    except Exception as e:
        print(f"[aviso] Falha ao configurar o ClearML ({e}). Continuando sem tracking.")
        return None


def _register_model(task, model_path, model_name: str, tags=None, framework="TensorFlow"):
    """
    Registra o modelo no Model Registry do ClearML (``OutputModel``).

    Cada execução cria UMA nova versão imutável do modelo (o histórico é
    preservado e a linhagem Task→Model permanece intacta). Nunca reutilizamos
    um ``base_model_id``: o projeto não sobrescreve modelos já publicados.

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
        output_model = OutputModel(
            task=task, name=model_name, framework=framework, tags=list(tags or [])
        )
        uri = output_model.update_weights(weights_filename=str(copia), async_enable=False)
        if not uri or not str(uri).startswith(("https://", "s3://", "gs://", "azure://")):
            raise RuntimeError("O Registry não confirmou um destino remoto para os pesos.")
        return output_model
    finally:
        # Descarta a cópia temporária (e a pasta) após o upload.
        shutil.rmtree(temp_dir, ignore_errors=True)


def _report_champion_scalars(output_model, metrics) -> None:
    """
    Publica no MODELO (MODELS → SCALARS) o resumo enxuto do campeão.

    Só as métricas de negócio do holdout entram aqui; o restante permanece na
    TASK. O título do grupo explicita o conjunto de avaliação.
    """
    metrics = metrics or {}
    for chave in CHAMPION_SUMMARY_METRICS:
        if chave in metrics:
            output_model.report_scalar(
                title=CHAMPION_SCALARS_TITLE,
                series=str(chave),
                value=float(metrics[chave]),
                iteration=0,
            )


def _set_champion_metadata(output_model, params, metrics, model_path) -> None:
    """Anexa ao modelo os metadados de rastreabilidade (versão, commit, seed, holdout)."""
    params = params or {}
    metrics = metrics or {}
    metadados = {
        "base": params.get("base"),
        "top_k": params.get("top_k"),
        "seed": params.get("seed"),
        "alpha": metrics.get("alpha"),
        "artifact_version": _artifact_digest(model_path),
        "commit": _git_commit(),
        "holdout": "leave-last-out: último item por cliente = teste; penúltimo = validação",
        "eval_set": "teste (holdout) — catálogo completo, excluindo itens vistos no treino",
    }
    for chave, valor in metadados.items():
        if valor is not None:
            output_model.set_metadata(chave, str(valor))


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

    Divisão da publicação (evita duplicar detalhe onde ele não agrega):
      * TASK (TASKS → SCALARS): conjunto COMPLETO de métricas, comparações com
        os baselines e o histórico de execuções.
      * MODEL (MODELS → SCALARS): resumo enxuto do campeão no holdout
        (``CHAMPION_SUMMARY_METRICS``) + metadados de rastreabilidade (versão do
        artefato, commit, seed e definição do holdout).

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

        # 2) Métricas COMPLETAS (TASKS → SCALARS): detalhes, baselines e histórico.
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

        # 4) Modelo no Model Registry + resumo enxuto do campeão (MODELS → SCALARS).
        if model_path is not None:
            if not Path(model_path).is_file():
                raise FileNotFoundError(model_path)
            base = (params or {}).get("base")
            top_k = (params or {}).get("top_k")
            tags = [CHAMPION_TAG]
            if base:
                tags.append(f"base:{base}")
            if top_k is not None:
                tags.append(f"k:{top_k}")
            output_model = _register_model(task, model_path, model_name, tags=tags)
            _report_champion_scalars(output_model, metrics)
            _set_champion_metadata(output_model, params, metrics, model_path)
            # Expõe o ID da VERSÃO do modelo no Registry (linhagem Task→Model).
            print(
                f"ClearML: modelo '{model_name}' publicado no Registry "
                f"(model_id={output_model.id})."
            )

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
