"""
Testes do gancho de tracking/registry do ClearML (``src/config/clearml_tracking.py``).

Tudo é MOCKADO: não há rede nem credenciais. Verificamos o contrato do módulo:
  * o resumo enxuto do campeão é publicado no OBJETO do modelo (MODELS → SCALARS);
  * o conjunto completo de métricas permanece na TASK (TASKS → SCALARS);
  * metadados de rastreabilidade (versão, commit, seed, holdout) são anexados;
  * o ID da versão publicada no Registry é exposto no log (linhagem Task→Model);
  * falhas de logging NÃO interrompem o treino (função não-bloqueante);
  * uma execução cria UM único modelo (sem duplicatas / sem sobrescrever).
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from src.config import clearml_tracking


class _FakeLogger:
    def __init__(self):
        self.scalars = []

    def report_scalar(self, title, series, value, iteration):
        self.scalars.append((title, series, value, iteration))


class _FakeTask:
    """Dublê mínimo da Task do ClearML (sem rede)."""

    init_calls: ClassVar[list] = []
    instances: ClassVar[list] = []

    def __init__(self, project_name=None, task_name=None):
        self.id = "task-fake-123"
        self.project_name = project_name
        self.task_name = task_name
        self.connected: dict = {}
        self.artifacts: list = []
        self._logger = _FakeLogger()
        _FakeTask.instances.append(self)

    @classmethod
    def init(cls, project_name=None, task_name=None, **kwargs):
        assert kwargs["output_uri"] is True
        cls.init_calls.append((project_name, task_name))
        return cls(project_name=project_name, task_name=task_name)

    def connect(self, config, name=None):
        self.connected[name] = config

    def get_logger(self):
        return self._logger

    def upload_artifact(self, name, artifact_object):
        self.artifacts.append(name)


class _FakeOutputModel:
    """Dublê do OutputModel; guarda escalares, metadados e tags recebidos."""

    instances: ClassVar[list] = []

    def __init__(self, task=None, name=None, framework=None, tags=None, **kwargs):
        self.id = "model-fake-456"
        self.task = task
        self.name = name
        self.framework = framework
        self.tags = list(tags or [])
        self.weights = None
        self.scalars = []
        self.metadata: dict = {}
        self.base_model_id = kwargs.get("base_model_id")
        _FakeOutputModel.instances.append(self)

    def update_weights(self, weights_filename, async_enable):
        assert async_enable is False
        self.weights = weights_filename
        return "https://files.example.invalid/modelo"

    def report_scalar(self, title, series, value, iteration):
        self.scalars.append((title, series, value, iteration))

    def set_metadata(self, key, value, v_type=None):
        self.metadata[key] = value


@pytest.fixture
def modelo_fake(monkeypatch, tmp_path):
    """Instala os dublês e devolve o caminho de um modelo existente."""
    _FakeTask.init_calls.clear()
    _FakeTask.instances.clear()
    _FakeOutputModel.instances.clear()
    monkeypatch.setattr("clearml.Task", _FakeTask)
    monkeypatch.setattr("clearml.OutputModel", _FakeOutputModel)
    caminho = tmp_path / "best_model_recomendacao_otimizado.keras"
    caminho.write_bytes(b"pesos-falsos")
    return caminho


def _params() -> dict:
    return {"base": "sc_base_01", "top_k": 7, "seed": 42}


def _metricas() -> dict:
    # Métricas ilustrativas do holdout + um detalhe que NÃO deve ir ao modelo.
    return {
        "ndcg@7": 0.0541,
        "hit_rate@7": 0.0962,
        "map@7": 0.0409,
        "ganho_ndcg_sobre_populares": 3.63,
        "alpha": 0.0,
        "ndcg_neumf_puro": 0.0457,
    }


def test_resumo_do_campeao_e_publicado_no_modelo(modelo_fake):
    task_id = clearml_tracking.log_final_model_to_clearml(
        params=_params(), metrics=_metricas(), model_path=modelo_fake
    )
    assert task_id == "task-fake-123"
    assert len(_FakeOutputModel.instances) == 1
    modelo = _FakeOutputModel.instances[0]
    series = {s for _, s, _, _ in modelo.scalars}
    assert series == set(clearml_tracking.CHAMPION_SUMMARY_METRICS)
    # O título explicita o conjunto de avaliação (holdout leave-last-out).
    assert {t for t, _, _, _ in modelo.scalars} == {
        clearml_tracking.CHAMPION_SCALARS_TITLE
    }


def test_id_da_versao_do_modelo_e_registrado(modelo_fake, capsys):
    clearml_tracking.log_final_model_to_clearml(
        params=_params(), metrics=_metricas(), model_path=modelo_fake
    )
    # O ID da versão no Registry é impresso para rastreabilidade (linhagem Task→Model).
    saida = capsys.readouterr().out
    assert "model_id=model-fake-456" in saida


def test_detalhes_completos_permanecem_na_task(modelo_fake):
    clearml_tracking.log_final_model_to_clearml(
        params=_params(), metrics=_metricas(), model_path=modelo_fake
    )
    task = _FakeTask.instances[0]
    series_task = {s for _, s, _, _ in task.get_logger().scalars}
    assert "ndcg_neumf_puro" in series_task  # detalhe só na task
    assert series_task != set(clearml_tracking.CHAMPION_SUMMARY_METRICS)


def test_metadados_de_rastreabilidade_no_modelo(modelo_fake):
    clearml_tracking.log_final_model_to_clearml(
        params=_params(), metrics=_metricas(), model_path=modelo_fake
    )
    modelo = _FakeOutputModel.instances[0]
    assert modelo.metadata["base"] == "sc_base_01"
    assert modelo.metadata["top_k"] == "7"
    assert modelo.metadata["seed"] == "42"
    assert modelo.metadata["alpha"] == "0.0"
    assert len(modelo.metadata["artifact_version"]) == 12
    assert "leave-last-out" in modelo.metadata["holdout"]
    assert clearml_tracking.CHAMPION_TAG in modelo.tags


def test_falha_de_logging_nao_quebra_o_treino(monkeypatch, tmp_path):
    class _TarefaQueFalha:
        @staticmethod
        def init(*args, **kwargs):
            raise RuntimeError("sem credenciais")

    monkeypatch.setattr("clearml.Task", _TarefaQueFalha)
    caminho = tmp_path / "modelo.keras"
    caminho.write_bytes(b"x")
    resultado = clearml_tracking.log_final_model_to_clearml(
        params=_params(), metrics=_metricas(), model_path=caminho
    )
    assert resultado is None  # não levantou exceção (não-bloqueante)


def test_uma_execucao_nao_cria_duplicatas_nem_sobrescreve(modelo_fake):
    clearml_tracking.log_final_model_to_clearml(
        params=_params(), metrics=_metricas(), model_path=modelo_fake
    )
    # Um único modelo por execução.
    assert len(_FakeOutputModel.instances) == 1
    # E nunca sobrescreve um modelo existente (sem base_model_id).
    assert _FakeOutputModel.instances[0].base_model_id is None
