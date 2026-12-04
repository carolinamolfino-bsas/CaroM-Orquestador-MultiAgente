"""Configuración del orquestador (validada con Pydantic y leída del .env). Repo autocontenido."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, SecretStr


class MissingAPIKeyError(ValueError):
    """Falta la API key del proveedor elegido."""


class Proveedor(StrEnum):
    OLLAMA = "ollama"        # local y gratis (default)
    GROQ = "groq"            # remoto, con plan gratuito (API compatible con OpenAI)
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


MODELOS_POR_DEFECTO = {
    Proveedor.OLLAMA: "qwen2.5:7b",   # soporta tool calling
    Proveedor.GROQ: "openai/gpt-oss-120b",  # tool calling y structured outputs (modelo de producción de Groq)
    Proveedor.OPENAI: "gpt-4o-mini",
    Proveedor.ANTHROPIC: "claude-haiku-4-5",
}
_KEY_ENV = {Proveedor.GROQ: "GROQ_API_KEY", Proveedor.OPENAI: "OPENAI_API_KEY",
            Proveedor.ANTHROPIC: "ANTHROPIC_API_KEY"}
GROQ_URL = "https://api.groq.com/openai/v1"


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proveedor: Proveedor = Proveedor.OLLAMA
    modelo: str = Field(min_length=1)
    temperatura: float = Field(default=0.0, ge=0, le=1)
    api_key: SecretStr | None = None
    ollama_url: str = "http://localhost:11434"
    ollama_num_ctx: int = Field(default=8192, ge=2048, le=131072,
                                description="Contexto de Ollama (el default de 2048 se queda corto)")
    db_path: Path = Path("data/tienda.db")
    # Error común "Supervisor infinito": techos explícitos que garantizan que el grafo termina.
    max_pasos: int = Field(default=8, ge=2, le=30,
                           description="Decisiones del supervisor por pregunta; al llegar, va a la síntesis")
    max_actuaciones_por_agente: int = Field(default=3, ge=1, le=10,
                                            description="Veces que puede intervenir cada especialista")
    max_reintentos_validacion: int = Field(default=1, ge=0, le=5,
                                           description="Síntesis rechazadas por la rúbrica antes de cerrar con aviso")
    max_herramientas_especialista: int = Field(
        default=10, ge=2, le=25,
        description="Llamadas a herramientas que puede hacer cada especialista en una intervención")

    @property
    def recursion_limit_especialista(self) -> int:
        """Techo del ciclo ReAct interno. LangGraph cuenta PASOS del grafo, no herramientas:
        cada herramienta son 2 pasos (modelo + herramienta), más la respuesta final y un margen."""
        return 2 * self.max_herramientas_especialista + 3

    @property
    def recursion_limit_grafo(self) -> int:
        """Techo del grafo principal: holgado respecto de max_pasos (que corta antes)."""
        return 4 * (self.max_pasos + self.max_reintentos_validacion + 2)

    def require_api_key(self) -> str | None:
        if self.proveedor is Proveedor.OLLAMA:
            return None
        if self.api_key is None:
            raise MissingAPIKeyError(
                f"Falta {_KEY_ENV[self.proveedor]} para LLM_PROVIDER={self.proveedor}. "
                "Cargala en el .env o usá LLM_PROVIDER=ollama (local y gratis)."
            )
        return self.api_key.get_secret_value()

    @classmethod
    def from_env(cls, proveedor: str | None = None, modelo: str | None = None) -> Settings:
        """Lee el .env. `proveedor` y `modelo` (por ejemplo, de la línea de comandos) tienen prioridad.

        Si se elige el proveedor desde afuera y no se da modelo, se usa el modelo por
        defecto de ESE proveedor (y no el LLM_MODEL del .env, que puede ser de otro).
        """
        elegido = Proveedor((proveedor or os.getenv("LLM_PROVIDER") or "ollama").lower())
        key = os.getenv(_KEY_ENV[elegido]) if elegido in _KEY_ENV else None
        modelo_env = None if proveedor else os.getenv("LLM_MODEL")
        data: dict = {
            "proveedor": elegido,
            "modelo": modelo or modelo_env or MODELOS_POR_DEFECTO[elegido],
            "api_key": SecretStr(key) if key else None,
        }
        for env, campo in (
            ("LLM_TEMPERATURE", "temperatura"),
            ("OLLAMA_URL", "ollama_url"),
            ("OLLAMA_NUM_CTX", "ollama_num_ctx"),
            ("DB_PATH", "db_path"),
            ("MAX_PASOS", "max_pasos"),
            ("MAX_ACTUACIONES_POR_AGENTE", "max_actuaciones_por_agente"),
            ("MAX_REINTENTOS_VALIDACION", "max_reintentos_validacion"),
            ("MAX_HERRAMIENTAS_ESPECIALISTA", "max_herramientas_especialista"),
        ):
            if (valor := os.getenv(env)) not in (None, ""):
                data[campo] = valor
        return cls(**data)


def build_llm(settings: Settings) -> BaseChatModel:
    """Crea el chat model. El mismo modelo cumple los cuatro roles, cada uno con su prompt."""
    key = settings.require_api_key()
    if settings.proveedor is Proveedor.OLLAMA:
        from langchain_ollama import ChatOllama

        # num_predict: techo de tokens por respuesta. Si el modelo local entra en un bucle
        # (repite lo mismo sin parar), corta enseguida en vez de dejar la PC trabajando minutos.
        return ChatOllama(model=settings.modelo, temperature=settings.temperatura,
                          base_url=settings.ollama_url, num_ctx=settings.ollama_num_ctx, num_predict=1024)
    if settings.proveedor in (Proveedor.OPENAI, Proveedor.GROQ):
        from langchain_openai import ChatOpenAI

        # Groq expone una API compatible con OpenAI: mismo cliente, otra URL base.
        # max_retries: reintenta solo ante límites de uso (429) o cortes momentáneos del servicio.
        base_url = GROQ_URL if settings.proveedor is Proveedor.GROQ else None
        return ChatOpenAI(model=settings.modelo, temperature=settings.temperatura,
                          api_key=SecretStr(key or ""), base_url=base_url, max_retries=4)
    from langchain_anthropic import ChatAnthropic

    # La API de Anthropic (2026-10-21) ya no acepta temperature: se usa la del modelo.
    return ChatAnthropic(model_name=settings.modelo, api_key=SecretStr(key or ""),
                         timeout=None, stop=None)
