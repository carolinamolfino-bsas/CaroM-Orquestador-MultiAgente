"""Modelos falsos para probar el grafo completo sin red ni API keys."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field

_contador = {"n": 0}


def llamar(herramienta: str, **args: Any) -> AIMessage:
    """Respuesta del modelo que pide UNA herramienta."""
    _contador["n"] += 1
    return AIMessage(content="", tool_calls=[
        {"name": herramienta, "args": args, "id": f"call_{herramienta}_{_contador['n']}"}])


def responder(texto: str) -> AIMessage:
    return AIMessage(content=texto)


class FakeToolModel(BaseChatModel):
    """Devuelve las respuestas del guion en orden y registra lo que recibe.

    Cada elemento del guion es un AIMessage, una Exception (se lanza) o una
    función que recibe los mensajes y devuelve un AIMessage.
    """

    guion: list[Any]
    registro: dict = Field(default_factory=lambda: {"llamadas": 0, "mensajes": [], "tools": []})

    @property
    def _llm_type(self) -> str:
        return "fake-tool-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeToolModel:  # type: ignore[override]
        self.registro["tools"] = [getattr(t, "name", str(t)) for t in tools]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kw: Any) -> ChatResult:
        i = self.registro["llamadas"]
        self.registro["llamadas"] += 1
        self.registro["mensajes"].append(list(messages))
        paso = self.guion[min(i, len(self.guion) - 1)]
        if isinstance(paso, Exception):
            raise paso
        mensaje: AIMessage = paso(messages) if isinstance(paso, Callable) else paso  # type: ignore[arg-type]
        return ChatResult(generations=[ChatGeneration(message=mensaje.model_copy(deep=True))])


class FakeSupervisor(BaseChatModel):
    """Supervisor con salida estructurada guionada (DecisionSupervisor, dict o Exception)."""

    decisiones: list[Any]
    registro: dict = Field(default_factory=lambda: {"llamadas": 0, "mensajes": []})

    @property
    def _llm_type(self) -> str:
        return "fake-supervisor"

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kw: Any) -> ChatResult:  # pragma: no cover - sólo se usa la salida estructurada
        raise NotImplementedError

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:  # type: ignore[override]
        def decidir(mensajes: list[BaseMessage]) -> Any:
            i = self.registro["llamadas"]
            self.registro["llamadas"] += 1
            self.registro["mensajes"].append(list(mensajes))
            paso = self.decisiones[min(i, len(self.decisiones) - 1)]
            if isinstance(paso, Exception):
                raise paso
            return schema.model_validate(paso) if isinstance(paso, dict) else paso

        return RunnableLambda(decidir)
