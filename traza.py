"""Traza de delegación: quién intervino, en qué orden, con qué herramientas y qué aportó."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from state import Contribucion

ETIQUETAS = {"supervisor": "Supervisor", "investigador": "Investigador", "analista": "Analista",
             "sintesis": "Síntesis", "validacion": "Validación"}


class Resultado(BaseModel):
    pregunta: str
    respuesta: str
    contribuciones: list[Contribucion]
    evidencia: dict[str, Any]
    pasos_supervisor: int
    rechazos_validacion: int
    validacion_ok: bool
    segundos: float
    modelo: str

    @property
    def recorrido(self) -> list[str]:
        """Nodos en el orden en que intervinieron (sin el supervisor)."""
        return [c.agente for c in self.contribuciones if c.agente != "supervisor"]

    @property
    def especialistas(self) -> list[str]:
        return [a for a in self.recorrido if a in ("investigador", "analista")]


def construir_resultado(estado: dict[str, Any], segundos: float, modelo: str) -> Resultado:
    contribuciones = estado["contribuciones"]
    ultima_validacion = next((c for c in reversed(contribuciones) if c.agente == "validacion"), None)
    return Resultado(
        pregunta=estado["pregunta"], respuesta=estado["respuesta_final"], contribuciones=contribuciones,
        evidencia=estado["evidencia"], pasos_supervisor=estado["pasos"],
        rechazos_validacion=estado["intentos_validacion"],
        validacion_ok=bool(ultima_validacion and ultima_validacion.ok),
        segundos=round(segundos, 2), modelo=modelo)


def a_log(r: Resultado) -> str:
    """Formato legible: cada paso de la delegación y la respuesta final."""
    lineas = [f'Usuario: "{r.pregunta}"']
    for i, c in enumerate(r.contribuciones, start=1):
        quien = ETIQUETAS[c.agente]
        if c.agente == "supervisor":
            lineas.append(f"[{i}] {quien} {c.contenido}")
            if c.instruccion:
                lineas.append(f'     Instrucción: "{c.instruccion}"')
        elif c.agente in ("investigador", "analista"):
            lineas.append(f"[{i}] {quien}{'' if c.ok else ' (con errores)'}")
            for h in c.herramientas:
                lineas.append(f"     → usa {h}")
            if c.evidencia:
                lineas.append(f"     Evidencia aportada: {', '.join(c.evidencia)}")
            lineas.append(f'     Concluye: "{c.contenido}"')
        elif c.agente == "sintesis":
            lineas.append(f"[{i}] {quien}: redacta la respuesta")
        else:
            lineas.append(f"[{i}] {quien}: {'✔' if c.ok else '✘'} {c.contenido}")
    lineas.append(f'Respuesta final: "{r.respuesta}"')
    lineas.append(f"({r.pasos_supervisor} decisiones del supervisor, {len(r.especialistas)} intervenciones "
                  f"de especialistas, {r.rechazos_validacion} rechazos de la validación, {r.segundos} s)")
    return "\n".join(lineas)


def tabla_contribuciones(r: Resultado) -> list[dict[str, str]]:
    """Quién aportó qué (para mostrar en el notebook)."""
    return [{"paso": str(i), "agente": ETIQUETAS[c.agente],
             "herramientas": ", ".join(h.split("(")[0] for h in c.herramientas),
             "evidencia": ", ".join(c.evidencia), "ok": "✔" if c.ok else "✘"}
            for i, c in enumerate(r.contribuciones, start=1)]
