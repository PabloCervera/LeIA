"""Esquemas Pydantic con los que se valida lo que el LLM devuelve al extraer.
Convierten el formato de respuesta de una petición en prosa ("escribe cada
apartado tras su etiqueta") en un contrato que se valida y que falla ruidoso.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, create_model


def model_for_fields(name: str, fields: tuple[str, ...]) -> type[BaseModel]:
    """Construye el modelo de validación de un grupo a partir de sus campos.

    Se genera desde `FieldGroup.fields` en vez de escribirlo a mano para que no
    haya dos listas de campos que mantener en paralelo -- el mismo criterio por
    el que las etiquetas del prompt usaban ya los nombres internos.

    Cada campo es **obligatorio pero anulable** (`str | None` sin valor por
    defecto), y esa combinación es justo lo que aporta la validación:

    - `{"dataset": null}` es válido y significa "el paper no lo reporta".
    - `{}` es un error de validación: el modelo se saltó el campo.

    El troceo por etiquetas no podía separar esos dos casos, y los juntaba
    siempre en el peor: un fallo de formato salía como un paper que no reporta
    nada. Aquí ausencia y negativa son cosas distintas por construcción.

    Las claves de más se ignoran: que el modelo añada algo que no se le pidió
    no invalida lo que sí trae.
    """
    definiciones = {campo: (str | None, ...) for campo in fields}
    return create_model(
        f"Extraccion_{name}",
        __config__=ConfigDict(extra="ignore"),
        **definiciones,
    )
