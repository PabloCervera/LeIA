"""Esquemas Pydantic con los que se valida lo que el LLM devuelve al extraer.
Convierten el formato de respuesta de una petición en prosa ("escribe cada
apartado tras su etiqueta") en un contrato que se valida y que falla ruidoso.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, create_model

# Los tres estados en que puede estar un dato respecto a un paper:
#
#   reportado -- el paper aporta el dato.
#   negado    -- el paper dice EXPRESAMENTE que no existe o que no se hace
#                ("el código no se publicará").
#   ausente   -- el paper no dice nada. No es lo mismo que negarlo.
#
# Se separan porque el Agente Rigor decidía por la LONGITUD del texto extraído,
# y un texto largo que dijera "el código no se publicará" salía como `CUMPLE`,
# mientras que "NVIDIA GeForce RTX 3090" (corto, y correcto) salía `PARCIAL`.
# Con un estado explícito, la conclusión del informe no depende de cuánto
# escribió el modelo.
Estado = Literal["reportado", "negado", "ausente"]


class CampoExtraido(BaseModel):
    """Lo que el modelo dice de un campo: en qué estado está y, si procede, qué.

    `valor` es el dato cuando está reportado y lo que dice el paper cuando lo
    niega; en `ausente` va `null`. Las claves de más se ignoran.
    """

    model_config = ConfigDict(extra="ignore")

    estado: Estado
    valor: str | None = None


def model_for_fields(name: str, fields: tuple[str, ...]) -> type[BaseModel]:
    """Construye el modelo de validación de un grupo a partir de sus campos.

    Se genera desde `FieldGroup.fields` en vez de escribirlo a mano para que no
    haya dos listas de campos que mantener en paralelo -- el mismo criterio por
    el que las etiquetas del prompt usaban ya los nombres internos.

    Cada campo es **obligatorio pero anulable** (`CampoExtraido | None` sin valor
    por defecto), y esa combinación es justo lo que aporta la validación:

    - `{"dataset": null}` es válido y equivale a `ausente`.
    - `{"dataset": {"estado": "ausente", "valor": null}}` también.
    - `{}` es un error de validación: el modelo se saltó el campo.
    - `{"dataset": "Usa C3VD"}` TAMBIÉN es un error: una cadena suelta no dice en
      qué estado está el dato, y aceptarla devolvería en silencio el
      comportamiento que este esquema existe para evitar. El grupo se anota en
      `unparsed_groups` y se ve.

    El troceo por etiquetas no podía separar esos casos, y los juntaba siempre
    en el peor: un fallo de formato salía como un paper que no reporta nada.

    Las claves de más se ignoran: que el modelo añada algo que no se le pidió
    no invalida lo que sí trae.
    """
    definiciones = {campo: (CampoExtraido | None, ...) for campo in fields}
    return create_model(
        f"Extraccion_{name}",
        __config__=ConfigDict(extra="ignore"),
        **definiciones,
    )
