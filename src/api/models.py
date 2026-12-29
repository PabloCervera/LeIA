"""Modelos de entrada y salida de la API HTTP: el contrato público del sistema.
Viven aparte de los dataclasses internos a propósito, para que reorganizar algo
por dentro no cambie en silencio lo que ven quienes consumen la API.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from src.vectorstore.chroma_store import DEFAULT_TOP_K


class PaperSummaryOut(BaseModel):
    """Un paper de la biblioteca, tal y como lo ve quien consulta la API."""

    paper_id: str = Field(description="Identificador con el que se ingestó")
    title: str = Field(description="Título extraído del PDF; vacío si no se pudo")
    pages: int = Field(description="Páginas con texto extraíble")


class InjectionFindingOut(BaseModel):
    """Texto del paper que parece dirigido al modelo en vez de al lector.

    Se expone en la API por el mismo motivo que en el CLI y en la interfaz: es
    un aviso, no un bloqueo, y quien consume la respuesta necesita poder
    decidir si se fía del informe.
    """

    kind: str = Field(description="Tipo de patrón detectado")
    page: int = Field(description="Página donde aparece; 0 si no se sabe")
    excerpt: str = Field(description="El texto encontrado, para juzgarlo a ojo")


class PaperDetailOut(BaseModel):
    """Ficha de un paper: lo que hay indexado y si es de fiar."""

    paper_id: str
    title: str
    pages: int
    chunks: int = Field(description="Fragmentos indexados en la base vectorial")
    analyzed: bool = Field(
        description="Si tiene una extracción guardada y al día. Si es false, "
        "pedir una comparación obliga antes a analizarlo."
    )
    injection_findings: list[InjectionFindingOut] = Field(
        default_factory=list,
        description="Vacío en la inmensa mayoría de papers. Si trae algo, el "
        "informe de este paper puede estar manipulado desde el propio PDF.",
    )


class AskIn(BaseModel):
    """Una pregunta a la biblioteca, a uno, a varios o a todos los papers."""

    # Se recorta antes de validar la longitud: con `min_length` a secas, una
    # pregunta de solo espacios pasa el filtro y llega a gastar una llamada de
    # pago que ya se sabe que no puede responder nada. Es el mismo criterio por
    # el que `answer_question` corta sin llamar al modelo cuando no recupera
    # contexto.
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        max_length=1000,
        description="La pregunta, en lenguaje natural. Puede ir en español.",
    )
    paper_ids: list[str] | None = Field(
        default=None,
        description=(
            "A qué papers preguntar. Omitido o null, se pregunta a toda la "
            "biblioteca. Una lista vacía se rechaza: casi siempre significa que "
            "un filtro del cliente no encontró nada, y buscar entonces en todos "
            "los papers daría una respuesta plausible sacada de otro sitio."
        ),
    )
    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=20,
        description=(
            "Fragmentos a recuperar. Acotado a propósito: es el primer sitio "
            "donde quien llama elige un parámetro que dispara gasto de tokens."
        ),
    )
    include_references: bool = Field(
        default=False,
        description="Mirar también la bibliografía. Útil solo para preguntas "
        "sobre qué fuentes cita el propio paper.",
    )


class SourceOut(BaseModel):
    """Una página citada, con el texto real que la respalda.

    El extracto sale del fragmento recuperado, nunca de lo que el modelo diga
    que citó: es lo que permite comprobar la respuesta por cuenta propia.
    """

    paper_id: str
    page: int
    snippet: str
    cited: bool = Field(
        default=True,
        description="True si la respuesta se apoya en este fragmento (el modelo lo "
        "citó o contiene una cifra de la respuesta). False: se recuperó y se le "
        "dio al modelo, pero la respuesta no lo usa.",
    )


class UsageOut(BaseModel):
    """Lo que ha costado esta petición en llamadas y tokens."""

    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class AnswerOut(BaseModel):
    """Respuesta del RAG con sus fuentes y su coste."""

    question: str
    answer: str = Field(
        description="La respuesta tal cual la dio el modelo, sin retocar. La "
        "versión estructurada y verificable de las citas está en `sources`."
    )
    sources: list[SourceOut]
    is_refusal: bool = Field(
        description=(
            "True si la respuesta es, en el fondo, 'el paper no lo dice'. Se "
            "expone como campo y no se deja adivinar del texto porque es la "
            "distinción que decide si el dato sirve: una negativa larga y una "
            "respuesta buena se parecen mucho vistas como prosa."
        )
    )
    usage: UsageOut


class DeleteOut(BaseModel):
    """Lo que se borró al quitar un paper de la biblioteca."""

    paper_id: str
    chunks_deleted: int = Field(description="Fragmentos que se eliminaron del índice.")
    extraction_deleted: bool = Field(
        description="Si había una extracción guardada (de un --analyze previo) y se borró."
    )


class IngestOut(BaseModel):
    """Resultado de subir un PDF a la biblioteca."""

    paper_id: str = Field(description="Identificador con el que quedó guardado")
    title: str
    pages: int
    chunks_indexed: int
    injection_findings: list[InjectionFindingOut] = Field(
        default_factory=list,
        description="Se avisa ya al subir, antes de gastar cuota analizándolo.",
    )


class SourcedItemOut(BaseModel):
    """Un dato extraído del paper con las páginas que lo respaldan."""

    value: str
    pages: list[int] = Field(
        description="Todas las páginas cuyo texto contiene de verdad el dato, "
        "no solo la del fragmento más relevante."
    )
    estado: str = Field(
        default="reportado",
        description="reportado | negado. `negado` significa que el paper dice "
        "expresamente que no lo hace o no lo tiene; `value` es lo que dice.",
    )


class ChecklistItemOut(BaseModel):
    """Un criterio del checklist de reproducibilidad, evaluado."""

    item: str
    status: str = Field(description="cumple | parcial | no_cumple | no_aplica")
    justification: str
    pages: list[int] = Field(default_factory=list)


class ClaimVerificationOut(BaseModel):
    """Contraste de un dato extraído contra el texto del paper."""

    item: str
    status: str = Field(description="verificado | dudoso | sospechoso | no_verificable")
    pages: list[int] = Field(default_factory=list)
    justification: str
    unsupported: list[str] = Field(
        default_factory=list,
        description="Cifras o siglas del dato que no aparecen en el paper.",
    )
    doubtful: list[str] = Field(
        default_factory=list,
        description="Cifras que aparecen en el paper pero que no se pudieron "
        "confirmar (solo dentro de otra cifra, o sin su métrica al lado).",
    )


class AnalysisOut(BaseModel):
    """Informe completo de un paper: qué hace, si es reproducible y si cuadra."""

    paper_id: str
    overview: str
    strengths: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    fields: dict[str, SourcedItemOut | None] = Field(
        description="Los campos extraídos. `null` en los que el paper no reporta."
    )
    checklist: list[ChecklistItemOut] = Field(default_factory=list)
    score: str = Field(description='Criterios cumplidos, p. ej. "5 de 8"')
    verification: list[ClaimVerificationOut] = Field(default_factory=list)
    unparsed_groups: list[str] = Field(
        default_factory=list,
        description=(
            "Grupos cuya respuesta no cumplió el esquema. Si trae algo, esos "
            "campos salen vacíos por un fallo de formato del modelo, NO porque "
            "el paper calle. Distinguirlo es el motivo de que exista el campo."
        ),
    )
    injection_findings: list[InjectionFindingOut] = Field(default_factory=list)
    usage: UsageOut


class CompareIn(BaseModel):
    """Petición de comparación entre papers ya analizados."""

    paper_ids: list[str] = Field(
        min_length=2,
        max_length=10,
        description="Al menos dos: comparar uno consigo mismo no dice nada.",
    )


class CriterionRowOut(BaseModel):
    """Una fila de la tabla comparativa: un criterio en todos los papers."""

    item: str
    statuses: dict[str, str] = Field(description="paper_id -> estado del criterio")
    pages: dict[str, list[int]] = Field(default_factory=dict)
    is_distinctive: bool = Field(
        description="Solo uno de los papers lo cumple: es lo que lo diferencia."
    )
    nobody_meets: bool = Field(description="Ninguno lo cumple: hueco del campo.")


class ComparisonOut(BaseModel):
    """Comparación del checklist de reproducibilidad entre varios papers.

    No consume LLM: se apoya en las extracciones ya guardadas. Por eso no lleva
    `usage`, a diferencia de `/ask` y `/analyze`.
    """

    paper_ids: list[str]
    rows: list[CriterionRowOut]
    scores: dict[str, str] = Field(description='paper_id -> "5 de 8"')
    best_documented: str | None = Field(
        description="El paper con más criterios cumplidos, o null si hay empate."
    )


class HealthOut(BaseModel):
    """Estado del servicio.

    `llm_configured` se expone porque es la diferencia entre "la API está viva"
    y "la API puede responder preguntas": sin API key, la biblioteca se puede
    consultar pero preguntar y analizar devuelven 503. Que eso se sepa de
    antemano evita descubrirlo a base de errores.
    """

    status: str = Field(description='"ok" si el servicio responde')
    papers: int = Field(description="Papers ingestados")
    llm_configured: bool = Field(description="Si hay API key de Groq configurada")


class ErrorOut(BaseModel):
    """Forma única de todos los errores, para no tener que adivinar el formato."""

    detail: str = Field(description="Qué ha fallado, en una frase")
