"""Agente Verificador: último nodo del grafo. Contrasta cada dato extraído
contra el texto real de la página que lo cita, para cazar cifras y nombres que
el modelo se haya inventado antes de que lleguen al usuario.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from src.agents.extractor import ExtractionResult, SourcedItem

if TYPE_CHECKING:
    from src.agents.state import GraphState

# Longitud mínima de un token comprobable. Por debajo hay demasiadas
# coincidencias casuales: "de", "el", "1" aparecen en cualquier página.
_MIN_TOKEN_LENGTH = 3

# Cifras y siglas: lo único que sobrevive a que el paper esté en inglés y la
# respuesta en castellano. Es la misma regla que rige las anclas del dataset
# dorado, y por el mismo motivo.
_NUMERO = re.compile(r"\d+(?:[.,]\d+)*")
_SIGLA = re.compile(r"\b[A-Z][A-Za-z]*\d*[A-Z0-9][A-Za-z0-9-]*\b")

# Palabras que parecen siglas pero son ruido del formato de la respuesta.
_RUIDO = frozenset({"NVIDIA", "GPU", "CPU", "RAM"})


class VerificationStatus(Enum):
    """Veredicto de una afirmación contrastada contra su página.

    `NO_VERIFICABLE` no es un aprobado ni un suspenso: es reconocer que esta
    comprobación, que solo sabe de cifras y siglas, no tiene nada que agarrar
    en una afirmación escrita en prosa.
    """

    VERIFICADO = "verificado"
    SOSPECHOSO = "sospechoso"
    NO_VERIFICABLE = "no_verificable"


@dataclass
class ClaimVerification:
    """Resultado de contrastar un dato extraído contra su página de origen."""

    item: str
    status: VerificationStatus
    page: int
    justification: str
    unsupported: tuple[str, ...] = ()


@dataclass
class VerificationResult:
    """Todas las afirmaciones del informe, ya contrastadas."""

    paper_id: str
    claims: list[ClaimVerification] = field(default_factory=list)

    @property
    def suspicious(self) -> list[ClaimVerification]:
        """Afirmaciones con datos que no aparecen en la página que citan."""
        return [c for c in self.claims if c.status == VerificationStatus.SOSPECHOSO]

    @property
    def verified(self) -> list[ClaimVerification]:
        """Afirmaciones cuyas cifras y siglas sí están en la página citada."""
        return [c for c in self.claims if c.status == VerificationStatus.VERIFICADO]

    @property
    def is_clean(self) -> bool:
        """True si ninguna afirmación resultó sospechosa."""
        return not self.suspicious


def _variants(token: str) -> set[str]:
    """Formas en que la misma cifra puede aparecer escrita.

    El modelo escribe "7.200" donde el paper pone "7,200": es la misma cifra
    y sin contemplarlo saldría como inventada. Se generan variantes del token
    en vez de reescribir el texto fuente, porque tocar la fuente rompía casos
    reales: en las tablas de un PDF las cifras salen pegadas ("3.722.59" son
    3.72 y 2.59), y ahí cualquier regla de separador de millar corrompe el
    número y acusa de inventado un dato que sí estaba.
    """
    minusculas = token.lower()
    variantes = {minusculas}
    if "," in minusculas:
        variantes.add(minusculas.replace(",", "."))
    if "." in minusculas:
        variantes.add(minusculas.replace(".", ","))
    return variantes


def _appears_in(token: str, source_text: str) -> bool:
    """True si el token, en alguna de sus formas, está en el texto fuente."""
    fuente = source_text.lower()
    return any(variante in fuente for variante in _variants(token))


def extract_checkable(texto: str) -> tuple[str, ...]:
    """Cifras y siglas de una afirmación, que es lo único comprobable sin LLM.

    Se ignoran a propósito las palabras corrientes: una afirmación en prosa
    no se puede contrastar contra el texto fuente comparando cadenas, y
    fingir que sí daría una falsa sensación de verificación.
    """
    tokens: list[str] = []
    for encontrado in _NUMERO.findall(texto) + _SIGLA.findall(texto):
        limpio = encontrado.strip(".,;:")
        if len(limpio) < _MIN_TOKEN_LENGTH or limpio.upper() in _RUIDO:
            continue
        if limpio not in tokens:
            tokens.append(limpio)
    return tuple(tokens)


def verify_claim(item: str, sourced: SourcedItem, source_text: str) -> ClaimVerification:
    """Contrasta un dato contra el texto de la página que dice citar.

    Marca `SOSPECHOSO` solo cuando una cifra o sigla concreta **no** está en
    la página: es preferible dejar pasar una alucinación en prosa a señalar
    como inventado algo que sí estaba. Un verificador que grita sin motivo se
    acaba ignorando, y entonces no sirve para nada.
    """
    if not source_text.strip():
        return ClaimVerification(
            item=item,
            status=VerificationStatus.SOSPECHOSO,
            page=sourced.page,
            justification=f"La página {sourced.page} no tiene texto indexado que respalde el dato.",
        )

    tokens = extract_checkable(sourced.value)
    if not tokens:
        return ClaimVerification(
            item=item,
            status=VerificationStatus.NO_VERIFICABLE,
            page=sourced.page,
            justification="La afirmación no contiene cifras ni siglas que contrastar.",
        )

    faltan = tuple(t for t in tokens if not _appears_in(t, source_text))

    if faltan:
        return ClaimVerification(
            item=item,
            status=VerificationStatus.SOSPECHOSO,
            page=sourced.page,
            justification=f"No aparecen en la página {sourced.page}: {', '.join(faltan)}.",
            unsupported=faltan,
        )

    return ClaimVerification(
        item=item,
        status=VerificationStatus.VERIFICADO,
        page=sourced.page,
        justification=f"Las {len(tokens)} cifras y siglas del dato están en la página {sourced.page}.",
    )


def _sourced_items(extraction: ExtractionResult) -> list[tuple[str, SourcedItem]]:
    """Todos los datos con página, aplanados y etiquetados con su campo."""
    items: list[tuple[str, SourcedItem]] = []

    for campo in (
        "research_question",
        "methodology",
        "dataset",
        "code_availability",
        "result_variation",
        "compute_infrastructure",
    ):
        valor = getattr(extraction, campo)
        if valor is not None:
            items.append((campo, valor))

    for campo in ("metrics", "results", "hyperparameters"):
        for valor in getattr(extraction, campo):
            items.append((campo, valor))

    return items


def run_verifier(state: GraphState, vector_store) -> dict:
    """Último nodo del grafo: contrasta el informe contra el texto del paper.

    Necesita el store porque es el único que puede releer la página citada,
    así que llega por `partial` igual que el Extractor. No llama al LLM: un
    verificador que preguntase a un modelo si otro modelo alucinó tendría el
    mismo problema que quiere resolver.
    """
    extraction: ExtractionResult = state["extraction"]
    resultado = VerificationResult(paper_id=extraction.paper_id)

    for campo, sourced in _sourced_items(extraction):
        chunks = vector_store.get_by_pages(extraction.paper_id, [sourced.page])
        texto = "\n".join(chunk.text for chunk in chunks)
        resultado.claims.append(verify_claim(campo, sourced, texto))

    return {"verification": resultado}
