"""Agente Verificador: último nodo del grafo. Busca cifras y siglas que el
modelo haya reportado y no aparezcan en ninguna parte del paper, que es la
fabricación de verdad, antes de que el informe llegue al usuario.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from src.agents.evidence import appears_in, extract_checkable
from src.agents.extractor import ExtractionResult, SourcedItem

if TYPE_CHECKING:
    from src.agents.state import GraphState

# Tope de páginas al releer un paper entero. Es un artículo científico, no un
# libro: 200 cubre cualquier caso realista con margen de sobra.
_MAX_PAGES = 200


class VerificationStatus(Enum):
    """Veredicto de una afirmación contrastada contra el paper.

    `NO_VERIFICABLE` no es un aprobado ni un suspenso: es reconocer que esta
    comprobación, que solo sabe de cifras y siglas, no tiene nada que agarrar
    en una afirmación escrita en prosa.
    """

    VERIFICADO = "verificado"
    SOSPECHOSO = "sospechoso"
    NO_VERIFICABLE = "no_verificable"


@dataclass
class ClaimVerification:
    """Resultado de contrastar un dato extraído contra el texto del paper."""

    item: str
    status: VerificationStatus
    pages: tuple[int, ...]
    justification: str
    unsupported: tuple[str, ...] = ()

    @property
    def page(self) -> int:
        """Página principal citada por el dato, para las líneas de informe."""
        return self.pages[0] if self.pages else 0


@dataclass
class VerificationResult:
    """Todas las afirmaciones del informe, ya contrastadas."""

    paper_id: str
    claims: list[ClaimVerification] = field(default_factory=list)

    @property
    def suspicious(self) -> list[ClaimVerification]:
        """Afirmaciones con cifras que no están en ninguna parte del paper."""
        return [c for c in self.claims if c.status == VerificationStatus.SOSPECHOSO]

    @property
    def verified(self) -> list[ClaimVerification]:
        """Afirmaciones cuyas cifras y siglas sí están en el paper."""
        return [c for c in self.claims if c.status == VerificationStatus.VERIFICADO]

    @property
    def is_clean(self) -> bool:
        """True si ninguna afirmación resultó sospechosa."""
        return not self.suspicious


def verify_claim(item: str, sourced: SourcedItem, paper_text: str) -> ClaimVerification:
    """Contrasta un dato contra el texto completo del paper.

    Se comprueba contra el paper entero y no contra las páginas que el dato
    cita, y eso es deliberado: desde que el Extractor elige como cita las
    páginas que contienen el dato, comprobarlo contra ellas sería circular --
    saldría verificado siempre, por construcción.

    Contra el documento completo la pregunta sigue teniendo respuesta útil y es
    más difícil de aprobar por accidente: una cifra que no aparece en ninguna
    página no la sacó de ahí el modelo, se la inventó.
    """
    if not paper_text.strip():
        return ClaimVerification(
            item=item,
            status=VerificationStatus.SOSPECHOSO,
            pages=sourced.pages,
            justification="No hay texto indexado del paper contra el que contrastar.",
        )

    tokens = extract_checkable(sourced.value)
    if not tokens:
        return ClaimVerification(
            item=item,
            status=VerificationStatus.NO_VERIFICABLE,
            pages=sourced.pages,
            justification="La afirmación no contiene cifras ni siglas que contrastar.",
        )

    faltan = tuple(t for t in tokens if not appears_in(t, paper_text))

    if faltan:
        return ClaimVerification(
            item=item,
            status=VerificationStatus.SOSPECHOSO,
            pages=sourced.pages,
            justification=f"No aparecen en ninguna página del paper: {', '.join(faltan)}.",
            unsupported=faltan,
        )

    citadas = ", ".join(str(p) for p in sourced.pages)
    return ClaimVerification(
        item=item,
        status=VerificationStatus.VERIFICADO,
        pages=sourced.pages,
        justification=f"Las {len(tokens)} cifras y siglas del dato están en el paper (pág. {citadas}).",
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


def _whole_paper_text(vector_store, paper_id: str) -> str:
    """Todo el texto indexado del paper, bibliografía incluida.

    Se incluyen las referencias a propósito: aquí no se busca qué página
    respalda un dato, sino si la cifra existe en el documento. Una que solo
    apareciera en la bibliografía tampoco sería inventada.
    """
    chunks = vector_store.get_by_pages(
        paper_id, list(range(1, _MAX_PAGES + 1)), include_references=True
    )
    return "\n".join(chunk.text for chunk in chunks)


def run_verifier(state: GraphState, vector_store) -> dict:
    """Último nodo del grafo: contrasta el informe contra el texto del paper.

    Necesita el store porque es el único que puede releer el paper, así que
    llega por `partial` igual que el Extractor. No llama al LLM: un verificador
    que preguntase a un modelo si otro modelo alucinó tendría el mismo problema
    que quiere resolver.
    """
    extraction: ExtractionResult = state["extraction"]
    resultado = VerificationResult(paper_id=extraction.paper_id)

    items = _sourced_items(extraction)
    if not items:
        return {"verification": resultado}

    # Un solo barrido del paper para todas las afirmaciones: la alternativa
    # era releerlo entero una vez por dato.
    paper_text = _whole_paper_text(vector_store, extraction.paper_id)

    for campo, sourced in items:
        resultado.claims.append(verify_claim(campo, sourced, paper_text))

    return {"verification": resultado}
