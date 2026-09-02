"""Tests del Agente Verificador.

Contrasta cada dato contra el texto **completo** del paper, no contra las
páginas que el dato cita: desde que el Extractor elige como cita las páginas
que contienen el dato, comprobarlo contra ellas saldría verificado siempre.

Es una función pura sobre `extraction` más el texto del store, así que se le
pueden dar afirmaciones inventadas a mano. Ninguno llama al LLM: el verificador
tampoco lo hace, a propósito.
"""
from src.agents.extractor import ExtractionResult, SourcedItem
from src.agents.verifier import (
    ClaimVerification,
    VerificationResult,
    VerificationStatus,
    run_verifier,
    verify_claim,
)
from src.vectorstore.chroma_store import RetrievedChunk

PAGINA_6 = (
    "Inference time is about 5 ms for LightDepth U-Net and 22 ms for LightDepth DPT "
    "on a NVIDIA GeForce RTX 3090. We evaluate on C3VD with MAE 4.37 and RMSE 6.31."
)
PAGINA_7 = "Table 5 reports the ablation with MAE 6.05 and MedAE 4.95 on C3VD."
PAPER = f"{PAGINA_6}\n{PAGINA_7}"


def item(valor: str, *paginas: int) -> SourcedItem:
    """Un dato extraído con las páginas que lo respaldan."""
    return SourcedItem(value=valor, pages=paginas or (6,))


def make_extraction(**overrides) -> ExtractionResult:
    """ExtractionResult vacío salvo lo que pida el test."""
    campos = {
        "research_question": None,
        "methodology": None,
        "dataset": None,
        "code_availability": None,
        "result_variation": None,
        "compute_infrastructure": None,
        "metrics": [],
        "results": [],
        "hyperparameters": [],
    }
    campos.update(overrides)
    return ExtractionResult(paper_id="prueba", **campos)


class FakeStore:
    """Devuelve el texto que se le diga para cada página."""

    def __init__(self, por_pagina: dict[int, str] | None = None):
        self._por_pagina = por_pagina if por_pagina is not None else {6: PAGINA_6, 7: PAGINA_7}
        self.page_calls: list[tuple] = []

    def get_by_pages(self, paper_id: str, pages, include_references: bool = False):
        """Devuelve un chunk por cada página pedida que tenga texto."""
        self.page_calls.append((paper_id, tuple(pages), include_references))
        return [
            RetrievedChunk(text=self._por_pagina[p], paper_id=paper_id, page=p, score=0.0)
            for p in pages
            if p in self._por_pagina
        ]


def run(extraction: ExtractionResult, store: FakeStore | None = None) -> VerificationResult:
    """Ejecuta el nodo y devuelve solo el resultado de verificación."""
    estado = {
        "paper_id": extraction.paper_id,
        "extraction": extraction,
        "evaluation": None,
        "summary": None,
        "verification": None,
    }
    return run_verifier(estado, vector_store=store or FakeStore())["verification"]


# --- veredicto de una afirmación ----------------------------------------------


def test_a_claim_whose_figures_are_in_the_paper_is_verified() -> None:
    resultado = verify_claim("compute_infrastructure", item("Se usó una RTX 3090."), PAPER)

    assert resultado.status == VerificationStatus.VERIFICADO
    assert resultado.pages == (6,)


def test_an_invented_figure_is_flagged() -> None:
    """El fallo que importa: una cifra que no está en ninguna parte del paper,
    citada con número de página como si lo estuviera."""
    resultado = verify_claim("metrics", item("El MAE reportado es 9.99."), PAPER)

    assert resultado.status == VerificationStatus.SOSPECHOSO
    assert resultado.unsupported == ("9.99",)
    assert "9.99" in resultado.justification


def test_a_figure_from_another_page_is_not_flagged() -> None:
    """La razón de comprobar contra el paper entero: un dato puede venir de
    una página distinta a la primera que se citó y seguir siendo real. Antes
    esto salía como inventado."""
    resultado = verify_claim("metrics", item("El MAE de la ablación es 6.05.", 7), PAPER)

    assert resultado.status == VerificationStatus.VERIFICADO


def test_prose_without_figures_is_reported_as_not_verifiable() -> None:
    """No es un aprobado: es reconocer que esta comprobación no llega ahí."""
    resultado = verify_claim("methodology", item("El método propuesto es novedoso."), PAPER)

    assert resultado.status == VerificationStatus.NO_VERIFICABLE


def test_a_paper_with_no_indexed_text_is_suspicious() -> None:
    """Sin texto contra el que contrastar no se puede dar nada por bueno."""
    resultado = verify_claim("dataset", item("C3VD y EndoMapper."), "")

    assert resultado.status == VerificationStatus.SOSPECHOSO


def test_thousand_separators_do_not_count_as_invented_figures() -> None:
    """El modelo escribe 7.200 donde el paper pone 7,200: es la misma cifra,
    y sin contemplarlo saldría como inventada."""
    resultado = verify_claim("dataset", item("Usa 7.200 imágenes."), "We use 7,200 images.")

    assert resultado.status == VerificationStatus.VERIFICADO


def test_numbers_run_together_in_a_pdf_table_are_still_found() -> None:
    """Regresión de un falso positivo real.

    Al extraer una tabla de un PDF las cifras salen pegadas: "3.722.59" son
    en realidad 3.72 y 2.59. La primera versión normalizaba el texto fuente
    quitando lo que parecía un separador de millar, lo convertía en "3722.59"
    y acusaba de inventado un dato que estaba en la página.
    """
    tabla = "Depth MAE MedAE RMSE. LightDepth U-Net (TTR) 3.722.59 5.43 0.1060"

    resultado = verify_claim("metrics", item("El MAE con TTR es 3.72."), tabla)

    assert resultado.status == VerificationStatus.VERIFICADO


def test_the_comparison_against_the_paper_is_case_insensitive() -> None:
    resultado = verify_claim("dataset", item("Usa C3VD."), "we evaluate on c3vd.")

    assert resultado.status == VerificationStatus.VERIFICADO


def test_the_justification_names_the_pages_cited_by_the_datum() -> None:
    """El informe necesita poder decir dónde mirar, no solo que cuadra."""
    resultado = verify_claim("metrics", item("MAE 4.37 y MAE 6.05.", 6, 7), PAPER)

    assert "6, 7" in resultado.justification


# --- recorrido de la extracción -----------------------------------------------


def test_every_sourced_item_is_verified_including_the_lists() -> None:
    extraction = make_extraction(
        compute_infrastructure=item("RTX 3090"),
        metrics=[item("MAE 4.37"), item("RMSE 6.31")],
    )

    resultado = run(extraction)

    assert [c.item for c in resultado.claims] == [
        "compute_infrastructure",
        "metrics",
        "metrics",
    ]


def test_fields_the_extractor_left_empty_are_not_verified() -> None:
    """No hay nada que contrastar en un campo que el paper no reporta."""
    resultado = run(make_extraction())

    assert resultado.claims == []
    assert resultado.is_clean is True


def test_an_empty_extraction_does_not_read_the_paper() -> None:
    """Releer el paper entero para no verificar nada sería trabajo tirado."""
    store = FakeStore()

    run(make_extraction(), store)

    assert store.page_calls == []


def test_the_paper_is_read_once_for_all_the_claims() -> None:
    """La alternativa era releerlo entero una vez por dato."""
    extraction = make_extraction(
        compute_infrastructure=item("RTX 3090"),
        metrics=[item("MAE 4.37"), item("RMSE 6.31")],
    )
    store = FakeStore()

    run(extraction, store)

    assert len(store.page_calls) == 1


def test_the_bibliography_is_included_when_reading_the_whole_paper() -> None:
    """Aquí no se busca qué página respalda un dato, sino si la cifra existe
    en el documento: una que solo saliera en la bibliografía tampoco sería
    inventada."""
    store = FakeStore()

    run(make_extraction(compute_infrastructure=item("RTX 3090")), store)

    assert store.page_calls[0][2] is True


def test_the_report_separates_verified_from_suspicious() -> None:
    extraction = make_extraction(
        compute_infrastructure=item("RTX 3090"),
        metrics=[item("MAE 9.99")],
    )

    resultado = run(extraction)

    assert [c.item for c in resultado.verified] == ["compute_infrastructure"]
    assert [c.item for c in resultado.suspicious] == ["metrics"]
    assert resultado.is_clean is False


def test_a_result_with_only_unverifiable_claims_is_still_clean() -> None:
    """No verificable no es sospechoso: no se acusa de inventar algo que
    simplemente no se ha podido comprobar."""
    resultado = run(make_extraction(methodology=item("Un método novedoso.")))

    assert resultado.claims[0].status == VerificationStatus.NO_VERIFICABLE
    assert resultado.is_clean is True


def test_the_paper_id_is_propagated() -> None:
    assert run(make_extraction()).paper_id == "prueba"


def test_a_claim_verification_keeps_what_is_missing_for_the_report() -> None:
    """El informe necesita poder decir *qué* dato no cuadra, no solo que algo
    falla."""
    verificacion = ClaimVerification(
        item="metrics",
        status=VerificationStatus.SOSPECHOSO,
        pages=(6,),
        justification="...",
        unsupported=("9.99",),
    )

    assert verificacion.unsupported == ("9.99",)
    assert verificacion.page == 6
