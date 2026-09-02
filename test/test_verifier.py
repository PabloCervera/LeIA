"""Tests del Agente Verificador.

Es una función pura sobre `extraction` más el texto del store, así que se le
pueden dar afirmaciones inventadas a mano. Ninguno llama al LLM: el verificador
tampoco lo hace, a propósito.
"""
from src.agents.extractor import ExtractionResult, SourcedItem
from src.agents.verifier import (
    ClaimVerification,
    VerificationResult,
    VerificationStatus,
    extract_checkable,
    run_verifier,
    verify_claim,
)
from src.vectorstore.chroma_store import RetrievedChunk

PAGINA_6 = (
    "Inference time is about 5 ms for LightDepth U-Net and 22 ms for LightDepth DPT "
    "on a NVIDIA GeForce RTX 3090. We evaluate on C3VD with MAE 4.37 and RMSE 6.31."
)


def item(valor: str, pagina: int = 6) -> SourcedItem:
    """Un dato extraído con su página."""
    return SourcedItem(value=valor, page=pagina)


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
        self._por_pagina = por_pagina or {6: PAGINA_6}
        self.page_calls: list[tuple] = []

    def get_by_pages(self, paper_id: str, pages, include_references: bool = False):
        """Devuelve un chunk por cada página pedida que tenga texto."""
        self.page_calls.append((paper_id, tuple(pages)))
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


# --- qué se considera comprobable ---------------------------------------------


def test_numbers_and_acronyms_are_checkable() -> None:
    """Es lo único que sobrevive a que el paper esté en inglés y la respuesta
    en castellano: la misma regla que las anclas del dataset dorado."""
    tokens = extract_checkable("Se usó una RTX 3090 con MAE de 4.37")

    assert "3090" in tokens
    assert "4.37" in tokens
    assert "RTX" in tokens


def test_ordinary_words_are_not_checkable() -> None:
    """Contrastar prosa comparando cadenas no verifica nada: fingir que sí
    daría una falsa sensación de comprobación."""
    assert extract_checkable("el paper propone un método novedoso") == ()


def test_very_short_tokens_are_ignored() -> None:
    """Un '1' suelto aparece en cualquier página: coincidiría por casualidad."""
    assert "1" not in extract_checkable("la figura 1 del paper")


def test_generic_hardware_words_are_not_treated_as_acronyms() -> None:
    """'GPU' aparece en cualquier paper de ML: no distingue nada."""
    assert extract_checkable("Se usó una GPU potente") == ()


def test_a_token_is_not_repeated() -> None:
    tokens = extract_checkable("MAE de 4.37 y MAE de 5.21")

    assert tokens.count("MAE") == 1


# --- veredicto de una afirmación ----------------------------------------------


def test_a_claim_whose_figures_are_on_the_page_is_verified() -> None:
    resultado = verify_claim("compute_infrastructure", item("Se usó una RTX 3090."), PAGINA_6)

    assert resultado.status == VerificationStatus.VERIFICADO
    assert resultado.page == 6


def test_an_invented_figure_is_flagged() -> None:
    """El fallo que importa: una cifra que no está en el paper, citada con
    número de página como si lo estuviera."""
    resultado = verify_claim("metrics", item("El MAE reportado es 9.99."), PAGINA_6)

    assert resultado.status == VerificationStatus.SOSPECHOSO
    assert resultado.unsupported == ("9.99",)
    assert "9.99" in resultado.justification


def test_prose_without_figures_is_reported_as_not_verifiable() -> None:
    """No es un aprobado: es reconocer que esta comprobación no llega ahí."""
    resultado = verify_claim("methodology", item("El método propuesto es novedoso."), PAGINA_6)

    assert resultado.status == VerificationStatus.NO_VERIFICABLE


def test_a_page_with_no_indexed_text_is_suspicious() -> None:
    """Citar una página de la que no hay nada indexado es, como mínimo, raro."""
    resultado = verify_claim("dataset", item("C3VD y EndoMapper."), "")

    assert resultado.status == VerificationStatus.SOSPECHOSO


def test_thousand_separators_do_not_count_as_invented_figures() -> None:
    """El modelo escribe 7.200 donde el paper pone 7,200: es la misma cifra,
    y sin normalizar saldría como inventada."""
    resultado = verify_claim("dataset", item("Usa 7.200 imágenes."), "We use 7,200 images for training.")

    assert resultado.status == VerificationStatus.VERIFICADO


def test_the_comparison_against_the_source_is_case_insensitive() -> None:
    """El paper puede escribir la sigla de otra forma que la respuesta."""
    resultado = verify_claim("dataset", item("Usa C3VD."), "we evaluate on c3vd.")

    assert resultado.status == VerificationStatus.VERIFICADO


def test_an_acronym_written_in_lowercase_is_not_checked() -> None:
    """Limitación consciente: la detección exige mayúscula, así que una sigla
    en minúsculas no se comprueba. Se prefiere dejar pasar algo a acusar de
    inventado un dato que sí estaba -- un verificador que grita sin motivo se
    acaba ignorando."""
    resultado = verify_claim("dataset", item("Usa c3vd."), "We evaluate on C3VD.")

    assert resultado.status == VerificationStatus.NO_VERIFICABLE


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


def test_the_verifier_reads_the_page_each_item_claims_to_cite() -> None:
    extraction = make_extraction(compute_infrastructure=item("RTX 3090", pagina=6))
    store = FakeStore()

    run(extraction, store)

    assert store.page_calls == [("prueba", (6,))]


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
        page=6,
        justification="...",
        unsupported=("9.99",),
    )

    assert verificacion.unsupported == ("9.99",)


def test_numbers_run_together_in_a_pdf_table_are_still_found() -> None:
    """Regresión de un falso positivo real.

    Al extraer una tabla de un PDF las cifras salen pegadas: "3.722.59" son
    en realidad 3.72 y 2.59. La primera versión normalizaba el texto fuente
    quitando lo que parecía un separador de millar, lo convertía en "3722.59"
    y acusaba de inventado un dato que estaba en la página.
    """
    tabla = "Depth MAE MedAE RMSE. LightDepth U-Net ResNet18 Light (TTR) 3.722.59 5.43 0.1060"

    resultado = verify_claim("metrics", item("El MAE con TTR es 3.72."), tabla)

    assert resultado.status == VerificationStatus.VERIFICADO


def test_a_figure_absent_from_the_cited_page_is_still_flagged() -> None:
    """El arreglo del falso positivo no puede dejar ciego al verificador:
    una cifra que de verdad no está tiene que seguir saltando."""
    tabla = "Depth MAE MedAE RMSE. LightDepth U-Net ResNet18 Light (TTR) 3.722.59 5.43 0.1060"

    resultado = verify_claim("metrics", item("El MAE es 9.99."), tabla)

    assert resultado.status == VerificationStatus.SOSPECHOSO
    assert resultado.unsupported == ("9.99",)
