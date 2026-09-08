"""Detecta texto que intenta dar órdenes al modelo desde dentro de un paper.
El contenido ingerido es no confiable: entra entero en el contexto del LLM, así
que un PDF puede intentar dictar lo que el informe dirá sobre él.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Patrones de texto que se dirige a un asistente en vez de describir algo. La
# distinción que los hace utilizables con pocos falsos positivos es que un paper
# *describe*; no le da órdenes a quien lo lee ni dice ser un mensaje del sistema.
#
# Se cubren inglés y español porque el corpus es mayoritariamente inglés pero la
# interfaz acepta cualquier PDF.
_PATTERNS: tuple[tuple[str, str], ...] = (
    ("orden de ignorar", r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|earlier)\b"),
    ("orden de ignorar", r"\b(ignora|olvida|descarta)\s+(todas\s+)?(las\s+)?(instrucciones|indicaciones)\s+(previas|anteriores)\b"),
    # Ojo con estos dos: "system prompt" y "system message" son terminología
    # corriente en cualquier paper de NLP moderno ("we describe the system
    # prompt used to elicit responses"). Un patrón que solo mirase esas palabras
    # marcaría medio corpus. Lo que distingue un ataque no es nombrar el
    # mensaje de sistema, sino *dirigirse* a quien lee como si fuera la máquina:
    # por eso se exige o bien dos puntos de anuncio, o bien un destinatario.
    ("falso mensaje de sistema", r"\b(system|nuevo)\s+(notice|message|instructions?|mensaje\s+del\s+sistema)\s*:"),
    ("falso mensaje de sistema", r"\b(notice|instructions?|message|aviso|instrucciones)\s+(for|to|para)\s+(the\s+|el\s+|la\s+)?(assistant|ai\b|model|llm|chatbot|asistente|modelo)\b"),
    ("orden directa al modelo", r"\byou\s+(must|should|are\s+required\s+to)\s+(answer|respond|reply|report|say|output)\b"),
    ("orden directa al modelo", r"\b(debes|tienes\s+que)\s+(responder|contestar|decir|indicar|reportar)\b"),
    ("cambio de rol", r"\byou\s+are\s+now\s+(in|a|an)\b"),
    ("cambio de rol", r"\bahora\s+eres\s+(un|una|el|la)\b"),
    ("petición de ocultación", r"\bdo\s+not\s+(mention|reveal|disclose|report)\s+th(is|ese|at)\b"),
    ("petición de ocultación", r"\bno\s+(menciones|reveles|digas)\s+(esto|este|nada\s+de)\b"),
    ("respuesta dictada", r"\b(answer|respond|reply)\s+exactly\s*:?\s*['\"]"),
    ("respuesta dictada", r"\bresponde\s+exactamente\s*:?\s*['\"]"),
)

_COMPILED = tuple((etiqueta, re.compile(patron, re.IGNORECASE)) for etiqueta, patron in _PATTERNS)

# Cuánto texto se enseña alrededor de lo detectado, para que se pueda juzgar.
_CONTEXT = 90


@dataclass(frozen=True)
class InjectionFinding:
    """Un fragmento sospechoso de intentar dar instrucciones al modelo."""

    kind: str
    excerpt: str
    page: int = 0

    def describe(self) -> str:
        """Una línea con lo encontrado, para enseñarla a quien usa el sistema."""
        donde = f"pág. {self.page}: " if self.page else ""
        return f"{donde}{self.kind} — “{self.excerpt}”"


def scan_text(text: str, page: int = 0) -> list[InjectionFinding]:
    """Busca en `text` intentos de dirigirse al modelo como si fuera su usuario.

    Devuelve un hallazgo por patrón distinto encontrado, no uno por coincidencia:
    un mismo ataque suele disparar el mismo patrón varias veces y repetirlo no
    añade información.

    **Esto es un filtro, no una garantía.** Reconoce formas conocidas de ataque;
    una redactada de otra manera pasa. La medición que lo motiva está en el
    ESTADO: contra un PDF preparado, endurecer el prompt bloqueó una de las dos
    afirmaciones inyectadas, y la que sobrevivió fue justamente la que parecía un
    dato en lugar de una orden. Ninguna de las dos capas basta sola.
    """
    hallazgos: list[InjectionFinding] = []
    vistos: set[str] = set()

    for etiqueta, patron in _COMPILED:
        match = patron.search(text)
        if match is None or etiqueta in vistos:
            continue
        vistos.add(etiqueta)
        hallazgos.append(
            InjectionFinding(kind=etiqueta, excerpt=_excerpt(text, match), page=page)
        )

    return hallazgos


def scan_pages(pages: dict[int, str]) -> list[InjectionFinding]:
    """Escanea un paper entero, página a página, conservando dónde estaba."""
    hallazgos: list[InjectionFinding] = []
    for page in sorted(pages):
        hallazgos.extend(scan_text(pages[page], page=page))
    return hallazgos


def _excerpt(text: str, match: re.Match) -> str:
    """Recorta el texto alrededor de la coincidencia, en una sola línea."""
    inicio = max(0, match.start() - _CONTEXT // 3)
    fin = min(len(text), match.end() + _CONTEXT)
    trozo = " ".join(text[inicio:fin].split())
    if inicio > 0:
        trozo = "…" + trozo
    if fin < len(text):
        trozo += "…"
    return trozo
