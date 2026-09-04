"""Qué partes de una afirmación se pueden contrastar contra el texto fuente y
en qué páginas aparecen. Lo usan el Extractor, para citar las páginas que de
verdad respaldan un dato, y el Verificador, para detectar cifras inventadas.
"""
from __future__ import annotations

import re

# Longitud mínima de un token comprobable. Por debajo hay demasiadas
# coincidencias casuales: "de", "el", "1" aparecen en cualquier página.
MIN_TOKEN_LENGTH = 3

# Cifras y siglas: lo único que sobrevive a que el paper esté en inglés y la
# respuesta en castellano. Es la misma regla que rige las anclas del dataset
# dorado, y por el mismo motivo.
_NUMERO = re.compile(r"\d+(?:[.,]\d+)*")
_SIGLA = re.compile(r"\b[A-Z][A-Za-z]*\d*[A-Z0-9][A-Za-z0-9-]*\b")

# Palabras que parecen siglas pero no distinguen nada: salen en cualquier
# paper de este dominio.
_RUIDO = frozenset({"NVIDIA", "GPU", "CPU", "RAM"})


def extract_checkable(texto: str) -> tuple[str, ...]:
    """Cifras y siglas de una afirmación, que es lo único comprobable sin LLM.

    Se ignoran a propósito las palabras corrientes: una afirmación en prosa no
    se puede contrastar comparando cadenas, y fingir que sí daría una falsa
    sensación de verificación.
    """
    tokens: list[str] = []
    for encontrado in _NUMERO.findall(texto) + _SIGLA.findall(texto):
        limpio = encontrado.strip(".,;:")
        if len(limpio) < MIN_TOKEN_LENGTH or limpio.upper() in _RUIDO:
            continue
        if limpio not in tokens:
            tokens.append(limpio)
    return tuple(tokens)


def _variants(token: str) -> set[str]:
    """Formas en que la misma cifra puede aparecer escrita.

    El modelo escribe "7.200" donde el paper pone "7,200": es la misma cifra y
    sin contemplarlo saldría como inventada. Se generan variantes del token en
    vez de reescribir el texto fuente, porque tocar la fuente rompía casos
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


def appears_in(token: str, source_text: str) -> bool:
    """True si el token, en alguna de sus formas, está en el texto fuente."""
    fuente = source_text.lower()
    return any(variante in fuente for variante in _variants(token))


def supporting_pages(value: str, text_by_page: dict[int, str]) -> tuple[int, ...]:
    """Páginas cuyo texto respalda de verdad la afirmación, en orden.

    Devuelve solo aquellas en las que aparece alguna cifra o sigla del dato.
    Es lo que convierte la cita en verificable: antes se citaba la página del
    fragmento más relevante, y una respuesta que mezcla varias páginas acababa
    señalando una que no contenía el dato.

    Devuelve vacío cuando no hay nada que comprobar (prosa sin cifras) o
    cuando ninguna página lo respalda; quien llame decide qué hacer con eso.
    """
    tokens = extract_checkable(value)
    if not tokens:
        return ()

    # Las cifras mandan sobre las siglas. Una sigla como "MAE" es una etiqueta
    # de categoría y sale en media docena de páginas, así que bastaba con ella
    # para que cualquier página pareciese respaldar el dato. Un número concreto
    # sí señala un sitio. Las siglas solo deciden cuando no hay ninguna cifra.
    discriminantes = [t for t in tokens if any(c.isdigit() for c in t)] or list(tokens)
    discriminantes = _drop_ubiquitous(discriminantes, text_by_page) or discriminantes

    return tuple(
        pagina
        for pagina in sorted(text_by_page)
        if any(appears_in(token, text_by_page[pagina]) for token in discriminantes)
    )


def _drop_ubiquitous(tokens: list[str], text_by_page: dict[int, str]) -> list[str]:
    """Descarta los tokens que están en todas las páginas candidatas.

    Un token presente en todas no ayuda a elegir entre ellas, y arrastra la
    cita hacia "media docena de páginas", que es tanto como no citar. El caso
    real: la respuesta sobre metodología se apoyaba en "LightDepth" —el nombre
    del propio método, presente en 8 de las 11 páginas del paper— y citaba 5.

    No hace falta leer el documento entero para saberlo: basta con mirar si el
    token distingue *dentro del conjunto candidato*, que es la única decisión
    que hay que tomar aquí.

    Devuelve vacío si todos resultan ubicuos; quien llama se queda entonces
    con la lista original, porque no citar nada sería peor que citar de más.
    """
    if len(text_by_page) < 2:
        return tokens
    return [
        token
        for token in tokens
        if not all(appears_in(token, texto) for texto in text_by_page.values())
    ]
