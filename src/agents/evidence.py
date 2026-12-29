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

# Plural de una sigla: todo mayúsculas/dígitos y una `s` minúscula al final
# ("GPUs", "CNNs", "MAEs"). Se distingue de una palabra con mayúscula inicial
# ("Adams", "Dubois") porque esas llevan minúsculas en medio.
_SIGLA_PLURAL = re.compile(r"^[A-Z0-9][A-Z0-9-]*[A-Z0-9]s$")


def _singular(token: str) -> str:
    """Quita la `s` del plural de una sigla; deja cualquier otro token igual.

    El modelo pluraliza ("2 RTX 3090 GPUs") donde el paper escribe la sigla en
    singular ("2 GPU-days"). Sin esto, `GPUs` se comprobaba tal cual, no estaba
    en el texto y el informe acusaba de inventado un dato correcto -- y lo
    peor de un falso positivo es que acostumbra a ignorar el aviso, que es
    justo lo que tiene que leerse cuando es verdadero. Pasaba además con el
    filtro de `_RUIDO`, que solo conocía "GPU": "GPUs" se colaba por él.
    Visto de verdad en LightGlue.

    Comprobar el singular no relaja nada que importe: si el paper dice "CNNs"
    contiene "CNN", así que la comparación por subcadena sigue acertando, y una
    sigla que no está en el paper en ninguna de las dos formas se sigue marcando.
    """
    return token[:-1] if _SIGLA_PLURAL.match(token) else token


# Enlace a un repositorio de código. Es un dato LITERAL: o el texto lo contiene o
# no, y para eso la búsqueda por significado es peor que una expresión regular.
# Un enlace a github.com mide casi nada en el espacio de embeddings frente al
# párrafo denso que lo rodea, y el recuperador no lo trae -- ni con top_k=20.
_ENLACE_REPOSITORIO = re.compile(
    r"(?:https?://)?(?:www\.)?"
    r"(?:github\.com|gitlab\.com|bitbucket\.org|huggingface\.co|[\w-]+\.github\.io)"
    r"/[\w./~-]+",
    re.IGNORECASE,
)


def repo_link_chunks(chunks, limit: int = 3) -> list:
    """Fragmentos que contienen un enlace a un repositorio, por orden de página.

    Sirve para que la pregunta sobre disponibilidad del código vea el enlace
    aunque el recuperador semántico no lo traiga. Medido sobre 10 papers: con
    la pregunta agrupada de cuatro campos la recuperación encontraba la
    página del enlace en 3 de 7 casos; con una pregunta solo de código y
    `top_k=8`, en 6 de 7; y este barrido léxico los encuentra todos. Los enlaces
    que salieron (6 en 10 papers, revisados a mano) eran siempre el código
    propio del paper, y los cuatro papers sin enlace no daban ninguno.

    Quien llame debe pasar solo el cuerpo: en la bibliografía hay enlaces a
    código ajeno, que no responden a "¿el paper publica su código?".

    `limit` acota el coste: cada fragmento extra son tokens de entrada, y el
    enlace propio casi siempre está en las primeras páginas, así que ordenar
    por página y cortar se queda con el relevante.
    """
    con_enlace = [c for c in chunks if _ENLACE_REPOSITORIO.search(c.text)]
    con_enlace.sort(key=lambda c: c.page)
    return con_enlace[:limit]


def extract_checkable(texto: str) -> tuple[str, ...]:
    """Cifras y siglas de una afirmación, que es lo único comprobable sin LLM.

    Se ignoran a propósito las palabras corrientes: una afirmación en prosa no
    se puede contrastar comparando cadenas, y fingir que sí daría una falsa
    sensación de verificación.
    """
    tokens: list[str] = []
    for encontrado in _NUMERO.findall(texto) + _SIGLA.findall(texto):
        limpio = _singular(encontrado.strip(".,;:"))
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
    variantes |= _variantes_de_millares(minusculas)
    return variantes


# Un entero con separador de millares ("1,000", "40.000") y uno sin él ("1000").
# El primer grupo no empieza por cero: "0.001" es un decimal, no un millar.
_CON_MILLARES = re.compile(r"^[1-9]\d{0,2}(?:[.,]\d{3})+$")
_SIN_MILLARES = re.compile(r"^[1-9]\d{3,}$")


def _variantes_de_millares(token: str) -> set[str]:
    """Las formas de escribir el mismo entero con y sin separador de millares.

    Visto de verdad en Gaussian Pancakes: el paper dice "1000 iterations", el
    modelo escribió "1,000", y el Verificador -- que solo conocía el cambio de
    coma por punto -- lo acusó de inventado. Un falso positivo que ya existía
    antes de endurecer nada.

    Es ambiguo a propósito ("4.375" puede ser un decimal) y se resuelve del lado
    seguro: solo se añade la forma sin separador, y no se contemplan ceros a la
    izquierda. Que "4.375" también case con "4375" es un coste pequeño frente a
    acusar de inventado un dato correcto.
    """
    if _CON_MILLARES.match(token):
        return {re.sub(r"[.,]", "", token)}
    if _SIN_MILLARES.match(token):
        return {f"{int(token):,}", f"{int(token):,}".replace(",", ".")}
    return set()


# Millares con espacio, tipografía francesa o de PDF: "40 000", "7 200".
_MILLARES_CON_ESPACIO = re.compile(r"(?<![\d.,])(\d{2,3})(?:[ \u00a0\u202f](\d{3}))+(?![\d])(?![.,]\d)")


def normaliza_millares(texto: str) -> str:
    """Une los millares escritos con espacio: "40 000" pasa a "40000".

    Sin esto, "40 000 puntos clave" se partía en "40" y "000", y "000" se
    comprobaba como si fuera una cifra: el Verificador marcaba como dudoso un
    dato que el paper tenía escrito "40,000". Solo se aplica a la afirmación que
    se va a verificar, no al texto del paper.
    """
    def unir(coincidencia: re.Match) -> str:
        return re.sub(r"[ \u00a0\u202f]", "", coincidencia.group(0))
    return _MILLARES_CON_ESPACIO.sub(unir, texto)


def sigla_followed_by_number(sigla: str, source_text: str) -> bool:
    """True si en el paper la sigla va seguida de alguna cifra, en prosa.

    Sirve para decidir si tiene sentido comprobar un par sigla-cifra. Una métrica
    que solo vive en tablas ("MAE" en la cabecera, los valores en otra fila) nunca
    va seguida de su cifra, y ahí no hay nada con lo que contrastar: dar el par
    por dudoso sería acusar de dudoso un dato correcto por cómo salió la tabla
    del PDF. Medido: 4 de los 6 avisos dudosos sobre 51 afirmaciones correctas
    eran de tablas.
    """
    patron = rf"{re.escape(sigla)}[^\d]{{0,{_HUECO_SIGLA_CIFRA}}}\d"
    return re.search(patron, source_text, re.IGNORECASE) is not None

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


# --- comprobación estricta de cifras, para el Verificador ---------------------
#
# `extract_checkable` y `appears_in` sirven para CITAR páginas: ahí un token
# corto o una coincidencia por subcadena es ruido tolerable, porque lo peor que
# pasa es citar una página de más. Para VERIFICAR, en cambio, son demasiado
# laxos. Reproducido contra el Verificador (los tres casos eran `verificado`):
#
#   "64 épocas, batch 32, RTX 3090"  frente a  "20 epochs, batch 8, RTX 3090"
#       -> `64` y `32` tienen menos de 3 caracteres y se ignoraban sin avisar.
#   "Accuracy 0.95 con 100 épocas"   frente a  "learning rate 10.952, 1000 images"
#       -> `0.95` "aparece" dentro de `10.952` y `100` dentro de `1000`.
#   "MAE 2.59 y RMSE 3.72"           frente a  "MAE 3.72, RMSE 2.59"
#       -> cada cifra está en el paper, pero con la métrica cambiada.

# Entero de una o dos cifras que va solo: ni dentro de una palabra ("F1", "1e-4"),
# ni parte de un decimal ("4.37"). Son los que `MIN_TOKEN_LENGTH` descartaba.
_ENTERO_CORTO = re.compile(r"(?<![\w.,])(?<![eE]-)\d{1,2}(?!\w)(?![.,]\d)")

# Una sigla seguida de una cifra: "MAE 4.37", "RTX 3090", "SSIM: 0.93". Solo con
# siglas porque son lo único que sobrevive a que el paper esté en inglés y la
# respuesta en castellano ("épocas" no está en el paper; "MAE" sí).
_PAR_SIGLA_CIFRA = re.compile(
    r"(?<![\w])([A-Z][A-Za-z]*\d*[A-Z0-9][A-Za-z0-9-]*)[\s:=≈~(]{1,3}(\d+(?:[.,]\d+)*)(?![\w])"
)

# Cuánto texto puede haber entre una sigla y su cifra en el paper ("MAE ↓ 4.37",
# "MAE of 4.37"). Sin cifras de por medio: es lo que impide dar por buena una
# métrica con el valor de la de al lado ("MAE 3.72, RMSE 2.59").
_HUECO_SIGLA_CIFRA = 14


def extract_short_numbers(texto: str) -> tuple[str, ...]:
    """Enteros de una o dos cifras que van solos, sin repetir."""
    vistos: list[str] = []
    for encontrado in _ENTERO_CORTO.findall(texto):
        if encontrado not in vistos:
            vistos.append(encontrado)
    return tuple(vistos)


def _patron_cifra_exacta(token: str) -> str:
    """Expresión regular de una cifra como número completo, en cualquiera de sus
    formas de escribirla ("7,200" y "7.200"): ni pegada a otros dígitos por un
    lado ni continuándose en un decimal por el otro."""
    variantes = "|".join(re.escape(v) for v in sorted(_variants(token)))
    return rf"(?<!\d)(?<!\d[.,])(?:{variantes})(?!\d)(?![.,]\d)"


def appears_exactly(token: str, source_text: str) -> bool:
    """True si la cifra figura en el texto como número completo.

    `appears_in` busca subcadenas: `0.95` aparece en `10.952` y `100` en `1000`.
    Esta no. Las cifras pegadas por la extracción del PDF (`3.722.59`, que son
    3.72 y 2.59) tampoco cuentan aquí, y a propósito: es lo que `appears_in`
    cubre, y el Verificador las marca como dudosas en vez de darlas por buenas.
    """
    return re.search(_patron_cifra_exacta(token), source_text, re.IGNORECASE) is not None


def sigla_cifra_pairs(texto: str) -> tuple[tuple[str, str], ...]:
    """Pares (sigla, cifra) de una afirmación: "MAE 4.37" -> ("MAE", "4.37")."""
    pares: list[tuple[str, str]] = []
    for sigla, cifra in _PAR_SIGLA_CIFRA.findall(texto):
        sigla_limpia = sigla.strip(".,;:")
        if sigla_limpia.upper() in _RUIDO or len(sigla_limpia) < MIN_TOKEN_LENGTH:
            continue
        if (sigla_limpia, cifra) not in pares:
            pares.append((sigla_limpia, cifra))
    return tuple(pares)


def pair_confirmed(sigla: str, cifra: str, source_text: str) -> bool:
    """True si en el paper la sigla va seguida de esa cifra, sin otras cifras de
    por medio.

    Solo en ese orden (sigla y luego cifra). El contrario -- cifra y luego
    sigla -- confirmaría un intercambio: en "MAE 3.72, RMSE 2.59" la cifra 3.72
    va seguida de RMSE, y daría por buena la afirmación "RMSE 3.72".

    Falla con las tablas, donde los nombres están en una fila y los valores en
    otra: ahí no se puede confirmar, y por eso un par sin confirmar es `dudoso`
    y no `sospechoso`.
    """
    patron = rf"{re.escape(sigla)}[^\d]{{0,{_HUECO_SIGLA_CIFRA}}}{_patron_cifra_exacta(cifra)}"
    return re.search(patron, source_text, re.IGNORECASE) is not None
