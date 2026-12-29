"""Estadística mínima para decir cuánto se puede fiar uno de un porcentaje.

Un dataset de 13 preguntas no permite afirmar que 85% sea mejor que 62%: el
intervalo de confianza del primero es de ~58% a ~96%, y el del segundo lo cruza.
Pasar de 11 a 12 casos superados es UNA pregunta. Enseñar el intervalo junto a la
cifra es lo que evita leer ruido como mejora.
"""
from __future__ import annotations

import math


def wilson_interval(aciertos: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de confianza de Wilson para una proporción (95% por defecto).

    Se usa Wilson y no el normal ("p ± z·sqrt(p(1-p)/n)") porque con muestras
    pequeñas o proporciones cerca de 0 o 1 el normal se sale de [0, 1] y es
    demasiado optimista justo donde más importa. Con `total == 0` devuelve (0, 1):
    no se sabe nada.
    """
    if total <= 0:
        return (0.0, 1.0)
    p = aciertos / total
    denominador = 1 + z * z / total
    centro = (p + z * z / (2 * total)) / denominador
    margen = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominador
    return (max(0.0, centro - margen), min(1.0, centro + margen))


def con_intervalo(aciertos: int, total: int) -> str:
    """"85% [58-96%]": la cifra con su intervalo, para imprimir."""
    if total <= 0:
        return "n/d"
    bajo, alto = wilson_interval(aciertos, total)
    return f"{aciertos / total:.0%} [{bajo:.0%}-{alto:.0%}]"
