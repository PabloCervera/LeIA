"""Contraseña de acceso para una instancia pública de la interfaz web.

Existe por una razón concreta: en una URL pública, `GROQ_API_KEY` vive en el
servidor y **cualquiera que llegue a la página gasta tu cuota**. El tier
gratuito tiene tres límites (200.000 tokens al día, 8.000 por minuto) y un
análisis cuesta ~8.000 tokens, así que bastan unos pocos clics ajenos para
dejar el proyecto sin servicio -- justo cuando se lo has enseñado a alguien.

Es deliberadamente lo mínimo: una contraseña compartida, opcional. No es un
sistema de usuarios y no lo necesita; el caso de uso es darle un enlace y una
clave a una persona concreta para que pruebe el proyecto.

Si `LEIA_ACCESS_PASSWORD` no está definida la interfaz queda abierta, que es lo
correcto en local y en `docker compose up`: nadie quiere una contraseña delante
de su propio ordenador.
"""
from __future__ import annotations

import hmac


def is_access_granted(expected: str | None, provided: str | None) -> bool:
    """True si no se exige contraseña o si la dada coincide con la esperada.

    - Sin contraseña configurada (`None` o vacía) la interfaz está abierta.
      Una variable definida pero vacía cuenta como no definida, igual que en
      `config._env`: es lo que entrega `docker compose` con `${VAR:-}`.
    - Con contraseña configurada, una entrada ausente o vacía NO pasa. Sin esa
      comprobación explícita, `"" == ""` habría dejado la puerta abierta en
      cuanto alguien arrancase con la variable mal escrita.

    Se compara con `hmac.compare_digest` y no con `==`: el tiempo de respuesta
    de `==` depende de cuántos caracteres iniciales coinciden, y en un servidor
    público eso es medible desde fuera. Cuesta una línea y no hay motivo para
    no hacerlo.
    """
    if not expected:
        return True
    if not provided:
        return False
    # compare_digest sobre bytes: con str lanza TypeError si hay caracteres no
    # ASCII, y una contraseña con una "ñ" no debe tumbar la pantalla de acceso.
    return hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))
