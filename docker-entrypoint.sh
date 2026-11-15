#!/bin/sh
# Arranque del contenedor: arregla los permisos del volumen y baja privilegios.
#
# Por qué existe: la imagen corre como el usuario `leia` (uid 1000), sin
# privilegios. Con un volumen con nombre de Docker Compose eso funciona, porque
# Docker lo inicializa copiando el propietario que la imagen le puso a
# /app/data. Pero un volumen de Fly.io (o cualquier volumen del anfitrión) se
# monta tal cual, como `root`, y `leia` no puede escribir en él: Chroma falla
# al crear su base de datos al importar `src.config`, antes de ejecutar una sola
# línea útil.
#
# El arreglo estándar es arrancar como root, corregir el propietario y ceder el
# proceso a `leia` con `exec`. El servicio acaba corriendo sin privilegios igual
# que antes; solo el último paso del arranque los tiene.
set -e

if [ "$(id -u)" = "0" ]; then
    # Los subdirectorios se crean aquí, ya con propietario correcto, y no se
    # dejan para `src/config.py`. Importar ese módulo los crea con `mkdir`, y
    # cualquier cosa que lo importe como root antes que la app (el HEALTHCHECK
    # de la imagen lo hacía) los dejaba como root y la app, ya sin privilegios,
    # no podía abrir Chroma: `unable to open database file`.
    mkdir -p /app/data/chroma /app/data/extractions
    chown -R leia:leia /app/data
    # `runuser` sin -l conserva el entorno (HF_HOME, las claves, etc.).
    exec runuser -u leia -- "$@"
fi

# Ya sin privilegios (por ejemplo, `docker run --user 1000`): se ejecuta tal cual.
exec "$@"
