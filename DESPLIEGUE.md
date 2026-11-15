# Desplegar LeIA en Fly.io

Esta guía deja la interfaz web en una URL pública, protegida con contraseña, para
que alguien pueda probar el proyecto sin instalar nada.

> **Lo que necesitas saber antes de empezar**
>
> - **Fly.io pide una tarjeta.** No tiene tier gratuito: el primer uso da 1 $ de
>   crédito durante 7 días y después exige una tarjeta. Aun así, **Fly condona la
>   factura entera si el mes sale por debajo de 5 $**, y esta configuración se
>   apaga sola sin tráfico, así que para un proyecto de portfolio el coste real
>   debería quedarse en céntimos. [Precios oficiales](https://docs.fly.io/about/pricing).
> - **La primera visita tras un rato parado tarda** (decenas de segundos): hay
>   que arrancar la máquina, importar `torch` y cargar el modelo de embeddings.
>   Avisa a quien lo pruebe; es el precio de no pagar una máquina encendida 24 h.
> - **Solo se despliega la interfaz web**, no la API. Cada proceso ocupa ~550 MB y
>   la máquina tiene 1 GB. La API sigue disponible con `docker compose up`.

## Por qué Fly.io y no otra

Se midió antes de elegir. La app ocupa **~550 MB** con el modelo cargado, y eso
descarta de entrada a quien no ofrezca más de 512 MB:

| Plataforma | Resultado |
|---|---|
| Render (gratis) | 512 MB de RAM: la app no arranca |
| Hugging Face Spaces | 16 GB gratis, pero los Docker Spaces [exigen plan de pago](https://huggingface.co/docs/hub/en/spaces-overview) |
| **Fly.io** | Máquina de 1 GB, se apaga sola, factura condonada bajo 5 $ |

Estos datos cambian con frecuencia: revísalos antes de decidir si pasa mucho tiempo.

## Pasos

Los primeros los tienes que hacer tú: crear la cuenta y meter la tarjeta son
decisiones tuyas, y las claves no deben pasar por ningún otro sitio.

### 1. Instalar flyctl y entrar

```bash
# Windows (PowerShell)
iwr https://fly.io/install.ps1 -useb | iex

fly auth signup     # o `fly auth login` si ya tienes cuenta
```

### 2. Crear la app (sin desplegar todavía)

```bash
fly launch --no-deploy --copy-config --name leia-lector
```

`--copy-config` reutiliza el `fly.toml` del repositorio. Si `leia-lector` ya está
cogido (el nombre es global en todo Fly), elige otro: `--name` lo reescribe en el
fichero. Si te pregunta por una base de datos o por Redis, **di que no**.

### 3. Guardar las credenciales como secretos

```bash
fly secrets set GROQ_API_KEY="gsk_..." LEIA_ACCESS_PASSWORD="elige-una-clave-larga"
```

Los secretos no se versionan y no aparecen en `fly.toml`. `LEIA_ACCESS_PASSWORD`
es lo que protege tu cuota de Groq: **no te saltes este paso**. Sin ella, quien
tenga la URL puede lanzar análisis con tu clave hasta agotar el tope diario
(200.000 tokens; un análisis cuesta ~8.000).

Si `GROQ_MODEL` o `GROQ_REASONING_EFFORT` hacen falta, se pasan igual. Los valores
por defecto (`openai/gpt-oss-120b`, sin esfuerzo de razonamiento) son con los que
está verificado el proyecto.

### 4. Desplegar

```bash
fly deploy
```

Construye la imagen en los servidores de Fly (no hace falta Docker en tu equipo),
crea el volumen de 1 GB para la biblioteca y arranca la máquina. La primera vez
tarda varios minutos: instala `torch` y descarga el modelo de embeddings dentro
de la imagen.

### 5. Comprobar

```bash
fly status
fly logs
fly open
```

Debería salir la pantalla de contraseña. Entra, sube un PDF pequeño y pregúntale
algo.

## Pasárselo a alguien

Dale la URL (`https://<tu-app>.fly.dev`) y la contraseña **por separado**, y
avísale de dos cosas: que la primera carga tarda, y que los papers que suba se
quedan en tu biblioteca (es un volumen compartido, no hay cuentas por usuario).

## Operar la instancia

```bash
fly logs                      # qué está pasando
fly status                    # si la máquina está arrancada o parada
fly ssh console               # entrar a la máquina
fly secrets set LEIA_ACCESS_PASSWORD="otra"   # cambiar la contraseña
fly scale memory 2048         # si se queda sin memoria (ver abajo)
fly apps destroy leia-lector  # borrarlo todo y dejar de pagar
```

## Si algo falla

- **La app se reinicia sola, o `fly logs` muestra `Out of memory`.** 1 GB da
  margen para un PDF normal, pero no para uno enorme. Se limita a 30 MB de subida
  (`--server.maxUploadSize`), que es el mismo tope que la API. Si aun así se
  queda corta: `fly scale memory 2048`, que cuesta unos 13 $/mes si estuviera
  siempre encendida.
- **`exec ... no such file or directory` al arrancar.** El `docker-entrypoint.sh`
  se ha descargado con finales de línea de Windows (CRLF). El repositorio lo
  evita con un `.gitattributes`; si lo has copiado a mano, conviértelo a LF.
- **Error de permisos al escribir en `/app/data`.** Los volúmenes de Fly se
  montan como `root` y la app corre sin privilegios; el entrypoint corrige el
  propietario antes de ceder el proceso. Si lo has modificado, comprueba que
  sigue haciendo el `chown`.
- **404 de la API de Groq.** Groq retira modelos sin avisar. Mira con
  `python -c "from groq import Groq; print([m.id for m in Groq().models.list().data])"`
  cuáles siguen vivos y cámbialo con `fly secrets set GROQ_MODEL=...`.

## Limitaciones conocidas de este despliegue

- **Una sola máquina y un solo volumen.** Es un demo, no un servicio: no hay
  redundancia, y si la máquina del volumen cae, no hay otra que lo atienda.
- **Contraseña compartida.** Suficiente para darle un enlace a una persona; no es
  un sistema de usuarios y no distingue entre quienes la conocen.
- **Sin límite de uso por visitante.** La contraseña protege la puerta, pero quien
  la tenga puede gastar cuota. El tier gratuito de Groq acota el daño (200.000
  tokens/día).
- **Sin PDFs de ejemplo precargados.** La biblioteca arranca vacía; hay que subir
  un paper la primera vez.
