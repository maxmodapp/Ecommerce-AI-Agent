# AI Shopping & Customer Support Agent

Asistente de compras y atención al cliente para ecommerce. La primera
integración es DulceMartina. El widget permite buscar productos, consultar
precio y stock en vivo y responder preguntas sobre las políticas de la tienda.

## Arranque local

Usá Docker Desktop con contenedores Linux y Docker Compose. Ejecutá los
comandos desde la raíz del proyecto en PowerShell.

```powershell
if (-not (Test-Path -LiteralPath '.env')) { Copy-Item '.env.example' '.env' }
docker compose config --quiet
docker compose up --build --wait
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
```

El resultado esperado es HTTP `200` con `{"status":"ok"}`. FastAPI publica
su documentación interactiva en [localhost:8000/docs](http://127.0.0.1:8000/docs).
El contenedor de la API aplica `alembic upgrade head` antes de arrancar.
Para reflejar cambios en el código, repetí `docker compose up --build --wait`.
`docker compose down` detiene el entorno y conserva los volúmenes de datos
y modelos.

## Pruebas

```powershell
docker compose exec api python -m pytest
docker compose exec api python -m pytest -m integration
docker compose exec api alembic current
docker compose run --rm --no-deps api uv run --locked --extra embeddings python -m pytest -m embeddings
```

- La suite predeterminada usa dobles de prueba para las dependencias que
  necesita simular, incluido Gemini.
- Las pruebas de integración usan PostgreSQL. Para revisar la versión del
  esquema, `alembic current` debe indicar `head`.
- La prueba de embeddings necesita las dependencias opcionales y los pesos de
  E5. La primera ejecución descarga los archivos públicos al volumen
  `embedding-cache`. Con los pesos en caché podés probar sin descarga pasando
  `-e HF_HUB_OFFLINE=1` a `docker compose run`.

Para comprobar la recuperación local de PostgreSQL, ejecutá
`docker compose stop db` y consultá `/api/v1/health`. Debe devolver `503`.
Volvé a levantar la base con `docker compose up -d --wait db`. El endpoint
debe volver a `200`.

Para inspeccionar PostgreSQL desde PowerShell, entrá a `psql`.

```powershell
docker compose exec db sh -c 'PGUSER=$POSTGRES_USER PGDATABASE=$POSTGRES_DB exec psql -X'
```

En `psql`, `\dt` lista las tablas, `\d products` muestra sus columnas y `\q`
cierra la sesión. Los [modelos SQLAlchemy](backend/database/models.py)
definen las tablas y sus relaciones.

## Gemini y agente por consola

El arranque básico y las pruebas locales pueden ejecutarse con
`GEMINI_API_KEY` y `GEMINI_MODEL` vacías. Para probar el agente real, creá una
clave en Google AI Studio, confirmá que el proyecto esté en el nivel
gratuito y guardá en `.env` la clave y el ID de un modelo habilitado para
ese proyecto. [Claves de Gemini](https://aistudio.google.com/apikey) ·
[Cuotas del proyecto](https://aistudio.google.com/rate-limit).

Con Compose iniciado, ejecutá el agente por consola.

```powershell
docker compose run --rm --no-deps api python -m backend.agents.basic "Tenés remeras de algodón?"
```

La salida incluye las llamadas a herramientas, sus resultados y la respuesta
final. El comercio predeterminado es `tienda-demo`. Para consultar el catálogo
importado de DulceMartina, agregá `--store dulcemartina` al comando después de
sincronizarlo. Un error `429` indica un límite de uso del proyecto. Un `5xx`
indica un error del servicio. [Diagnóstico de Gemini](https://aistudio.google.com/docs/troubleshooting).

## Catálogo y widget en DulceMartina

Con Gemini configurado en `.env`, habilitá `CHAT_ENABLED=true` y reconstruí.

```powershell
docker compose up --build --wait --wait-timeout 180
```

El primer uso de E5 descarga los archivos públicos del modelo y del
tokenizador local al volumen `embedding-cache`.

Con DulceMartina corriendo en `http://localhost:3000`, sincronizá su catálogo.

```powershell
docker compose exec api python -m backend.integrations.dulcemartina --base-url http://host.docker.internal:3000 --public-url http://localhost:3000
```

`--base-url` es el origen alcanzable desde Docker. `--public-url` es el origen
que usa el comprador para los enlaces y se registra como origen permitido
para el widget. El comando usa `dulcemartina` como ID público. Su salida
muestra los productos creados, actualizados y desactivados, y los embeddings
generados o reutilizados. Para repetir una sincronización manual, ejecutá el
mismo comando.

El comando también inicializa la descripción del perfil de DulceMartina
como tienda de ropa si todavía falta ese campo. El tono es opcional.

Si estás integrando DulceMartina y tenés las políticas de la tienda, guardalas
en el archivo local `backend/integrations/dulcemartina/politicas.md`.
Reconstruí la imagen si agregaste o editaste ese archivo y después ejecutá
la importación.

```powershell
docker compose up --build --wait api
docker compose exec api python -m backend.integrations.dulcemartina --policies --store dulcemartina
```

La importación lee la copia local incluida en el contenedor como un documento
y muestra cuántos embeddings generó o reutilizó.

En `app/layout.tsx` de DulceMartina, agregá `import Script from "next/script"`
si hace falta y usá este bloque dentro de `<body>`. Si el script ya está
instalado, verificá sus atributos.

```tsx
{process.env.NODE_ENV === "development" && (
  <Script
    id="dm-shopping-assistant"
    src="http://localhost:8000/widget/widget.js"
    data-store-id="dulcemartina"
    data-title="Asistente de DulceMartina"
    strategy="afterInteractive"
  />
)}
```

`data-store-id` selecciona el comercio. Si se omite, el script usa
`tienda-demo`. El origen de una tienda configurada debe estar en
`stores.widget_config.allowed_origins`. Para el widget local de prueba, el
entorno usa `CHAT_STORE_PUBLIC_ID` y `CHAT_WIDGET_ORIGIN`.

Abrí DulceMartina. En escritorio, el panel se abre al terminar de cargar la
sesión. En el celular, tocá el botón Asistente. Preguntá por un producto del
catálogo importado y verificá que muestre el texto a medida que llega y las
fichas al terminar. Recargá la tienda para comprobar que el panel muestre el
historial en un navegador que conserva su cookie.

## Modelo de embeddings por tienda

Las tiendas empiezan con `e5-local`. Para probar BGE-M3, completá
`CLOUDFLARE_ACCOUNT_ID` y `CLOUDFLARE_API_TOKEN` en `.env`. Aplicá el código
y las migraciones con `docker compose up -d --build --wait`. Para la primera
prueba usá una copia de tu PostgreSQL de desarrollo.

```powershell
docker compose exec api python -m backend.embeddings reindex --store dulcemartina --profile cloudflare-bge-m3
docker compose exec api python -m backend.embeddings activate --store dulcemartina --profile cloudflare-bge-m3
```

`reindex` genera vectores para los productos y documentos que ya están en
PostgreSQL, para ese perfil y esa tienda. Conserva los vectores vigentes y
puede reutilizar el trabajo guardado al repetir el comando. `activate`
cambia el perfil de búsqueda solo cuando todos los registros activos de la
tienda tienen vectores vigentes para el modelo elegido. Las sincronizaciones
posteriores usan el perfil activo.

Para volver a E5, ejecutá `activate` con `--profile e5-local`. Si hubo
cambios desde la última vez que se indexó E5, ejecutá primero `reindex` para
ese perfil. Una imagen para alojar solo tiendas con BGE-M3 puede construirse
con `LOCAL_EMBEDDINGS_ENABLED=false`. Para usar E5 en esa imagen, habilitá
la opción y reconstruí. El valor de la opción solo controla las dependencias
locales y se configura aparte de la selección por tienda.

En un servicio que construye el Dockerfile directamente, configurá
`LOCAL_EMBEDDINGS_ENABLED=false` como argumento de build y como variable de
entorno de la API. Configurá `CHAT_ENABLED=true` en el entorno de ejecución.
El conteo del historial usa el modelo Gemini configurado a través de su API.

Para una instalación nueva de DulceMartina en una imagen liviana, agregá
`--new-store-profile cloudflare-bge-m3` al comando inicial del catálogo.
Para una tienda existente, usá los comandos de reindexación y activación.

