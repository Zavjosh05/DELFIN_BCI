# DELFIN EEG Studio — Referencia técnica

Interfaz de escritorio (PyQt6) para **visualizar, preprocesar, procesar y
clasificar** señales EEG capturadas con el casco **Emotiv EPOC+** y exportadas a
CSV desde **OpenViBE Designer**.

> **Ubicación (tras la reestructuración de julio 2026):** el código de la app vive
> en `src/EEG_Studio/` (este directorio) y los datos de ejemplo para pruebas en
> `data/raw/EEG/`. Este documento es la **referencia técnica de desarrollo**
> (arquitectura, métodos, pruebas); el `README.md` de la raíz del repositorio es la
> presentación oficial del proyecto.

> El historial de cambios del código está en [`CHANGELOG.md`](../../CHANGELOG.md).

Permite reunir varios CSV en un mismo proyecto, **aislar y agrupar** segmentos de
señal para construir un **dataset etiquetado**, y entrenar un **modelo de
clasificación** sobre él. Todo el procesamiento es **no destructivo**: el CSV de
origen nunca se modifica; los cambios viven en los archivos locales del proyecto
y disponen de **deshacer/rehacer** e historial.

---

## Características

- **Visualización multicanal** (14 canales EPOC+ a 128 Hz) con pyqtgraph:
  ganancia, normalización de vista, navegación temporal y selección de regiones.
- **Preprocesamiento** como *pipeline* reproducible: eliminar tendencia, filtros
  pasa-banda / altas / bajas, notch (red eléctrica), referencia promedio común
  (CAR), referencia a canal, normalización, **eliminación de artefactos por ICA**
  (rechazo automático de componentes por kurtosis), **Reconstrucción de Subespacios
  de Artefactos (ASR)** (atenúa ráfagas de artefacto por componentes espaciales),
  **rechazo por umbral** (recorte de amplitud, manual o automático por canal) y
  **corrección de la línea base** (resta la media de un tramo de referencia inicial,
  típico en análisis tipo ERP). Cada filtro y cada parámetro muestran en la interfaz
  **qué hacen y qué efecto tiene modificarlos**.
- **Selección de canales**: activa/desactiva canales (p. ej. excluir los EOG de
  un dataset ajeno); afecta a CAR, características y modelos, y también al **visor
  en vivo y a la inferencia** (que ven los mismos canales activos). La **grabación**
  siempre guarda la señal íntegra.
- **Procesamiento / extracción de características**: potencias por banda
  (delta, theta, alpha, beta, gamma) y características temporales (RMS, longitud
  de línea, parámetros de Hjorth…).
- **Construcción de datasets**: aísla segmentos de varios CSV, etiquétalos y
  genera una matriz de características (extracción **en multiproceso**). Se puede
  **guardar** (`.npz`) e **importar** el de otra sesión para entrenar sin
  reconstruirlo ni necesitar los CSV de origen.
- **Clasificación**: **Random Forest** (nº de árboles, profundidad, mín. para
  dividir, **mín. por hoja**, máx. características, criterio y **peso de clases**),
  **SVM** (kernel seleccionable: lineal, RBF, polinomial o sigmoide, con
  C/gamma/grado, **coef0** y **peso de clases**) o **LDA** (**solver** svd/lsqr/eigen
  y **shrinkage** ninguno/auto); **geometría de Riemann** (MDM,
  *tangent space* + regresión logística) y **CSP + LDA** sobre señal cruda
  (scikit-learn / pyriemann); y **redes neuronales** (PyTorch) configurables en
  detalle — MLP, CNN 1D, LSTM y **EEGNet** sobre señal cruda, con activación por
  capa, nº de capas, dropout, kernel/bidireccional, optimizador y épocas.
  Se pueden entrenar **varios modelos por proyecto**, ver sus **métricas**
  (exactitud, matriz de confusión, precisión/recall/F1 por clase y **pares de clases
  más confundibles** — qué dos acciones no sabe separar), **activar** uno,
  **exportarlo/importarlo** (.joblib) y predecir la región seleccionada.
- **Estrategia multiclase**: además de la nativa de cada clasificador, se puede
  **descomponer** un problema de N clases en clasificadores **binarios** —
  **Uno contra Uno (OvO)**, un binario por par (6 clases → 15) con mayoría de votos,
  o **Uno contra el Resto (OvR)**, un binario por clase (6 clases → 6). Disponible
  para RF/SVM/LDA y para Riemann/CSP; en **CSP+LDA** cada binario aprende **sus
  propios filtros espaciales** (el CSP es binario por naturaleza), que es el enfoque
  estándar en imaginación motora multiclase.
- **Aumento de datos (solo al entrenar)**: genera copias perturbadas de los ensayos
  (**ruido gaussiano**, **perturbación de amplitud**, **traslación circular** y
  **mixup** dentro de la misma clase), aplicadas **al azar** por copia. Se aplica
  **solo al pliegue de entrenamiento**: la validación se mide con los ensayos reales
  (aumentar antes de partir inflaría la exactitud midiendo memoria). Apagado por
  defecto, reproducible, y viaja con las configuraciones y los bundles
  (`core/augment.py`).
- **Configuraciones de modelo (sin entrenar)**: ajusta los hiperparámetros de cualquier
  clasificador y **guárdalos con un nombre** en el proyecto sin entrenar; cárgalos
  cuando quieras. Siempre está disponible **«· Valores por defecto ·»** para volver a
  los valores originales. Se persisten en `model_configs` (con deshacer/rehacer).
  Además: **entrenar todas las configuraciones guardadas** de una vez, y **reentrenar
  todos los modelos ya entrenados** con los datos actuales (útil si cambia el dataset).
- **Compartir configuraciones de modelo (`.eegbundle` / `.eegcfg`)**: los bundles
  llevan los **hiperparámetros** de cada modelo (clásicos, red y ventana de señal
  cruda) y, con su propia casilla al exportar, también las **configuraciones sin
  entrenar** guardadas en el proyecto (sección `model_configs`). Al importarlos, la app
  los **detecta** y ofrece **entrenarlos con los datos del proyecto actual**: eliges qué
  configuraciones usar y se añaden como modelos nuevos (sufijo `_local`), sin sustituir
  a los modelos importados — útil para comparar «el modelo de otro equipo» con «sus
  parámetros sobre mis datos». Las que requieren datos ausentes (dataset o segmentos)
  se muestran deshabilitadas. Las configuraciones sin entrenar se añaden al proyecto
  (sin duplicar por nombre). **Al importar se elige qué traer** (una casilla por parte,
  todo marcado por defecto). Lo importado se guarda **dentro del proyecto**: las señales
  en `imported/`, los datasets en `datasets/` y los modelos en `models/`.
- **Control de cambios no destructivo**: cada edición se registra con
  deshacer/rehacer y queda en `changelog.json`. El CSV original es de solo lectura.
- **Adquisición en tiempo real (opcional)**: visor en vivo y grabación a CSV
  local desde fuentes intercambiables: **Simulado** (sin hardware), **OpenViBE
  Acquisition Server vía LSL**, **Emotiv EPOC+ (lector integrado)** y **CyKit/TCP**.
  La app funciona igual sin conectarse a nada (solo procesar CSV).
- **Control en tiempo real (opcional)**: con un modelo entrenado, clasifica la
  señal en vivo (tratada por el preprocesamiento) y envía la clase detectada a un
  **controlador externo** (brazo robótico, carrito…) por **UDP**, **puerto serie**
  (Arduino) o registro, con suavizado para evitar oscilaciones.
- **Rendimiento**: tareas pesadas en hilos (`QThread`), preprocesado de varias
  fuentes en paralelo y extracción de características con `ProcessPoolExecutor`
  (multiprocessing). Ver la sección *Rendimiento*.

## Estructura del proyecto en disco

Un proyecto es una carpeta `nombre.eegproj/`:

```
nombre.eegproj/
├── project.json     # manifiesto: fuentes (rutas a CSV), pipeline, segmentos, dataset
├── changelog.json   # historial de cambios (undo/redo + auditoría)
├── cache/           # señales procesadas en caché (.npz)
├── datasets/        # datasets exportados (.npz)
└── models/          # modelos entrenados (.joblib)
```

> Los CSV **no se copian** dentro del proyecto: se referencian por ruta y se leen
> en modo solo lectura. El **CSV es el formato de intercambio** (compatible con
> OpenViBE, inspeccionable, con marcadores incluidos); los archivos convertidos de
> `.mat`/`.fif` se guardan **comprimidos** (`.csv.gz`) y los datos pesados internos
> del proyecto ya son binarios (`cache/` y `datasets/` en `.npz`, modelos en
> `.joblib`). Para recomprimir fuentes ya añadidas: **Proyecto → Comprimir fuentes
> a .csv.gz…** (mismo contenido, ~3-6× más pequeño; opción de borrar los originales).

## Instalación

```powershell
# Desde la carpeta EEG_Studio
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Ejecución

```powershell
.\.venv\Scripts\python.exe run.py
```

## Proyecto de ejemplo

Para explorar la app sin partir de cero, genera un proyecto de ejemplo (referencia
los CSV de `EEG/`, define un pipeline, segmentos etiquetados, un dataset y un
modelo entrenado):

```powershell
.\.venv\Scripts\python.exe examples\create_example_project.py
```

Esto crea `examples\Ejemplo.eegproj`. Ábrelo en la app con **Proyecto → Abrir
proyecto…**. Como los proyectos referencian los CSV por ruta absoluta, este
script es la forma recomendada de (re)crearlo con las rutas correctas del equipo.

## Importar datasets externos (.mat / .fif / .edf… → CSV)

Para trabajar con otros dispositivos/datasets, **Proyecto → Importar dataset…**
convierte a un CSV en formato OpenViBE y lo añade como fuente. Soporta:

- **`.mat`** del dataset **BCI Competition IV 2a / BNCI 001‑2014** (ver abajo).
- **`.fif`** (formato nativo de MNE) y otros formatos profesionales que lee MNE:
  **`.edf`/`.bdf`, `.gdf`, BrainVision `.vhdr`, EEGLAB `.set`**. Conserva los
  canales de datos (descarta los de estímulo/auxiliares), reescala a µV y toma
  los marcadores de las **anotaciones** o de un canal de estímulo con códigos de
  evento. Requiere `mne` (opcional).

> **Etiquetar un `.fif` sin etiquetas:** si un `.fif` trae la señal pero no los
> eventos, `mne_loader.label_fif_from_mat(fif, mat)` (o
> `python examples/label_fif_from_mat.py`) crea una **copia** `*_etiquetado.fif`
> con las clases del `.mat` original como anotaciones, **sin modificar la señal**
> (requiere que el `.fif` sea la concatenación de los runs del `.mat`).

Para el `.mat` de 2a, además:

- Concatena los *runs* de imaginación motora (250 Hz, **25 canales**: 22 EEG + 3
  EOG) y coloca un **marcador** al inicio de cada ensayo con el nombre de su clase
  (`left_hand`, `right_hand`, `feet`, `tongue`) — 288 marcadores por sesión.
- Los **nombres reales de canal** (Fz, C3, Cz…) se conservan: la app no fuerza el
  montaje del EPOC+ cuando el CSV ya trae nombres (admite cualquier nº de canales).

> Los archivos convertidos se guardan **comprimidos** (`.csv.gz`, ~3-4× más
> pequeños: una sesión 2a pasa de ~107 MB a ~33 MB) y pandas los lee de forma
> transparente. La conversión corre en segundo plano y se reutiliza si ya existe.

### Pipeline recomendado para el dataset 2a (imaginación motora, 4 clases)

1. **Canales:** *Preprocesamiento → Seleccionar canales…* → **Excluir EOG**
   (deja solo los 22 EEG). La exclusión afecta a CAR, características y modelos.
2. **Preprocesamiento:** *Filtro pasa-banda* **8–30 Hz** (ritmos μ y β de la
   imaginación motora) + *CAR*. (Opcional: *notch* 50 Hz.)
3. **Etiquetado:** *Dataset → Segmentos desde marcadores* con **Desfase ≈ 750**
   (3 s) y **Ventana ≈ 750** (3 s) → captura el periodo de imaginación [3–6 s].
   Cada marcador aporta su clase (4 clases).
4. **Modelo:** **Riemann — Tangent Space + LR** o **CSP + LDA** (de referencia en
   imaginación motora) sobre señal cruda; o **EEGNet** si prefieres red neuronal.

> **Proyecto de ejemplo 2a:** `python examples/create_2a_example_project.py` crea
> `examples/Ejemplo_2a.eegproj` con todo este pipeline ya montado y un modelo
> Riemann entrenado (en el sujeto A01 da ~80 % de validación cruzada, 4 clases).

## Flujo de trabajo típico

1. **Proyecto → Nuevo proyecto** y elige carpeta/nombre.
2. **Proyecto → Añadir CSV…** para integrar una o varias grabaciones (CSV de
   OpenViBE). El repositorio incluye archivos de ejemplo en la carpeta `EEG/`.
3. Selecciona una fuente en el panel izquierdo para verla.
4. Pestaña **Preprocesamiento**: añade pasos (p.ej. *pasa-banda 1–45 Hz* +
   *notch 60 Hz* + *CAR*). La vista se actualiza con la señal procesada.
5. En el visor, arrastra la **región** sobre el tramo de interés y pulsa
   **«Crear segmento de la selección»**; asígnale una etiqueta (clase).
   Repite con distintos CSV y clases.
6. Pestaña **Dataset**: **Construir dataset** (multiproceso) y, opcionalmente,
   **Guardar dataset**.
7. Pestaña **Clasificación**: elige el modelo, **Entrenar**, revisa la validación
   cruzada y **Clasificar selección actual** o **Guardar modelo**.

El proyecto se **guarda solo** (autoguardado) poco después de cada cambio, sin
necesidad de **Ctrl+S** (que sigue disponible para guardar al instante). Al salir
se vuelca cualquier cambio pendiente.

Usa **Editar → Deshacer/Rehacer** (Ctrl+Z / Ctrl+Y) para revertir cualquier
cambio. El **Historial** (panel inferior) muestra la línea de tiempo con iconos
y hora: el punto **actual** va resaltado y los pasos rehacibles atenuados. Haz
**clic en cualquier punto** para navegar directamente a ese estado.

> **Ganancia** (control del visor): es una amplificación **solo visual** de la
> señal (x2 = el doble de alta en pantalla). No modifica los datos; sirve para
> ver mejor fluctuaciones pequeñas o evitar que señales grandes se solapen.

## Etapas: cómo se usan y qué aportan

### 1. Preprocesamiento
- **Qué es:** una lista de pasos que se aplican en orden a la señal, de forma no
  destructiva (el CSV nunca cambia).
- **Cómo se usa:** pestaña *Preprocesamiento* → elige un paso → **Añadir paso**.
  Selecciónalo en la lista para ver su descripción y editar sus parámetros (cada
  uno explica qué hace y qué efecto tiene); reordena con ▲▼ o elimínalo. El paso
  en edición queda **resaltado** y la selección **sigue al paso** al moverlo, para
  saber siempre cuál se está modificando. La vista *Procesada* se actualiza al
  instante.
- **Qué ganas:** señal más limpia y comparable. *Pasa-banda 1–45 Hz* quita deriva
  y ruido alto; *notch 50/60 Hz* elimina la red eléctrica; *CAR* resta el ruido
  común; **ICA** elimina parpadeos/músculo automáticamente (y con **«Ver mapas
  espaciales (ICA)…»** muestra el **mapa topográfico** de cada componente sobre la
  cabeza, resaltando los candidatos a artefacto — para ver *dónde* surgen); **ASR** corrige ráfagas
  de artefacto (saltos de electrodo, movimiento) sin descartar la ventana; **rechazo
  por umbral** recorta picos de amplitud puntuales; **corrección de la línea base**
  ancla el segmento a un tramo de referencia inicial (útil en análisis tipo ERP) →
  mejor exactitud.
- **Marcadores y segmentos legibles:** en grabaciones largas con muchos marcadores
  (p. ej. 288 ensayos), el visor solo dibuja los **visibles en el rango actual**
  (atenuados, con etiqueta al acercar) y arranca en una ventana de ~30 s, en vez de
  saturar la pantalla. Usa la rueda/arrastre para navegar.

### 2. Extracción de características
- **Qué es:** convierte cada segmento en un vector (potencias por banda δθαβγ +
  medidas temporales: RMS, longitud de línea, Hjorth).
- **Cómo se usa:** pestaña *Dataset* → casillas *Potencias por banda* y/o
  *Características temporales*.
- **Qué ganas:** una representación compacta e interpretable que funciona bien
  con clasificadores clásicos y MLP, incluso con pocos datos.

### 3. Construcción del dataset
- **Qué es:** reúne los segmentos etiquetados de uno o varios CSV en una matriz
  lista para entrenar.
- **Cómo se usa:** en el visor, los **marcadores** (Event Id) se dibujan como
  líneas con su etiqueta (interruptor *Marcadores*), como **referencia visual**
  para decidir dónde segmentar. Arrastra la región y **Crear segmento** con su
  etiqueta (repite con varias clases/CSV); en *Dataset* pulsa **Construir
  dataset** y, opcionalmente, **Guardar dataset**. (Atajo opcional: *Segmentos
  desde marcadores* crea segmentos automáticamente a partir de los marcadores —
  de la **fuente abierta** o, marcando *«Todas las fuentes»*, de **todo el
  proyecto** de una vez.)
- **Ayuda visual:** los segmentos ya creados se **sombrean sobre la señal** con
  un color por clase y su etiqueta (interruptor *Segmentos*), para ver de un
  vistazo qué tramos ya están etiquetados mientras trabajas. Al **pasar el ratón**
  por un segmento se muestra su detalle (clase, rango en segundos y nº de muestras).
- **Qué ganas:** integras varias grabaciones y clases en un conjunto único y
  reproducible; la extracción aprovecha varios núcleos (ver *Rendimiento*).

### 4. Clasificación
- **Cómo se usa:** pestaña *Clasificación* → elige el tipo (aparece su
  configuración) → **Entrenar y añadir al proyecto**. Cada modelo entrenado se
  añade a la lista **«Modelos entrenados»**, donde puedes **Activar** uno,
  ver **Métricas…** (matriz de confusión + por clase), **Exportar…**/**Importar…**
  (.joblib) o **Eliminar**. **Clasificar selección actual** usa el modelo activo.
  Los modelos se guardan con el proyecto (carpeta `models/`).
- **Qué familia conviene:**
  - **Clásicos (RF / SVM / LDA)** sobre características: rápidos y robustos, buena
    línea base. Al seleccionarlos aparece su configuración: el **Random Forest**
    expone nº de árboles, profundidad máxima, mínimo para dividir, nº de
    características y criterio; el **SVM** permite elegir kernel (lineal/RBF/poly/
    sigmoide) y C/gamma/grado.
  - **Riemann (MDM / Tangent+LR) y CSP+LDA** sobre señal cruda: muy efectivos en
    imaginación motora y multiclase, robustos al ruido y con pocos datos.
  - **Redes (MLP / CNN / LSTM / EEGNet)**: aprenden los filtros de los datos;
    **EEGNet** es compacto y específico de EEG. Configurables capa a capa, con la
    capa de entrada y salida indicadas en pantalla.

## Rendimiento (hilos y multiprocessing)

La app reparte el trabajo pesado para no bloquear la interfaz y aprovechar varios
núcleos:

| Operación | Mecanismo | Ganancia |
|---|---|---|
| Preprocesar la vista, construir dataset, entrenar | **Hilos** (`QThread`) | La interfaz sigue fluida durante el cómputo |
| Señal procesada de varias fuentes | **Hilos en paralelo** (scipy/numpy liberan el GIL) | Datasets **multi-CSV** más rápidos |
| Extracción de características | **Multiprocessing** (`ProcessPoolExecutor`) cuando hay ≥ 12 segmentos | Acelera datasets grandes; por debajo va en serie para no pagar el coste de crear procesos |
| Adquisición en vivo | **Hilo** productor + buffer; la UI solo lee | Captura estable sin congelar la pantalla |
| Señal procesada | **Caché en disco** (`cache/`, por firma del pipeline) | Reabrir un proyecto no recalcula filtros costosos (p. ej. ICA) |

**Qué ganas:** respuesta inmediata de la interfaz y menores tiempos de
construcción y entrenamiento en equipos multinúcleo.

## Adquisición en tiempo real (opcional)

Pestaña **Tiempo real** (dock derecho) + vista **Tiempo real** (centro). Eliges
la fuente, **Conectar**, y opcionalmente **Iniciar grabación** (escribe un CSV
nuevo en `recordings/` del proyecto, formato OpenViBE, que puedes añadir como
fuente al terminar).

**Marcadores.** Durante la grabación, escribe una etiqueta y pulsa **Marcar**: el
marcador se guarda en la columna `Event Id`. Esos marcadores se **dibujan sobre
la señal** en el visor (interruptor *Marcadores*) como **ayuda visual** para
etiquetar manualmente las regiones de interés. Como atajo opcional, en la pestaña
**Dataset** → **«Segmentos desde marcadores»** puedes crear segmentos
automáticamente a partir de ellos (ventana en muestras, 0 = hasta el siguiente
marcador). También funciona con CSV de OpenViBE que ya traigan estimulaciones.

> La captura es opcional: si solo quieres procesar CSV, ignora esta pestaña.

### Fuente 1 — Simulado
No requiere nada. Genera 14 canales sintéticos a 128 Hz para probar la interfaz
sin el casco.

### Fuente 5 — Reproducir grabación (archivo)
No requiere hardware: reproduce un **CSV grabado** (los de `recordings/`, o
cualquier CSV de OpenViBE) como si fuera la diadema, a **1× tiempo real** y en una
sola pasada. Al conectarla, el visor en vivo y el modo **Control** funcionan igual
que con una fuente real, así que sirve para **demostrar** el sistema o **validar un
modelo** sobre grabaciones previas sin el EPOC+. (Para clasificar un archivo entero
de una vez y ejecutar un solo movimiento, ver *Control en tiempo real → Controlar
desde archivo grabado*.)

### Fuente 2 — OpenViBE Acquisition Server (LSL)
No hace falta el **Designer**; basta el **Acquisition Server** como driver:
1. Abrir **OpenViBE Acquisition Server**.
2. **Preferences** → sección **LSL** → `LSL_EnableLSLOutput = true`. Anotar el
   nombre del stream de señal (por defecto `openvibeSignal`).
3. **Driver:** el del dispositivo (p. ej. Emotiv) → **Connect** → **Play**.
4. En EEG Studio: fuente *OpenViBE (LSL)*, nombre del stream, **Conectar**.

Requiere `pylsl` (incluido en `requirements.txt`). Entrega EEG **crudo** sin
licencia Cortex, reutilizando un driver ya configurado en el Acquisition Server.

### Fuente 3 — Emotiv EPOC+ (lector integrado) · *CyKit dentro de la app*
Es **CyKit integrado en la app**: la misma técnica (descifrado HID con AES y
clave derivada del nº de serie), pero reimplementada en Python 3.13 y ejecutada
**en el propio proceso**. Así se **elimina el requisito de un Python antiguo** y
no hace falta ni OpenViBE ni ejecutar CyKit aparte.

1. Conecta el receptor USB y empareja el casco.
2. En EEG Studio: fuente *Emotiv EPOC+ (lector integrado)* → modo **Auto** (o
   fija 14/16 bits) → **Conectar**. El modo *Auto* prueba ambas claves y elige
   la que produce señal coherente; al conectar muestra el dispositivo detectado.

Reconoce el dongle por nombre de producto (`EPOC+`, `EEG Signals`…) o por vendor
id. Requiere `hidapi` y `pycryptodome` (en `requirements.txt`). Es la opción
indicada cuando la versión de OpenViBE instalada **no incluye driver Emotiv**
(Emotiv retiró su SDK gratuito) y no se dispone de licencia Cortex.

### Fuente 4 — CyKit / TCP (respaldo, directo del dongle, sin OpenViBE)
`CyKIT.py` lee el EPOC+ del dongle USB y emite por TCP. Es una **alternativa**
completa a OpenViBE (no un complemento). Lánzalo en su propio Python, aparte:

```
python CyKIT.py 127.0.0.1 5151 6 generic+nocounter+noheader+nobattery
```

(modelo `6` = EPOC+ Consumer 16-bit; `5` para Premium). En EEG Studio: fuente
*CyKit / TCP*, con el mismo host y puerto en los que escucha CyKit, y 14 canales.
Ajustar «Columna inicial» si la combinación de banderas cambia el formato de
cada línea (con `nocounter`, los canales empiezan en la columna 0).

**Configurador de CyKit incluido:** en la fuente *CyKit / TCP*, el botón
**«Configurar / lanzar CyKit…»** abre una ventana para activar/desactivar cada
bandera (`openvibe`, `generic`, `nocounter`, `noheader`, `nobattery`, `float`,
`integer`, `info`…) y ajustar las cantidades (`ovdelay`, `ovsamples`); construye
el comando en vivo, lo **copia**, **lanza CyKit** (mostrando su salida) y
**aplica** host/puerto a la fuente (con `nocounter`, fija la columna inicial en 0).
Un ejemplo de comando con todas esas banderas:

```
python CyKIT.py 127.0.0.1 5151 6 openvibe+generic+nocounter+noheader+nobattery+float+ovdelay:100+ovsamples:004
```

| | Necesita OpenViBE | Necesita CyKit aparte | Licencia | Dificultad |
|---|---|---|---|---|
| **Emotiv lector integrado** | No | No | No | Media (drivers USB) |
| **LSL (AS)** | Solo el Acquisition Server | No | No | Baja |
| **CyKit/TCP** | No | Sí | No | Media |
| **Simulado** | No | No | No | Nula (pruebas) |

> En versiones recientes de OpenViBE (p. ej. 2.2.0) **ya no existe driver Emotiv**
> (Emotiv retiró su SDK gratuito) y el driver *LSL* es de entrada (necesita que
> otro programa publique el stream). Sin licencia Cortex Raw EEG, leer el dongle
> exige el descifrado de CyKit — que el **lector integrado** ya incorpora en
> Python 3.13, eliminando los intermediarios y el requisito de un Python antiguo.
> El **lanzador de CyKit** original sigue disponible como respaldo (avisa si el
> intérprete seleccionado es ≥3.10 y autodetecta uno 3.7–3.9).

## Clasificación con redes neuronales (PyTorch)

En la pestaña **Clasificación**, además de Random Forest / SVM / LDA, puedes
elegir tres redes y **configurarlas a detalle**:

- **MLP (características)** — red densa sobre el vector de características.
- **CNN 1D (señal cruda)** — convolucional sobre ventanas de la señal.
- **LSTM (señal cruda)** — recurrente sobre ventanas de la señal.
- **EEGNet (señal cruda)** — CNN compacta específica de EEG (conv temporal →
  conv espacial *depthwise* → conv separable); parámetros F1, D, F2, kernel y
  dropout (doi:10.1088/1741-2552/aace8c).

Además, modelos de **señal cruda no neuronales**: *Riemann — MDM*, *Riemann —
Tangent Space + LR* y *CSP + LDA*, con su propio control de **tamaño de ventana**.

Al elegir una red aparece su editor: **lista de capas** (añadir/quitar), con
**unidades/filtros**, **función de activación por capa**, **dropout** y, según el
tipo, **kernel** (CNN) o **bidireccional** (LSTM); más **épocas**, **batch
size**, **learning rate**, **optimizador** y **tamaño de ventana** (CNN/LSTM). El
editor muestra arriba la **capa de entrada** (con su nº de neuronas) y abajo la
**capa de salida** (= nº de clases), recalculadas según los datos.

Para **SVM**, al seleccionarlo aparece un cuadro con el **kernel** (lineal, RBF,
polinomial, sigmoide) y sus parámetros (C, gamma, grado).

Las redes CNN/LSTM construyen su dataset de **señal cruda** automáticamente a
partir de los segmentos (ventanas de tamaño fijo, recorte/relleno centrado). El
MLP usa el mismo dataset de características que los clasificadores clásicos. La
validación se reporta por *holdout* (entrenar k-fold una red sería muy lento).

### Capas de entrada y salida

- **Capa de salida** (las tres redes): `Linear(…, nº de clases)` con
  `CrossEntropyLoss`; las neuronas de salida = nº de clases del dataset y se
  ajustan solas. Las probabilidades salen de aplicar *softmax* a los logits.
- **Capa de entrada**, según el tipo:
  - **MLP** → vector de características aplanado: primera capa
    `Linear(nº_características, …)`. El nº de características lo fija el dataset
    (potencias de banda + medidas temporales por canal; p. ej. 5 bandas × 14
    canales + 8 medidas × 14 = **182**).
  - **CNN 1D / LSTM** → ventana de señal cruda de forma **(canales, muestras) =
    (14, T)**. La CNN convoluciona a lo largo del tiempo con los 14 canales como
    canales de entrada; la LSTM recorre las T muestras con los 14 canales como
    características por paso.

### Dimensión de las CNN (y si conviene cambiarla)

Se trabaja con **(14, T)**: 14 canales y T muestras temporales.

- **Canales (14):** fijos. `build_raw_dataset` usa siempre todos los canales para
  que todos los segmentos tengan la misma forma.
- **T (tamaño de ventana):** **configurable** en el editor de la red. A 128 Hz:
  `T=512 ≈ 4 s`, `T=256 ≈ 2 s`, `T=128 ≈ 1 s`. Cada segmento se recorta o rellena
  (centrado) hasta T.

¿Conviene cambiar T? Depende del fenómeno:
- Hazlo coherente con la duración de los eventos/épocas. Si el patrón dura ~1 s,
  `T=128–256` basta.
- **Demasiado grande** respecto a los segmentos = mucho relleno con ceros (ruido).
- **Demasiado pequeño** = se pierde contexto temporal.
- El **kernel** de cada capa también es configurable: mayor capta ritmos lentos;
  menor, detalles finos. La red reduce el tiempo con *pooling* y termina en
  `AdaptiveAvgPool1d`, así que T no tiene que ser potencia de 2.

Regla práctica: empieza con T = duración típica del segmento en muestras (p. ej.
una época de 512) y ajusta si la validación no mejora.

> Requiere `torch`. Si no está instalado, la app funciona y solo se deshabilitan
> las opciones de red neuronal. Instalación CPU en Windows:
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`

## Control en tiempo real (clasificación en línea → controlador)

Con un modelo entrenado puedes clasificar la señal **en vivo** y enviar la clase
detectada a un controlador externo (brazo robótico, carrito…). Pestaña **Control**:

1. Entrena o importa uno o varios modelos (pestaña *Clasificación*).
2. Conecta una fuente en la pestaña **Tiempo real** (Simulado, LSL, Emotiv, CyKit).
3. En **Control**: elige el **modelo** (si el proyecto tiene varios), ajusta la
   **ventana** (en **segundos**; al lado se indica a cuántas muestras equivale según la
   frecuencia de la fuente), el **intervalo** y la **confirmación K** (nº de predicciones
   iguales seguidas para confirmar una clase — evita que el controlador oscile).
4. Ajusta la **estabilidad del comando** (ver abajo).
5. Define el **comando por clase** (texto que se envía por cada clase; por defecto
   el nombre de la clase).
6. Elige la **salida**: *Registro* (solo mostrar), *UDP* (host/puerto) o *Puerto
   serie* (Arduino). Pulsa **Iniciar control**.

Cada ventana entrante se procesa con el **mismo pipeline** del proyecto y se
clasifica; cuando una clase se confirma (K iguales seguidas) se envía su comando.
En pantalla ves la predicción actual, su confianza y el último comando enviado,
junto al coste por ventana y cuántas se saltaron.

La clasificación corre **en un hilo aparte**: el temporizador solo toma la ventana
(barato) y despacha. Si el pipeline es caro —con ICA ronda los 100 ms por ventana—
la interfaz sigue respondiendo, y si una ventana tarda más que el intervalo se
**salta** la siguiente en vez de encimarlas (el contador de saltadas lo indica).

### Estabilidad del comando

Confirmar una clase no basta para controlar algo: con K=3 a 4 Hz se confirma cada
~750 ms y la siguiente puede llegar 250 ms después, así que el actuador cambia de
orden sin completar ningún movimiento útil. Dos ajustes lo corrigen:

- **Confianza mínima**: las predicciones por debajo del umbral se ignoran y cortan
  la racha, para que el ruido no sume hacia la K. Si el modelo no da
  probabilidades, el filtro no aplica. (0 = aceptar todas.)
- **Duración de la acción**: una vez confirmada una clase, la acción se **mantiene**
  ese tiempo sin atender predicciones nuevas, dando margen a que el movimiento se
  complete. Con **repetir** activado, el comando se reenvía en cada intervalo
  mientras dura: como cada envío es un pulso/incremento del actuador, repetirlo
  convierte una orden suelta en un movimiento sostenido. Al terminar la retención
  la misma clase puede volver a confirmarse, así que mantener la imaginación motora
  encadena acciones. (0 = reaccionar a cada confirmación, como antes.)

> El controlador externo (tu robot/carrito) solo tiene que **escuchar** los
> comandos: por UDP, un script o microcontrolador que reciba en ese puerto; por
> serie, un Arduino que lea líneas. La salida serie requiere `pyserial` (opcional).

### Controlar desde archivo grabado (sin diadema)

Además del control en vivo, puedes generar un movimiento a partir de una
**grabación previa**, de dos formas:

- **Reproducirla como fuente en vivo:** en *Tiempo real* elige la fuente
  **«Reproducir grabación (archivo)»**, escoge el CSV y **Conectar**; el modo
  *Control* la clasifica en continuo igual que con la diadema.
- **Un archivo → un movimiento:** en la sección **«Controlar desde archivo
  grabado»** de la pestaña *Control*, eliges una grabación (p. ej.
  `Sujeto001_Abajo.csv`) y **«Clasificar y mover»**: se clasifica el archivo
  completo por ventanas (voto mayoritario) y se ejecuta **un** movimiento en el
  actuador del perfil activo. Muestra la **clase esperada** (deducida del nombre del
  archivo) frente a la **predicha**, la confianza y la **exactitud** ventana a
  ventana, y **avisa** si el archivo no encaja con el modelo (p. ej. distinto nº de
  canales) o si la clase no corresponde a un movimiento del brazo.

### Actuador: perfiles de control (brazo MaxArm real / brazo simulado)

El actuador que controlan el D-pad y el clasificador es un **perfil**: **«Brazo
MaxArm (real, HTTP)»** o **«Brazo simulado»** (4DOF SCARA, sin hardware, adaptado de
`Proyecto_RNN`). El brazo simulado se mueve directamente (no usa salida externa) y se
ve en **3D** (si hay PyOpenGL) más dos **proyecciones 2D** (lateral y superior), con
una escena de **alto contraste** (fondo oscuro, rejilla del plano de soporte clara y
brazo turquesa) para distinguir bien fondo, plano y brazo.

Formas de controlarlo:

- **D-pad** de 6 comandos + **HOME**.
- **Modo planar (2D)**: casilla que hace que el efector se mueva sobre un **plano
  vertical colocado enfrente del brazo** (perpendicular a la dirección hacia adelante),
  como una «pantalla» 2D: arriba/abajo = **altura**, izquierda/derecha = **lateral**. El
  plano **no atraviesa el brazo** (queda enfrente; el brazo lo alcanza por detrás), y para
  el movimiento lateral la base gira lo necesario para mantener el efector sobre el plano.
  Su **distancia es configurable** con un slider («Distancia del plano»), acotada al
  **alcance del brazo**. Pensado para etiquetas 2D como las de `señales_finales`, donde
  girar la base en 3D no casa con un movimiento bidimensional. Sin marcar (**3D**),
  arriba/abajo = hombro e izquierda/derecha = giro de base. Agarre/soltar = pinza en ambos
  modos. Casilla y slider en el panel y en la pantalla completa (delegan en la misma, un
  solo estado). En modo planar, la **vista 3D dibuja el plano frontal** (rejilla vertical
  naranja sobre la zona alcanzable).
- **Sliders por articulación** (uno por joint, dentro de sus límites).
- **Clic en las proyecciones 2D** (como en `Proyecto_RNN`): la **vista superior**
  gira la base para apuntar al punto; la **vista lateral** acerca el efector a esa
  altura/distancia (IK aproximada por descenso de coordenadas, respetando límites y
  piso).
- **Pantalla completa** (⛶): el brazo grande con **los mismos controles** al lado
  (D-pad + sliders), además del **control en tiempo real** (selector de modelo, **ventana**
  y **duración de la acción**, Iniciar/Detener y el **comando predicho en grande**) para
  hacer demos sin volver al panel — delega en la pestaña *Control* (mismos ajustes, un solo
  estado), así que no hay un segundo clasificador. Se cierra con **✕ Cerrar** o con **Esc**.

Todos los movimientos respetan los **límites articulares** y el **piso** (z ≥ 0), y
cualquier cambio se refleja en todas las vistas y sliders a la vez.

## Métodos basados en la literatura

Algunas técnicas implementadas y las referencias en que se apoyan:

| Etapa | Método (en la app) | Referencia |
|---|---|---|
| Preprocesamiento | Eliminación de artefactos por **ICA** (rechazo por kurtosis) | Revisión de eliminación de artefactos, doi:10.18280/isi.290124; preprocesamiento y extracción, doi:10.3390/app152212075 |
| Características | Potencias por banda + Hjorth | doi:10.3390/app152212075 |
| Clasificación | **Geometría de Riemann** (MDM, tangent space) | Revisión Riemann, arXiv:2407.20250; filtrado espacial de Riemann (RSF), doi:10.1145/3691521.3691529 |
| Clasificación | **CSP + LDA** | Revisión DL en MI, doi:10.1016/j.neucom.2024.128577; control multiclase EPOC X, doi:10.3389/fninf.2025.1625279 |
| Deep learning | **EEGNet** (CNN compacta) | Lawhern et al., doi:10.1088/1741-2552/aace8c |

**Hoja de ruta** (inspirada en las mismas fuentes, aún no implementada):
EEGNet con atención — AMEEGNet (doi:10.3389/fnbot.2025.1540033), CIACNet
(doi:10.3389/fnins.2025.1543508); **Transformers** — TCFormer
(doi:10.1038/s41598-025-16219-7), SATrans-Net (doi:10.1038/s41598-025-30806-8),
revisión (doi:10.3389/s25051293); **transfer learning** ConvoReleNet
(doi:10.3389/fnins.2025.1691929); reconocimiento de emociones
(doi:10.3390/math13020254); lazo cerrado para neurorehabilitación
(doi:10.2196/72218); control robótico en tiempo real (doi:10.1038/s41467-025-61064-x).

## Arquitectura

```
eeg_studio/
├── config.py            # constantes (canales EPOC+, bandas, rutas)
├── app.py               # arranque de QApplication
├── core/                # lógica de dominio (sin dependencias de UI)
│   ├── csv_loader.py     # lectura de CSV de OpenViBE
│   ├── mat_loader.py     # conversión .mat (BNCI 2a) -> CSV
│   ├── mne_loader.py     # conversión .fif/.edf/.gdf… (MNE) -> CSV
│   ├── recording.py      # grabación inmutable (fuente de solo lectura)
│   ├── preprocessing.py  # pipeline de filtros/referencia/normalización
│   ├── processing.py     # extracción de características (picklable)
│   ├── dataset.py        # datasets de características y de señal cruda
│   ├── classification.py # entrenamiento/predicción (clásicos + redes)
│   ├── neuralnet.py      # redes configurables MLP/CNN/LSTM (PyTorch)
│   ├── changelog.py      # control de cambios (undo/redo + auditoría)
│   └── project.py        # modelo de proyecto (orquesta todo lo anterior)
├── acquisition/         # captura en vivo (opcional)
│   ├── base.py           # StreamSource (productor/consumidor seguro para Qt)
│   ├── simulated.py      # fuente sintética (sin hardware)
│   ├── lsl.py            # OpenViBE Acquisition Server vía LSL (pylsl)
│   ├── emotiv.py         # lector nativo EPOC+ por USB (HID+AES, sin OpenViBE/CyKit)
│   ├── tcp.py            # CyKit / socket TCP genérico (respaldo)
│   ├── playback.py       # reproducir una grabación (CSV) como fuente en vivo
│   └── recorder.py       # grabación a CSV formato OpenViBE
├── inference/           # control en tiempo real (clasificación en línea)
│   ├── online.py         # clasificar ventana / grabación + suavizado de predicciones
│   └── sinks.py          # salida de comandos: registro / UDP / serie
├── workers/             # ejecución asíncrona (QThread)
└── ui/                  # widgets PyQt6 (visor, paneles, ventana principal)
    ├── nn_config.py      # editor de arquitectura de redes neuronales
    └── cykit_launcher.py # configurador/lanzador de CyKit (banderas + cantidades)
```

## Pruebas

Pruebas de humo que cubren núcleo, interfaz (modo *offscreen*), adquisición,
redes, Riemann/CSP, ICA y concurrencia. **No dependen de ningún archivo**: cada
prueba sintetiza sus datos con `tests.sample_csv` (un CSV OpenViBE pequeño y
válido), así que corren en cualquier máquina con un clon limpio — los CSV reales
de `data/raw/EEG/` están en `.gitignore` y pueden faltar.

Batería completa **en paralelo** (recomendado; ~2-3 min frente a ~10 en serie):

```powershell
.\.venv\Scripts\python.exe -m tests.run_all          # todas, en paralelo
.\.venv\Scripts\python.exe -m tests.run_all -k ica   # solo las que casen
```

Una sola prueba (con su salida):

```powershell
$env:QT_QPA_PLATFORM = "offscreen"   # para las pruebas de interfaz
.\.venv\Scripts\python.exe -m tests.smoke_test
```

Suites disponibles (`tests/*.py`): `smoke_test`, `gui_smoke`, `acq_smoke`,
`acq_gui_smoke`, `lsl_smoke`, `params_smoke`, `nn_smoke`, `nn_gui_smoke`,
`emotiv_smoke`, `cykit_smoke`, `svm_smoke`, `ui_extras_smoke`, `riemann_smoke`,
`ica_smoke`, `concurrency_smoke`, `diskcache_smoke`, `tcp_parser_smoke`,
`pipeline_select_smoke`, `example_smoke`, `markers_smoke`, `marker_view_smoke`,
`segment_view_smoke`, `rf_params_smoke`, `online_smoke`, `control_gui_smoke`,
`mat_smoke`, `fif_smoke`, `fif_label_smoke`, `channels_smoke`, `models_smoke`,
`compress_smoke`, `marker_cull_smoke`, `autosave_smoke`, `history_smoke`,
`features_view_smoke`, `missing_source_smoke`, `project_files_smoke`,
`dataset_build_smoke`, `theme_smoke`, `train_progress_smoke`,
`pipeline_toggle_smoke`, `emotiv_mode_smoke`, `quality_smoke`,
`filter_design_smoke`, `eog_exclude_smoke`, `signal_edit_smoke`,
`preload_smoke`, `config_export_smoke`,
`config_import_smoke` (bundle: además detecta los hiperparámetros que trae y los
entrena con los datos locales),
`model_configs_smoke` (configuraciones de modelo: guardar/cargar sin entrenar),
`augment_smoke` (aumento de datos: técnicas y que solo aumente el pliegue de
entrenamiento),
`metrics_plot_smoke`, `split_report_smoke`, `channel_isolate_smoke`,
`model_config_smoke`, `history_tree_smoke`, `signal_tabs_smoke`,
`multi_pipeline_smoke`, `pipeline_ui_smoke`, `live_scale_smoke`,
`live_segment_smoke`, `signal_scale_smoke`, `project_portable_smoke`,
`segment_edit_smoke`, `csv_export_view_smoke`, `source_rename_smoke`,
`orphan_recordings_smoke`, `recording_control_smoke`, `repeat_segment_smoke`,
`arm_control_smoke` (control del brazo MaxArm por HTTP, sin hardware),
`source_panel_smoke` (ordenar la lista de fuentes e indicadores de contenido),
`signal_length_smoke` (fijar la longitud en tiempo de la selección del visor),
`sim_arm_smoke` (brazo simulado 4DOF + perfiles del panel de Control; pantalla completa
con sliders y diálogos al frente; **modo planar 2D** —efector en un plano vertical con
la base fija— y contraste de la escena),
`recording_robust_smoke` (grabación en el hilo productor + fsync + batería),
`stim_smoke` (estimulación sincronizada: núcleo, config, línea de tiempo, grabación,
e importación con aviso de repetidos → sobrescribir/ignorar),
`dock_toggle_smoke` (visor encogible + barra de paneles estilo PyCharm + re-adaptar
tamaño al desplegar un panel oculto),
`welcome_recents_smoke` (renombrar/quitar proyectos recientes en la bienvenida),
`e2e_smoke` (flujo completo de extremo a extremo),
`artifact_steps_smoke` (preprocesamiento: ASR, rechazo por umbral manual/automático
y corrección de la línea base),
`file_control_smoke` (controlar el brazo desde una grabación: fuente de reproducción,
`classify_recording` y la sección one-shot del panel de Control),
`ica_topomap_smoke` (mapas topográficos de los componentes ICA: descomposición,
posiciones de electrodos, figura y botón/cableado en el panel),
`signal_controls_smoke` (barra de controles reacomodable del visor de señal y del
visor en vivo, con expandir/compactar),
`multiclass_smoke` (estrategia multiclase OvO/OvR: nº de binarios, compatibilidad de
«nativa», persistencia, CSP dentro de cada binario y selector en la interfaz),
`sources_group_smoke` (panel de Fuentes: agrupado por sujeto plegable + buscador),
`live_names_import_smoke` (el visor en vivo usa los alias de canal del proyecto y
respeta los canales excluidos —mismos nombres, colores y canales que «Análisis
(CSV)»— sin recortar la grabación; e importar un dataset .npz),
`control_online_smoke` (control en tiempo real: la clasificación corre fuera del hilo
de la interfaz sin encimar ventanas, la retención sostiene y repite la acción
confirmada, el umbral de confianza filtra, y al detener se descartan las ventanas
rezagadas sin tocar la salida ya cerrada),
`launch_smoke` (la app arranca maximizada: `app.main` usa `showMaximized`).
