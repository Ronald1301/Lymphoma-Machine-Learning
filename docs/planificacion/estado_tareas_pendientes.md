# Estado de tareas pendientes y acuerdos por fase

**Corte del estado de GitHub:** 13 de diciembre de 2026
**Fuente de reparto y dependencias:** [`issues_tareas.md`](issues_tareas.md)
**Diseño técnico:** [`plan_experimental.md`](../metodologia/plan_experimental.md) y [`contratos.md`](../contratos.md)

Este documento permite distinguir cuatro estados que el tablero por sí solo mezcla:

- **Integrado:** código ya entró en `main`.
- **Issue abierto:** falta completar, evidenciar o cerrar sus criterios de aceptación, aunque el código relacionado se haya integrado.
- **PR en revisión:** el cambio aún no está en `main`; la revisión solicitada y las comprobaciones determinan el siguiente paso.
- **Bloqueado por acuerdo/dependencia:** no conviene implementar o congelar la siguiente salida hasta que exista la decisión o entrada indicada.

Los issues abiertos no se consideran completos por inferencia. Antes de cerrarlos, el responsable debe enlazar el PR y comprobar cada criterio de aceptación.

## Decisiones que desbloquean trabajo

| Acuerdo | Quién participa | Qué debe quedar escrito | Desbloquea |
|---|---|---|---|
| Cohorte final: muestra del proyecto (48 pacientes de linfoma) o catálogo filtrado (144 pacientes) | Los cuatro; coordina Ronald | Fuente y lista de IDs que efectivamente se procesará; conteo distinto de pacientes/estudios; criterio basal y exclusiones | T10 y luego T11; también dimensiona T24 y los entrenamientos |
| Esquema de partición | Los cuatro, después del acuerdo de cohorte | Con menos de 120 pacientes: 5-fold CV de desarrollo + hold-out mínimo de test; con 120 o más: 70/15/15. Para 5-fold: hold-out, reparto de folds y reducción de épocas/pasos | T10 y T11 |
| Metadatos con fecha ausente o basalidad dudosa | Dylan (T07) + Abel (T08), revisión de Ronald | Si se excluye, se conserva como no determinable o se resuelve manualmente; razón trazable por estudio | Cierre fiable de T08/T09 y manifiesto final |
| Rejilla de cálculo de métricas | Productores de datos y métricas: Agustín, Ronald, Dylan y Abel | Métricas en la rejilla procesada de 3 mm o predicción vuelta a la rejilla original; mantener `suv.nii.gz` original para TMTV | T20–T22 y contrato de resultados |
| Criterio de mejor checkpoint | Ronald y Dylan (T18), acuerdo antes de entrenar | Fórmula Dice con penalización FPV/FNV, frecuencia de validación, paciencia y métrica que se maximiza | T18, T24 y T25/T26 |
| Acceso a GPU y ubicación compartida de caché | Los cuatro | Prueba real por cuenta, proveedor/ubicación, acceso, cuota y tamaño de caché; no usar datos médicos en espacio público | T05, T14 y T24 |
| Alcance/fecha con el profesor | Ronald y Agustín | Respuesta o constancia de que aún está pendiente; fecha estimada no se presenta como confirmada | Cierre de T06 y comunicación del alcance |

### Discrepancia de conteos para T10

El sample disponible contiene 60 pacientes: 48 con diagnóstico de linfoma y 12 negativos. El catálogo filtrado contiene 144 pacientes con linfoma. Son cohortes distintas; **no se debe elegir el umbral de 120 usando el catálogo si el entrenamiento se hará solo con el sample**. El conteo que determina el split debe salir del manifiesto final que pasará QC y se incluirá en el estudio. No crear ni modificar `data/splits/splits.json` antes de esa decisión y de T11.

## Pendientes por fase

### Fase 0 — Arranque

| Tarea | Estado al corte | Para terminar |
|---|---|---|
| T05 (#2) cuentas y acceso a datos | Issue abierto; PR #58 abierto, sin revisor solicitado y sin actividad reciente | Completar evidencias actuales de cada cuenta/GPU y acordar almacenamiento/cuota. Revisar que no se planee descargar el dataset completo. Actualizar el PR y solicitar revisión según el anillo. |
| T06 (#3) alcance y fecha con el profesor | Issue abierto; PR #59 abierto, sin revisor solicitado y sin actividad reciente | Añadir respuesta/estado verificable del profesor, separar lo confirmado de lo estimado y cerrar criterios en issue/PR. |
| T04 (#6) convenciones y revisión cruzada | Issue cerrado; PR #60 fusionado y workflow `review-cycle` activo | Falta exigir `review-cycle` y `tests` como checks requeridos en la protección de `main`: hoy exige PR, una aprobación y resolución de conversaciones, pero no lista checks, así que un PR con CI en rojo puede fusionarse. |

### Fase 1 — Datos

| Tarea | Estado al corte | Para terminar / dependencia |
|---|---|---|
| T07 (#7) descarga y manifiesto | Issue cerrado; código de adquisición/manifiesto integrado | Verificar que el subconjunto efectivamente disponible y sus rutas corresponden al alcance acordado en T10. |
| T08 (#11) filtro de linfoma | PR #62 integrado; issue cerrado con sus criterios sin marcar | Confirmar que el manifiesto consumido por el pipeline agrupa estudios completos y no series sueltas; revisar IDs de paciente/estudio, fechas basales y registro de exclusión. Cerrar issue solo con conteos reproducibles y criterios completos. |
| T09 (#16) QC | PR #64 integrado; issue cerrado con sus criterios sin marcar | Confirmar evidencia de geometría, pares PET/CT y máscaras para la cohorte final; documentar exclusiones y revisar tests/resultados. |
| T10 (#17) decisión de split | Abierto; depende de T08; PR #81 propone el esquema y espera la confirmación de los cuatro | Acordar cohorte final y protocolo de CV/hold-out con los cuatro; dejar la decisión en `docs/decisiones.md`. No congelar splits antes de esto. |
| T11 (#22) split por paciente | PR #82 abierto; responsable Agustín; depende de T09 y T10 | Implementar con semilla 42, comprobar disyunción de pacientes entre conjuntos, añadir test y versionar el archivo acordado. No cambiarlo una vez congelado. |
| T12 (#23) PET/SUV | PR #65 integrado; issue abierto | Verificar criterios: SUV correcto o conversión con metadatos, conservar SUV original, `log1p` y escalado robusto; revisar pruebas y cohortes de entrada antes de cerrar. |
| T13 (#24) CT/geometría | PR #77 integrado; issue cerrado con sus criterios sin marcar | Verificar HU, resample isotrópico, recorte y alineación contra la cohorte elegida; completar evidencia/test y cierre del issue. |
| T14 (#27) caché y revisión visual | PR #70 cerrado sin fusionar; lo reemplaza PR #76, abierto y a la espera de la revisión de Ronald | Abel debe documentar quién revisó 2–3 casos por integrante (10 en total como mínimo), la corrida de caché y cómo se compartirá privadamente. El diff de capturas por sí solo no acredita esos criterios. |

### Fase 2 — Código base

| Tarea | Estado al corte | Para terminar / dependencia |
|---|---|---|
| T15 (#8) Dataset/DataLoader MONAI | PR #78 integrado; issue cerrado con sus criterios sin marcar (PR #84 corrigió la prueba de rutas en Windows) | Falta que su salida se pruebe con la caché real y con el split congelado (T11) cuando existan. |
| T16 (#12) aumentaciones conjuntas | PR #63 cerrado sin fusionar; lo reemplaza PR #75, abierto y a la espera de la revisión de Ronald | Abel debe mover parámetros a configuración, añadir TorchIO vía `uv`/`pyproject.toml`/`uv.lock` y reforzar pruebas de alineación PET/CT/máscara. |
| T17 (#13) SegResNet | PR #71 integrado; issue cerrado con sus criterios sin marcar | El criterio de capacidad equivalente PET+CT/PET-only queda fijado por un test que lee las configs reales (PR de paridad de parámetros). Falta confirmar el modelo contra la salida real de T15. |
| T18 (#18) loss y entrenamiento reanudable | PR #73 contiene aporte parcial de Ronald; issue compartido sigue abierto | Loss Dice+BCE probada; Ronald y Dylan deben acordar e integrar loop, validación, métrica de selección, logging, checkpoint periódico y reanudación. Definir selección antes de entrenar. Decidir también si el Dice es por parche o por lote (`batch_dice` en `training.loss`): con parches vacíos el Dice por parche casi no aporta gradiente. |
| T19 (#19) sliding-window | Abierto; responsable Dylan; T17 ya está integrado | Entregar predicción probabilística/binaria, overlap 0,5 y geometría NIfTI compatible con la máscara. |
| T20 (#9) métricas voxelarias | PR #85 abierto; responsable Agustín | Dice, FPV/FNV en mL, negativos separados y pruebas con casos manuales; fijar contrato CSV. |
| T21 (#14) métricas de lesión | PR #86 abierto; responsable Agustín; depende de T20 | Matching 26-conectado, IoU >0,10, sensibilidad, FP/paciente y tamaños; documentar reglas para componentes fusionados/fragmentados. |
| T22 (#15) TMTV | PR #72 abierto, pendiente de la revisión de Agustín | Agustín debe revisar; integrar las filas/columnas con contrato final de T20. Incluye error, Bland–Altman e ICC(A,1) con IC95%. |
| T23 (#25) pruebas/CI | Issue compartido abierto | Cada quien añade/ajusta tests de su módulo. El workflow `tests` (PR #80) ya ejecuta pytest en cada PR, pero no es un check requerido. El run completo local tuvo errores de acceso a temporales de Windows; debe repetirse en entorno compatible/CI y corregirse o documentarse. |

### Fase 3 — Baselines

No se puede cerrar hasta que T14 y T18 estén listos y pase T24.

| Tarea | Estado/puerta | Para terminar |
|---|---|---|
| T24 (#28) smoke test de todos | Abierto; depende de T14 y T18 | Cada integrante prueba 2–4 casos/10–20 épocas en su cuenta GPU; registra loss, tiempo/época y VRAM. No lanzar entrenamientos largos antes de ver que aprende y reanuda. |
| T25 (#31) PET+CT; T26 (#32) PET-only | Abiertos; dependen de T24 | Entrenar con mismo presupuesto/configuración, semilla 42 y checkpoints/logs; PET-only como ablación comparable. |
| T27 (#34), T28 (#35) validación y congelación | Abiertos; dependen de T25 y T26 | Comparar en validación, revisar FP fisiológicos y congelar umbral/postprocesado de forma auditable. No usar test para seleccionar. |

### Fase 4 — Mejoras

| Tarea | Estado/puerta | Para terminar |
|---|---|---|
| T29 (#20), T30 (#36) desalineación y entrenamiento | Abiertos; T29 depende T16; T30 depende T25/T29 | Aplicar perturbación solo a CT, testearlo y entrenar con configuración equivalente al baseline. |
| T31 (#33) semilla 43 | Abierto; depende T24 | Correr baseline adicional y guardar resultados para variabilidad. Se puede recortar si aprieta el tiempo. |
| T32 (#26) stress test sintético | Abierto; responsable Ronald; depende T19 | Generar shifts leve/moderado en CT y salidas por condición; no alterar PET/máscara. Acordar nombres/rutas de experimentos. |
| T33 (#21) estadística | Abierto; responsable Abel; depende T22 | Wilcoxon pareado, bootstrap por paciente, Holm, IC95% y tamaño de efecto; probar con validación antes del test. |
| T34/T35 (#29/#37) prior anatómico | Abiertos y opcionales | Solo iniciar si la ruta obligatoria progresa; no hacer exclusión rígida de órganos. |

### Fase 5 — Evaluación

Todas estas tareas deben esperar a que el test se abra formalmente en T36, una sola vez.

| Tarea | Estado/puerta | Para terminar |
|---|---|---|
| T36 (#39) congelación y test | Abierto; Ronald; depende T28 y T30 | Acuerdo escrito de los cuatro: modelo, umbral y postprocesado congelados; ejecutar test una única vez y guardar artefactos. |
| T37 (#40), T38 (#41), T39 (#42) métricas/robustez/TMTV | Abiertos; dependen T36; T38 también T32 | Resultados por paciente y condición, métricas voxel/lesión, Bland–Altman e ICC con IC. |
| T40 (#44), T41 (#45) estadística y análisis de error | Abiertos; responsable Abel | Comparaciones pareadas con Holm/IC, análisis por tamaño/órgano; si test <20 pacientes, reportar como exploratorio. |
| T42 (#48) veredicto H1–H4 | Abierto; Ronald; depende T38/T40/T41 | Tabla de hipótesis y evidencia, indicando confirmada/no confirmada/inconclusa sin exceder los resultados. |

### Fase 6 — Despliegue

| Tarea | Estado/puerta | Para terminar |
|---|---|---|
| T43 (#43) ONNX | Abierto; Dylan; depende T36 | Exportar opset 17, validar equivalencia numérica; documentar plan alternativo si falla. |
| T44 (#46) benchmark CPU y T45 (#47) demo | Abiertos; dependen T43 | Medir latencia/memoria real; crear inferencia demo y probarla. |
| T46 (#49) documentación | Abierto; Ronald; depende T44 | Registrar cifras medidas y límites; no afirmar aceleración NPU sin medición. |
| T47 (#50) INT8/NPU | Abierto y opcional | Hacer solo con tiempo y calibración representativa; reportar fallback CPU si ocurre. |

### Fase 7 — Informe y entrega

| Tarea | Estado/puerta | Para terminar |
|---|---|---|
| T48/T49 (#10/#30) estructura e informe de datos | Abiertos; Agustín (PR #87 de T48 abierto); T49 depende T11/T14 | Incorporar datos reales, exclusiones, split, preprocesado y decisiones. |
| T50 (#38) modelo/entrenamiento | Abierto; Ronald; depende T18/T25 | Describir configuración y corridas desde archivos/configs/logs reales. |
| T51 (#51) resultados; T53 (#52) reproducibilidad | Abiertos; Dylan/Abel; dependen de resultados de fases posteriores | Figuras generadas por scripts, versiones, semillas, hash del split y ejecución limpia documentados. |
| T52 (#53) limitaciones | Abierto; Ronald; depende T42 | Limitar afirmaciones a la evidencia y declarar tamaño de cohorte, test y entorno. |
| T54/T55 (#54/#55) revisión final y entrega | Abiertos; compartidos | Verificación cruzada de cifras y citas; ensayo y entrega solo tras completar T54. |

## Orden recomendado para cerrar fases

1. **Cerrar T05/T06 y la configuración de revisión**: aclarar cuentas/alcance; hacer obligatorios los checks `review-cycle` y `tests` en la protección de `main` (el PR #60 ya está fusionado).
2. **Cerrar la evidencia de datos**: revisión de Ronald a #75/#76 (reemplazan a #63/#70); validar T08/T09/T12/T13; elegir cohorte y registrar T10; después Agustín congela T11.
3. **Cerrar fase 2 por interfaces**: T15 → T16/T17 → T18/T19; T20 → T21/T22; completar T23/CI. Revisar los PRs #72, #73, #75 y #76 y solicitar re-review después de cambios.
4. **Solo entonces T24**: prueba corta en las cuentas disponibles. Si falla, ajustar código/configuración antes de gastar sesiones de 6–10 h.
5. **Baselines y validación antes de mejoras**: T25/T26 → T27/T28 → T29/T30 y tareas de evaluación.
6. **Proteger la validez**: congelar split antes de entrenar; reservar test hasta T36; no convertir resultados de validación en resultados de test.

## Estado de verificaciones

- `main` sigue siendo la rama predeterminada y exige PR + una aprobación y resolución de conversaciones.
- En la protección consultada, `required_status_checks` está vacío; el check de ciclo de revisión todavía no es obligatorio.
- Los PR #63 y #70 se cerraron sin fusionar; los reemplazan #75 y #76, que esperan la revisión de Ronald.
- PR #71 (T17) se fusionó; #72 (T22) y #73 (aporte parcial T18) siguen abiertos con Agustín solicitado como revisor.
- No se suben datos crudos, cachés, checkpoints ni volúmenes NIfTI en este documento. Mantener resultados pequeños y reproducibles según `.gitignore` y `AGENTS.md`.
