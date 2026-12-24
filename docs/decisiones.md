# Decisiones del proyecto

## T06 — Confirmación del alcance con el profesor

**Estado:** pendiente; no cerrar.
**Responsable:** Ronald.
**Revisor:** Agustin.
**Fecha de actualización:** 2026-11-16.

### Propuesta que se desea validar

Segmentación 3D de lesiones de linfoma en FDG-PET/CT basal, evaluada a nivel de vóxel, lesión y paciente/TMTV. No se plantea predecir respuesta terapéutica. El plan y las hipótesis siguen siendo una propuesta hasta recibir respuesta del profesor.

### Hipótesis H1–H4

- **H1:** SegResNet 3D con PET+CT supera a la misma arquitectura PET-only en Dice y FNV, sin aumentar excesivamente FPV.
- **H2:** la aumentación de desalineación PET/CT reduce la degradación del rendimiento ante desplazamientos sintéticos sin perjudicar significativamente los resultados en imágenes limpias.
- **H3 (opcional):** un prior anatómico suave reduce FPV en órganos con captación fisiológica sin reducir la sensibilidad para lesiones extranodales.
- **H4:** una mejora en Dice no garantiza mejor acuerdo de TMTV; ambas dimensiones se evalúan por separado.

### Fecha y confirmación

Ronald estima que la fecha de entrega será a principios de enero. Es una estimación del equipo, no una fecha confirmada por el profesor. La confirmación de la fecha, el formato del informe y la aceptación del alcance e hipótesis siguen pendientes.

### Para cerrar T06

- [ ] Confirmar con el profesor el objetivo y el alcance.
- [ ] Validar las hipótesis H1–H4, incluida la opcionalidad de H3.
- [ ] Confirmar fecha de entrega (la estimación actual es principios de enero) y formato del informe.
- [ ] Registrar aquí la respuesta y la fecha de confirmación.

## Semilla global - decision del 2026-12-14

Ronald decidio usar la semilla 13 en el proyecto. Se actualizaron las configuraciones, los valores por defecto, las pruebas y la documentacion. El split de 144 pacientes se regenero desde el mismo manifiesto y cambio la asignacion de test y folds. El equipo debe usar el nuevo `data/splits/splits.json` y no mezclar resultados de la version anterior. La semilla 42 en `docs/reproducibilidad/licencia_datos.md` es procedencia historica del muestreo de la cohorte, no una semilla de entrenamiento.
## T10 — Esquema de partición

**Estado:** acordado, según comunicó Agustin el 2026-12-13. Cada integrante lo confirma en el PR o en el issue #17.
**Responsables:** Ronald, Agustin, Dylan y Abel.
**Desbloquea:** T11 (#22).

### Decisión

1. **Esquema:** validación cruzada por paciente con k = 5 (`mode: 5fold`), más un hold-out de test.
2. **Cohorte:** los 144 pacientes con linfoma de `data/manifest.csv`, con un estudio basal por paciente.
3. **Test:** 22 pacientes (15 %), fuera de los cinco folds. Se usa una sola vez, en T36.
4. **Desarrollo:** los otros 122 pacientes, en 5 folds. Cada uno está en validación exactamente una vez.
5. **Estratificación:** por presencia de lesión y cuartiles de TMTV, con semilla 13.
6. **Controles negativos:** los 36 pacientes sin lesiones quedan fuera de los folds y del test. Ver [más abajo](#por-qué-los-negativos-no-se-entrenan).

Esta decisión sustituye a la regla anterior, que fijaba 70/15/15 con 120 pacientes o más. Se actualizan con ella `AGENTS.md`, `docs/contratos.md` y el plan experimental.

### Por qué 5-fold y no 70/15/15

Con 144 pacientes, la regla anterior daba 100 de entrenamiento, 22 de validación y 22 de test. El test tiene el mismo tamaño en los dos esquemas. Lo que cambia es el desarrollo:

- **Validación con más pacientes.** Cada uno de los 122 se valida una vez, con un modelo que no lo vio al entrenar. Las decisiones de validación se apoyan en 122 pacientes y no en 22, muy pocos para una carga tumoral tan variable.
- **Comparaciones pareadas.** Todas las configuraciones se evalúan sobre los mismos 122 pacientes y con los mismos folds.
- **Menos dependencia de una partición.** Se puede informar la variación entre folds. Los cinco modelos comparten datos de entrenamiento, así que no equivalen a cinco repeticiones independientes.
- **Sin perder entrenamiento.** Cada modelo entrena con 97–98 pacientes, casi los mismos que los 100 de 70/15/15.

El coste es entrenar cinco veces cada configuración.

### Por qué los negativos no se entrenan

- **Cohorte independiente.** Los 36 negativos sirven para medir falsos positivos en pacientes sin lesiones. Por eso no se usan para entrenar ni para elegir el umbral o el postprocesado. Se informan aparte, porque su Dice no está definido.
- **El modelo sí ve tejido sano.** El 40 % de los parches de entrenamiento son negativos y salen de los pacientes con linfoma.
- **Limitación.** El modelo no aprende de ningún paciente sin enfermedad, así que es esperable que marque más falsos positivos que uno entrenado también con negativos. El resultado se interpreta como una cota superior esperable, no demostrada: para comprobarlo habría que entrenar esa variante.

### Cohorte

- Los 144 pacientes son los mismos que `results/manifest_lymphoma.csv` (T08): no queda ningún paciente con linfoma fuera.
- Todos tienen máscara con lesiones, y volumen y fecha registrados en el manifiesto.
- Con 22 pacientes en test se supera el mínimo de 20 de la regla 6, pero por poco: si se excluyen tres o más pacientes de test, los resultados pasan a ser exploratorios.

### Coste y reparto (propuesta, por confirmar)

Cada configuración se entrena cinco veces. Baseline PET+CT, PET-only y desalineación suman 15 entrenamientos en lugar de 3.

- **Presupuesto por fold:** máximo de 100 épocas en lugar de 250, igual para todos los folds y todas las configuraciones comparadas.
- **Reparto:** fold 0 Ronald, fold 1 Agustin, fold 2 Dylan, fold 3 Abel y fold 4 quien tenga cuota de GPU libre.

Cambiar estos dos puntos no afecta a `splits.json`.

### Pendiente

- [ ] Control de calidad (T09) ejecutado sobre los 144 pacientes, con `results/qc_report.md` versionado. El issue #16 está cerrado, pero el informe no está en el repositorio.

Si el control de calidad descarta un estudio, se marca con `include = false` en el manifiesto y `splits.json` no se toca.

## T14 — Ubicación y consumo de la caché

**Estado:** decisión operativa de Ronald, 2026-12-17; falta validación del consumo con T15 en Kaggle o Colab.

1. La copia completa y compartida de los volúmenes procesados permanece en `cache/` del dataset público `lymphoma-ml-uh/fdg-pet-ct-lesions`. Esa copia contiene 180 estudios y ocupa 11,259,435,956 bytes según la verificación de Kaggle.
2. No se mantiene una copia persistente de la caché en las laptops. Hugging Face es la fuente de referencia para el equipo.
3. Cada sesión de Kaggle/Colab descarga a su espacio temporal únicamente los estudios train/validation del fold, verifica todos los archivos contra los SHA-256 del inventario y los deja en `data/processed/` para el DataLoader MONAI existente. El test y los pacientes fuera de los folds no se descargan.
4. La caché derivada también es pública porque el dataset de Hugging Face es público. Tokens de lectura/escritura se guardan como secretos y no se versionan.
5. La ejecución del fetcher y un batch real de T15 en la nube son evidencia pendiente antes de cerrar T14 (#27). Los checkpoints y resultados se guardan aparte y corresponden a T18.


## T22 ? Rejilla para las métricas de TMTV

**Estado:** acuerdo del equipo, 2026-12-24: calcular las métricas de TMTV en la rejilla procesada isotópica de 3 mm.

- Usar `data/processed/<study_id>/mask.nii.gz` como referencia y la predicción binaria en exactamente la misma forma y afín.
- Calcular TMTV de referencia y predicho con el volumen físico derivado de la afín (0,027 mL esperado por vóxel). No mezclar el `tmtv_ml` original del manifiesto con una predicción de 3 mm.
- Usar el único estudio basal por paciente fijado en T10. Los controles negativos se conservan y se informan aparte; su error relativo no está definido.
- Integrar las métricas de TMTV en la tabla por paciente de T20 mediante `patient_id`, preservando `study_id` desde la fila TMTV.
- Reportar Bland–Altman, ICC(A,1) con IC95% por bootstrap y Spearman como complemento. Usar semilla 13 y 2.000 réplicas.
- Reservar el test para T36; no elegir umbrales ni reglas con esos datos.
