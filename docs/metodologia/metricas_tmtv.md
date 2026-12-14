# Métricas de TMTV (T22)

La implementación está en `src/lymphoma/evaluation/tmtv.py`. TMTV se calcula
como el número de vóxeles positivos de una máscara binaria multiplicado por el
volumen físico del vóxel, derivado de la matriz afín NIfTI en mm³ y convertido
a mL.

## Cálculo por paciente

`tmtv_metrics_from_files` recibe pares de máscaras de referencia y predicción,
con `patient_id` y `study_id`. Se selecciona un estudio basal por paciente antes
de llamar a la función; se rechazan pacientes o estudios duplicados. Las máscaras
deben ser volúmenes 3D binarios y compartir forma y afín. La función no las
remuestrea ni decide qué rejilla usar.

La tabla devuelta contiene `patient_id`, `study_id`, `tmtv_ref_ml`,
`tmtv_pred_ml`, `tmtv_absolute_error_ml` y `tmtv_relative_error`. Puede añadirse
a la tabla de métricas por estudio con `merge_tmtv_metrics`, que une por
`study_id` y conserva las otras métricas.

## Acuerdo entre pacientes

`tmtv_agreement` calcula el error absoluto y relativo firmado, el sesgo y límites
de acuerdo de Bland–Altman (media de diferencias ± 1,96 SD), ICC(A,1) y su IC95%
percentil por bootstrap de pacientes. Spearman rho y p se incluyen como
complemento, no como medida de acuerdo. La semilla y el número de réplicas se
pasan como argumentos.

Cuando la referencia vale cero, el error relativo no está definido. La política
predeterminada en el lector de archivos devuelve NaN para esa fila, manteniendo
el caso en el error absoluto y en las estimaciones de acuerdo; puede usarse
`on_zero_reference="raise"` para exigir que esos casos se separen previamente.

## Decisiones pendientes para la integración

El punto abierto 2 de `docs/contratos.md` deja al equipo decidir entre calcular
las métricas en la rejilla procesada de 3 mm o llevar las predicciones a la
rejilla original. Este módulo acepta cualquiera de las dos, siempre que ambas
máscaras de cada par ya estén en la misma rejilla. No se debe cerrar T22 ni
producir el CSV definitivo hasta que el equipo confirme la rejilla y el criterio
para elegir el estudio basal cuando haya más de un estudio por paciente.
