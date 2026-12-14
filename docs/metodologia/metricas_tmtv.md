# Métricas de TMTV (T22)

La implementación está en `src/lymphoma/evaluation/tmtv.py`. TMTV se calcula
como el número de vóxeles positivos de una máscara binaria multiplicado por el
volumen físico del vóxel, derivado de la matriz afín NIfTI en mm³ y convertido
a mL. T22 usa la rejilla procesada isotrópica de 3 mm, en coherencia con
`configs/preprocess.yaml`, T13 y las métricas de vóxel de T20. Para esa rejilla
el volumen esperado es 0,027 mL por vóxel; el código deriva el valor de la afín
y valida que corresponda a 3 mm.

## Cálculo por paciente

`tmtv_metrics_from_files` recibe pares de máscaras de referencia y predicción,
con `patient_id` y `study_id`. Se selecciona el estudio basal por paciente antes
de llamar a la función; se rechazan pacientes o estudios duplicados. Las máscaras
deben ser volúmenes 3D binarios y compartir forma, afín y rejilla isotrópica de
3 mm. La función no las remuestrea. La máscara de referencia es la máscara
procesada de T13 y la predicción debe conservar su geometría; no se combina la
TMTV original del manifiesto con una predicción en 3 mm.

La tabla devuelta contiene `patient_id`, `study_id`, `tmtv_ref_ml`,
`tmtv_pred_ml`, `tmtv_absolute_error_ml` y `tmtv_relative_error`. Puede añadirse
a la tabla de métricas por estudio con `merge_tmtv_metrics`, que une por
`study_id` y conserva las otras métricas.

## Acuerdo entre pacientes

`tmtv_agreement` calcula el error absoluto y relativo firmado, el sesgo y límites
de acuerdo de Bland–Altman (media de diferencias ± 1,96 SD), ICC(A,1) y su IC95%
percentil por bootstrap de pacientes. Spearman rho y p se incluyen como
complemento, no como medida de acuerdo. La semilla y el número de réplicas se
pasan como argumentos; las configuraciones baseline declaran
`evaluation.tmtv_bootstrap_seed: 13` y `evaluation.tmtv_bootstrap_replicates: 2000`
para que el runner los suministre. Esto no cambia la semilla global de
entrenamiento, que sigue fijada en 42.

Los pacientes con TMTV de referencia cero se conservan en la tabla por estudio,
con error relativo NaN, y se excluyen de Bland–Altman, ICC y Spearman. Así se
mantiene la separación de controles negativos de T20; su TMTV predicho se puede
usar para reportar falsos positivos por paciente. Los estadísticos de acuerdo
se calculan solo en pacientes con linfoma y TMTV de referencia positivo.

## Decisión y pendientes para la integración

Ronald seleccionó la rejilla procesada de 3 mm para T22, dado que T13 la usa para
el modelo y T20 calcula sus métricas en la geometría de los volúmenes procesados.
Queda registrar la confirmación del equipo en `docs/contratos.md` antes de cerrar
el punto abierto 2. La selección de un estudio basal se rige por T10: un estudio
basal por paciente. Los controles negativos quedan fuera de los folds/test y se
informan aparte, como en T20; su error relativo no se calcula porque la
referencia es cero.
