# Métricas de TMTV (T22)

La implementación está en `src/lymphoma/evaluation/tmtv.py`. TMTV se calcula como el número de vóxeles positivos de una máscara binaria multiplicado por el volumen físico del vóxel, derivado de la matriz afín NIfTI en mm³ y convertido a mL. T22 usa la rejilla procesada isotópica de 3 mm, coherente con `configs/preprocess.yaml`, T13 y las métricas voxelarias de T20. El volumen esperado es 0,027 mL por vóxel; el código lo deriva de la afín y valida que corresponda a 3 mm.

## Cálculo por paciente

`tmtv_metrics_from_files` recibe pares de máscaras de referencia y predicción con `patient_id` y `study_id`. T10 selecciona un único estudio basal por paciente. Las máscaras deben ser volúmenes 3D binarios y compartir forma, afín y rejilla isotópica de 3 mm. La función no las remuestrea. La referencia es la máscara procesada de T13 y la predicción conserva esa geometría; no se combina el `tmtv_ml` original del manifiesto con una predicción en 3 mm.

La tabla devuelta contiene `patient_id`, `study_id`, `tmtv_ref_ml`, `tmtv_pred_ml`, `tmtv_absolute_error_ml` y `tmtv_relative_error`. Se integra con la tabla de métricas por paciente de T20 mediante `merge_tmtv_metrics`, usando `patient_id` como clave y conservando `study_id` desde la tabla de TMTV.

## Acuerdo entre pacientes

`tmtv_agreement` calcula el error absoluto y relativo firmado, el sesgo y límites de acuerdo de Bland–Altman (media de diferencias ± 1,96 SD), ICC(A,1) y su IC95% percentil por bootstrap de pacientes. Spearman rho y p se incluyen como complemento, no como medida de acuerdo. La semilla y el número de réplicas se pasan como argumentos; las configuraciones baseline declaran `evaluation.tmtv_bootstrap_seed: 13` y `evaluation.tmtv_bootstrap_replicates: 2000` para que el runner los suministre. La semilla global de entrenamiento y la del bootstrap T22 son 13.

Los pacientes con TMTV de referencia cero se conservan en la tabla por paciente, con error relativo NaN, y se excluyen de Bland–Altman, ICC y Spearman. Así se mantiene la separación de controles negativos de T20; su TMTV predicho se puede usar para reportar falsos positivos por paciente. Los estadísticos de acuerdo se calculan solo en pacientes con linfoma y TMTV de referencia positivo.

## Decisión de rejilla

El equipo acordó el 2026-12-24 calcular TMTV en la rejilla procesada isotópica de 3 mm, coherente con T13 y con las métricas voxelarias de T20. Las máscaras de referencia y predicción deben compartir forma y afín; el código deriva el volumen físico de la afín y no remuestrea. El `tmtv_ml` original del manifiesto se conserva como dato de referencia/QC, pero no se combina con una predicción calculada en 3 mm.

Los controles negativos se conservan y se informan aparte, como en T20; su error relativo no se calcula porque la referencia es cero.
