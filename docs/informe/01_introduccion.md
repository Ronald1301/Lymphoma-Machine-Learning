# 1. Introducción

## 1.1 Problema

La tomografía por emisión de positrones con fluorodesoxiglucosa combinada con tomografía computarizada (FDG-PET/CT) es la técnica de referencia para estadificar los linfomas ávidos por FDG y valorar su respuesta al tratamiento [1,2]. A partir de la imagen basal se puede calcular el volumen metabólico tumoral total (TMTV), un indicador de la carga tumoral asociado con el pronóstico en linfoma folicular, linfoma de Hodgkin y linfoma difuso de células B grandes [5,6,10–12].

Calcular el TMTV exige delimitar todas las lesiones del cuerpo. Hacerlo a mano o de forma semiautomática requiere tiempo, y el resultado depende del umbral, del programa y del lector [7,15]. La segmentación automática con aprendizaje profundo puede reducir ese trabajo, pero mantiene tres dificultades: confunde la captación fisiológica con la tumoral, omite lesiones pequeñas y pierde rendimiento con datos de otros centros [19,22].

Medir bien el resultado es otra dificultad. El coeficiente de Dice, la métrica más usada, puede ser alto gracias a unas pocas masas grandes aunque el modelo omita lesiones pequeñas. Tampoco garantiza que el TMTV sea correcto. Un sistema de este tipo debe evaluarse a nivel de vóxel, de lesión y de paciente.

## 1.2 Objetivo

Desarrollar y evaluar un sistema reproducible de segmentación tridimensional de lesiones de linfoma en FDG-PET/CT basal, viable con recursos de cómputo gratuitos, y medir su rendimiento a nivel de vóxel, de lesión y de paciente.

## 1.3 Hipótesis

- **H1.** Un modelo SegResNet 3D con PET y CT supera a la misma arquitectura con solo PET en Dice y en volumen de falsos negativos, sin aumentar excesivamente el volumen de falsos positivos.
- **H2.** Entrenar con desalineaciones artificiales entre PET y CT reduce la pérdida de rendimiento ante desplazamientos sintéticos, sin perjudicar de forma significativa los resultados en imágenes limpias.
- **H3 (opcional).** Un prior anatómico suave reduce los falsos positivos en órganos con captación fisiológica sin reducir la sensibilidad para lesiones extranodales.
- **H4.** Una mejora en Dice no garantiza un mejor acuerdo en TMTV, por lo que ambos deben analizarse por separado.

> **Pendiente (T06, Ronald):** el profesor aún no ha confirmado el alcance ni las hipótesis. Ver `docs/decisiones.md`.

## 1.4 Alcance

El trabajo se limita a la segmentación en el estudio basal y a la cuantificación que se deriva de ella. No predice la respuesta al tratamiento ni la supervivencia: no se encontró un conjunto de datos público con estudios antes y después del tratamiento, máscaras y etiquetas clínicas de respuesta suficientes para entrenar y validar ese tipo de modelo.

## 1.5 Contribuciones previstas

1. Un proceso reproducible, desde los datos públicos hasta las métricas, con partición por paciente.
2. Una comparación controlada entre PET con CT y solo PET, con la misma arquitectura y el mismo presupuesto.
3. Una evaluación de la robustez ante la desalineación entre PET y CT.
4. Un análisis en tres niveles (vóxel, lesión y paciente), con errores desglosados por tamaño de lesión.
5. Una exportación a ONNX con medidas reales de tiempo y memoria en CPU.

> **Pendiente (T48, Agustin):** revisar esta lista al cerrar los resultados y dejar solo lo que se haya completado.

## 1.6 Estructura del informe

La sección 2 revisa el estado del arte. La 3 describe los datos y su preparación, y la 4, el modelo, el entrenamiento y la evaluación. La 5 presenta los resultados, que se discuten en la 6. La 7 expone las limitaciones y la 8, las conclusiones.
