# 4. Métodos

## 4.1 Modelo y entrenamiento

> **Pendiente (T50, Ronald):** arquitectura, pérdida, muestreo de parches, aumentaciones, hiperparámetros y presupuesto de cómputo, con la justificación de cada decisión.

- Modelo de referencia SegResNet [27] con PET y CT, y comparador con solo PET.
- Variante con desalineación de la CT, relacionada con [23].
- Criterio para elegir el mejor modelo, definido antes de entrenar.
- Fuente: `configs/*.yaml`, `src/lymphoma/models/` y registros de entrenamiento.

## 4.2 Evaluación

> **Pendiente (T51, Dylan):** definición de las métricas y del procedimiento de evaluación.

- Vóxel: Dice y volúmenes de falsos positivos y falsos negativos (T20).
- Lesión: criterio de detección, sensibilidad y falsos positivos por paciente y por tamaño (T21).
- Paciente: TMTV, Bland-Altman e ICC (T22).
- Uso único del conjunto de test (T36) y desplazamientos sintéticos (T32).

## 4.3 Análisis estadístico

> **Pendiente (T51, Dylan):** pruebas, remuestreo por paciente, corrección por comparaciones múltiples y tamaño del efecto, según T33.

## 4.4 Despliegue

> **Pendiente (T46, Ronald):** exportación a ONNX, comprobación de equivalencia y procedimiento de medida en CPU.
