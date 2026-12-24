# Métricas por lesión (T21)

Código: `src/lymphoma/evaluation/lesion.py`. Las columnas de salida son las de `docs/contratos.md` §5.

Una lesión es una componente conexa de la máscara, con conectividad 26. La referencia y la predicción deben ser binarias y estar en la misma rejilla.

## Cuándo se detecta una lesión

Debe haber solapamiento e **IoU > 0,10**, con una de estas dos opciones:

1. una componente predicha, o
2. la unión de todas las componentes predichas que tocan la lesión.

Una componente predicha es un **falso positivo** si no toca ninguna lesión detectada.

## Lesiones fusionadas y fragmentadas

| Caso | Regla |
|---|---|
| **Fragmentada:** varias componentes predichas cubren una lesión | Cuenta como una sola detección, con el IoU de la unión. Los fragmentos no son falsos positivos. |
| **Fusionada:** una componente predicha cubre varias lesiones | Cada lesión se evalúa por separado contra la componente entera. Una lesión pequeña unida a una grande puede quedar como no detectada. |
| **Roce:** se tocan, pero el IoU no supera 0,10 | La lesión no está detectada y la componente es un falso positivo, salvo que toque otra lesión detectada. |

Limitación: una componente muy grande que toque una lesión ya detectada no cuenta como falso positivo. El volumen de más se refleja en el Dice.

## Análisis de sensibilidad

Con `iou_threshold=ANY_INTERSECTION` basta un vóxel en común. Se informa junto al criterio principal para ver cuánto dependen de él los resultados. El umbral de 0,10 no se ajusta con los resultados.

## Resumen

`summarize_lesion_metrics` recibe un caso por paciente y da, en total y por tamaño (<1, 1–10 y >10 mL):

- **Sensibilidad:** lesiones detectadas entre lesiones de referencia, sumando las de todos los pacientes.
- **Falsos positivos por paciente:** incluye a los pacientes sin ninguno. El tamaño es el de la componente predicha.

Los límites de 1 y 10 mL pertenecen al grupo 1–10. Los intervalos de confianza se calculan remuestreando pacientes, no lesiones (T33).
