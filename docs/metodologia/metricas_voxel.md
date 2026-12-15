# Métricas de vóxel (T20)

Código: `src/lymphoma/evaluation/voxel.py`. Las columnas de salida (`dice`, `fpv_ml`, `fnv_ml`) son las de `docs/contratos.md` §5.

| Métrica | Definición |
|---|---|
| Dice | `2·VP / (2·VP + FP + FN)`, contando vóxeles. Sin valor si la referencia no tiene lesiones. |
| FPV (mL) | Volumen de las componentes predichas que no comparten ningún vóxel con la referencia. |
| FNV (mL) | Volumen de las componentes de la referencia que no comparten ningún vóxel con la predicción. |

## Reglas

- **Componentes:** conectividad 26. Dos grupos de vóxeles unidos solo por un vértice son la misma componente.
- **Contacto:** basta un vóxel en común. Estar al lado sin solaparse no cuenta.
- **Volumen:** número de vóxeles por el volumen físico del vóxel, que se obtiene de la matriz afín (0,027 mL a 3 mm).
- **Entradas:** máscaras binarias en la misma rejilla. Se rechazan las probabilidades y las rejillas distintas.

FPV y FNV no miden los errores de borde: si la predicción toca una lesión, aunque sea poco, esa lesión no suma FNV. Ese error se refleja en el Dice. Por eso se informan las tres juntas.

## Resumen por paciente

`summarize_voxel_metrics` separa dos grupos:

- **Con lesiones:** mediana e IQR de Dice, FPV y FNV.
- **Negativos:** proporción de pacientes con algún falso positivo y FPV por paciente (media, mediana e IQR). Nunca entran en el resumen del Dice.
