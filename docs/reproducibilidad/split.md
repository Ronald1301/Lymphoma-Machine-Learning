# Split por paciente (T11)

Genera `data/splits/splits.json` a partir de `data/manifest.csv`. El formato está en `docs/contratos.md` §2 y los parámetros en `configs/split.yaml`.

**Estado:** congelado el 2026-12-13 con 144 pacientes: 22 de test y 122 de desarrollo en 5 folds. El tamaño y el TMTV de cada conjunto están en `results/split_summary.csv`.

**SHA-256 de `splits.json`:** `07a8b79e8db694c4a28955a321c1d4519c1da285250b71865fad0f0e1b883440`

## Cómo se hace

1. Se toman los estudios con `include = true` y diagnóstico de linfoma.
2. Se agrupan por paciente. Si un paciente tiene varios estudios, cuenta el de mayor TMTV.
3. Se estratifica por presencia de lesión y cuartiles de TMTV.
4. Se separa un 15 % de test y se reparte el resto en 5 folds (decisión de T10).
5. Se comprueba que ningún paciente esté en dos conjuntos y que no falte ninguno.

El resultado no depende del orden de las filas del manifiesto.

## Cómo reproducirlo

Muestra los mismos conjuntos sin escribir nada:

```bash
uv run python scripts/make_splits.py
```

El archivo se creó con `--freeze 144`. Esa opción no escribe nada si el manifiesto no tiene exactamente ese número de pacientes, y nunca sobrescribe un split que ya exista.

## Después de congelar

`splits.json` no se modifica: un test comprueba su SHA-256. Si hay que descartar un estudio, se marca con `include = false` en el manifiesto.

Para entrenar hay que indicar el fold (`data.fold`, de 0 a 4) en la configuración del experimento.
