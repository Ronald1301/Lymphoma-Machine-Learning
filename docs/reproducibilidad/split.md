# Split por paciente (T11)

Genera `data/splits/splits.json` a partir de `data/manifest.csv`. El formato está en `docs/contratos.md` §2 y los parámetros en `configs/split.yaml`.

**Estado:** regenerado por cambio de semilla el 2026-12-14 con 144 pacientes: 22 de test y 122 de desarrollo en 5 folds. El tamaño y el TMTV de cada conjunto están en `results/split_summary.csv`.

**Semilla:** `13` (decision de Ronald, 2026-12-14).

**SHA-256 de `splits.json`:** `8bfd9a621a5a083571019247502c098ae1f3719d77ad714f1ec2b2ade0bd7b0e`

## Procedencia

La estratificación depende del TMTV del manifiesto, así que el split corresponde a esta versión exacta de `data/manifest.csv`:

| Dato | Valor |
|---|---|
| Commit que la introdujo | `e1f389d23fa40a99e0f2e5814112b4335d82c2bd` (PR #79) |
| Blob de git | `921ca4626ecb6a03aeb31369e6bb3b562a904ec5` |
| SHA-256 (finales de línea LF) | `6c1cbda4ddaca310eddaa2f6c9685ebcb79dd12ff40071a8832efdee1c65fe81` |

Para recuperarla:

```bash
git show e1f389d:data/manifest.csv
```

## Controles negativos

Los 36 pacientes negativos no están en `splits.json` y no se usan para entrenar ni para validar (decisión de T10). Su lista también está fijada:

- **Derivación:** pacientes de `data/manifest.csv` con `diagnosis = negative`, tengan o no `include = true`.
- **SHA-256 de la lista** (IDs ordenados, uno por línea): `5191f588bbfe06a618bd1a906363b87dfe90f4cae3c7734f5817b0a14fdf0821`

Al evaluar se usan los que tengan `include = true`. Un test falla si se añade o se quita alguno del manifiesto.

## Cómo se hace

1. Se toman los estudios con `include = true` y diagnóstico de linfoma.
2. Se agrupan por paciente. Si un paciente tiene varios estudios, se usan las lesiones y el TMTV del estudio con mayor TMTV.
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

`splits.json` no se modifica. Los tests comprueban:

- el SHA-256 del archivo;
- que sus pacientes sean exactamente los 144 con linfoma del manifiesto;
- que `results/split_summary.csv` coincida con el resumen recalculado.

Si hay que descartar un estudio, se marca con `include = false` en el manifiesto. Quien lee el split lo cruza con el manifiesto y omite ese estudio. A partir de ese momento, `make_splits.py` trabaja con menos pacientes y **su vista previa deja de reproducir el split congelado**. Es lo esperado. Para reproducirlo hay que usar la versión del manifiesto indicada en [Procedencia](#procedencia).

Para entrenar hay que indicar el fold (`data.fold`, de 0 a 4) en la configuración del experimento.
