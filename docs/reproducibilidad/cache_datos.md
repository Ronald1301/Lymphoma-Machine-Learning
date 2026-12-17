# Caché de volúmenes para local, Kaggle y Colab

`data/processed/<study_id>/` contiene los cuatro NIfTI del contrato y `meta.json`. La carpeta es local, está ignorada por Git y se genera una vez con T12/T13 completos, incluida la rejilla isotrópica de 3 mm. No se suben volúmenes médicos a Git.

## Generar y verificar localmente

```powershell
uv run python -m lymphoma.data.make_cache --manifest data/manifest.csv --output-dir data/processed --config configs/preprocess.yaml
uv run python scripts/verify_cache.py data/processed --write data/processed/cache_manifest.json
```

La generación usa únicamente archivos que ya existen en `data/`; no descarga datos. Si un estudio queda a medio escribir, el comando lo informa y se puede borrar solo esa carpeta incompleta antes de repetirlo. `cache_manifest.json` registra número de estudios, tamaño total y SHA-256 por archivo. Conserva ese archivo con la copia compartida y verifica una copia así:

```powershell
uv run python scripts/verify_cache.py ruta/a/processed --verify ruta/a/cache_manifest.json
```

Para generar capturas de control visual de casos seleccionados:

```powershell
uv run python scripts/visualize_cache_qc.py --cache-dir data/processed --output-dir results/visual_qc --studies <study_id_1> <study_id_2>
```

El tamaño exacto depende de los volúmenes reales y se calcula con `verify_cache.py`; no se fija aquí un número estimado.

## Copia compartida pública en Hugging Face

La copia compartida acordada vive dentro del dataset público `lymphoma-ml-uh/fdg-pet-ct-lesions`, bajo `cache/<study_id>/`. El inventario `cache/cache_manifest.json` registra tamaños y SHA-256; `cache/provenance.json` fija la revisión de entrada, el manifiesto y la configuración de preprocesado. Como el dataset es público, los volúmenes derivados de `cache/` también quedan públicos. Los NIfTI, cachés y checkpoints no se suben a Git.

Para construir la copia completa, ejecuta en Kaggle `notebooks/t14_cache_huggingface_180.ipynb`. Descarga los volúmenes fuente por lotes, usa el pipeline T12/T13 a 3 mm y publica los resultados bajo `cache/`, sin alterar `raw/`. Configura `HF_TOKEN` con permiso de lectura y `HF_TOKEN_W` con permiso de escritura mediante Kaggle Secrets. No pegues los tokens en celdas ni los incluyas en Git. La ejecución se puede reanudar; al terminar, usa la celda de verificación para comprobar los 180 estudios y el hash de una muestra.

- **Kaggle:** descarga la caché necesaria desde el dataset público a almacenamiento de trabajo; guarda métricas, logs y checkpoints bajo `/kaggle/working/`. No intentes escribir en `/kaggle/input`.
- **Colab:** descarga la caché necesaria del dataset con acceso de lectura y guarda checkpoints/resultados en almacenamiento persistente de Drive o cópialos antes de cerrar la sesión.
- **Laptop:** conserva `data/processed` localmente; si el volumen cabe en el almacenamiento disponible, copia desde el dataset y verifica con `cache_manifest.json`. Los checkpoints y resultados siguen las rutas definidas por el experimento.

El guardado y la reanudación del entrenamiento pertenecen a T18 (`src/lymphoma/training/train.py`), que conserva también época, estado del optimizador, scaler de AMP y estados aleatorios. T14 solo prepara y comparte los volúmenes procesados.

El almacenamiento compartido público requiere espacio disponible en la cuenta de Hugging Face. Registra en el issue T14 la revisión final, el tamaño de la caché, el acceso de lectura y el resultado de la verificación antes de cerrar la tarea.
