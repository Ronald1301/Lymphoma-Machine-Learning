# Caché de volúmenes en Hugging Face y consumo en la nube

La copia completa de la caché vive en el dataset público `lymphoma-ml-uh/fdg-pet-ct-lesions`, dentro de `cache/<study_id>/`. La salida verificada en Kaggle contiene 180 estudios, cinco archivos por estudio y 11,259,435,956 bytes (aprox. 10.48 GiB). El inventario `cache/cache_manifest.json` contiene el tamaño y SHA-256 de cada archivo; `cache/provenance.json` fija la revisión de los datos fuente, el hash del manifiesto y el hash de `configs/preprocess.yaml`.

La caché completa no se copia a la laptop. Hugging Face es la copia compartida de referencia; Kaggle o Colab descargan a su almacenamiento de trabajo temporal solo los estudios que corresponden a train y validation del fold elegido. Ese directorio temporal es `data/processed/<study_id>/`, que permite que el DataLoader MONAI existente lea NIfTI desde una ruta local de la sesión. Al terminar o reiniciar la sesión, se puede volver a descargar desde Hugging Face. No subas NIfTI, cachés ni checkpoints a Git.

## Crear y verificar la copia remota completa (T14)

Para regenerar o completar la copia remota, ejecuta en Kaggle `notebooks/t14_cache_huggingface_180.ipynb`. El notebook procesa los datos con el pipeline T12/T13 a 3 mm y escribe la caché bajo `cache/`, sin modificar `raw/`. Configura `HF_TOKEN` con permiso de lectura y `HF_TOKEN_W` con permiso de escritura mediante Kaggle Secrets. No pegues los tokens en celdas ni los incluyas en Git. La celda final verifica los 180 estudios y compara el SHA-256 de un archivo descargado con el inventario.

## Preparar un fold en Kaggle o Colab

El script de consumo compara los hashes locales del manifiesto y del YAML de preprocesado con la procedencia de la caché, descarga el inventario remoto y selecciona exclusivamente los pacientes de train y validation del fold. Comprueba tamaño y SHA-256 de cada archivo, escribe un recibo en `data/processed/hf_cache_fold_manifest.json` y se niega a materializar los volúmenes en una laptop. Solo necesita un token de lectura en la variable `HF_TOKEN`; nunca usa `HF_TOKEN_W`.

```bash
python scripts/fetch_hf_cache_fold.py --fold 0 --dry-run
python scripts/fetch_hf_cache_fold.py --fold 0
```

`--dry-run` lee únicamente el inventario y la procedencia pequeños; informa cuántos pacientes, estudios, archivos y bytes se seleccionarían, sin bajar NIfTI. El segundo comando se ejecuta desde Kaggle o Colab con Internet habilitado y `HF_TOKEN` configurado como secreto. El destino predeterminado es `data/processed/` dentro del repositorio que esté bajo `/kaggle/working/` o `/content/`.

El selector usa `data/splits/splits.json` y valida que train, validation y test no se solapen. Los pacientes de test no se descargan. Los 36 controles negativos que no forman parte de los folds tampoco se descargan porque el DataLoader T15 no los selecciona con este split. Con el manifiesto y el split actuales, se preparan 122 estudios incluidos de los 180; el tamaño exacto se calcula desde el inventario remoto en cada ejecución. El contenido completo continúa en Hugging Face.

El fetcher usa `huggingface_hub==2.7.0` en el Python del notebook. `notebooks/t14_cloud_cache_smoke.ipynb` instala esa versión y `uv` antes de ejecutarlo.

En Kaggle, agrega el secreto `HF_TOKEN` en **Add-ons > Secrets** y habilítalo para el notebook. En Colab, carga el token desde **Secrets** o una variable de entorno; nunca lo escribas en el notebook ni en la salida de una celda.

## Smoke test del DataLoader

Después de preparar la caché, ejecuta `notebooks/t14_cloud_cache_smoke.ipynb`. El notebook pide un batch de train a `build_dataloaders_from_config` usando la misma configuración y rutas que T15; no inicia un entrenamiento largo. Cambia `FOLD` para preparar otro fold si hace falta. La prueba registra el fold, la cantidad de estudios preparada, la revisión remota y las formas del batch. Registra la salida en el issue #27; T14 queda abierta hasta que esta ejecución confirme que los archivos pasan el hash y el DataLoader los consume correctamente.

## Control visual

Las imágenes PET/CT con máscara ya generadas sirven para documentar la revisión visual de T14; no son la caché de volúmenes. Para repetir la revisión en la nube, primero prepara el fold y luego ejecuta `notebooks/t14-cach-de-vol-menes-y-verificaci-n-visual.ipynb`. Ese notebook ya no crea una caché completa ni la genera automáticamente en una laptop.

El guardado y la reanudación del entrenamiento pertenecen a T18 (`src/lymphoma/training/train.py`). Mantén checkpoints y resultados en almacenamiento de trabajo de Kaggle o Colab y cópialos a un destino persistente antes de que termine la sesión. La caché de volúmenes se puede recuperar del dataset público; los checkpoints no se regeneran y deben conservarse aparte.
