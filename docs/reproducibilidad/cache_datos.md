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

## Copia compartida privada para la nube

Mantener una versión privada del paquete de volúmenes en un Kaggle Dataset privado o una carpeta Drive compartida solo con integrantes autorizados. La caché local sigue siendo la fuente de trabajo y cada integrante también puede subir/copiar el paquete a su sesión cuando no tenga acceso a la ubicación compartida. Comparte junto con los NIfTI el `cache_manifest.json`; verifica SHA-256 después de copiar.

- **Kaggle:** añade la versión privada del Dataset como input del notebook (solo lectura), configura `data.processed_dir` para apuntar a `/kaggle/input/<dataset>/processed` y guarda métricas, logs y checkpoints bajo `/kaggle/working/`. Al terminar, publica esos resultados como output privado del notebook o descárgalos. No intentes escribir en `/kaggle/input`.
- **Colab:** monta Drive con acceso autorizado, apunta `data.processed_dir` al directorio de caché y escribe checkpoints/resultados en una carpeta de salida persistente de Drive o cópialos antes de cerrar la sesión.
- **Laptop:** configura `data.processed_dir: data/processed`; los checkpoints y resultados siguen las rutas definidas por el experimento.

El guardado y la reanudación del entrenamiento pertenecen a T18 (`src/lymphoma/training/train.py`), que conserva también época, estado del optimizador, scaler de AMP y estados aleatorios. T14 solo prepara y comparte los volúmenes procesados.

No se carga el dataset médico en este repositorio ni se crea aquí el Dataset remoto. El responsable del equipo debe comprobar los permisos de la ubicación compartida y registrar su nombre, acceso y versión/tamaño en el issue T14 antes de cerrarlo.
