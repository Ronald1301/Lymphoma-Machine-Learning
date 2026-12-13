# Reporte de corrección T16: aumentaciones conjuntas

## Error encontrado

`AttributeError: module 'torchio' has no attribute 'RandomMultiply'` en
`src/lymphoma/data/augmentations.py`, donde se construía la transformación de
intensidad del PET.

## Causa

La API de TorchIO fijada por el proyecto (`torchio==1.2.1`) no proporciona
`tio.RandomMultiply`; por eso falla la construcción del pipeline antes de
aplicar las aumentaciones.

## Solución

Se implementó `RandomMultiply`, una transformación personalizada basada en
`tio.IntensityTransform`. Para cada imagen incluida, muestrea con PyTorch un
factor uniforme de `multiplication_range` y actualiza sus datos. La instancia
del pipeline conserva `include=("pet",)`, así que esta escala aleatoria solo
se aplica al PET; el CT y la máscara no reciben esta transformación. Se
reemplazó la llamada inexistente `tio.RandomMultiply` por la clase nueva.

No se ejecutó `pytest`, según la instrucción; las pruebas se dejan para la
validación del usuario en Colab. La comprobación de sintaxis con
`python3 -m py_compile src/lymphoma/data/augmentations.py` y `git diff --check`
pasó.

## Archivos modificados

- `src/lymphoma/data/augmentations.py`: nueva transformación personalizada y
  reemplazo de la referencia inexistente.
- `reporte_correccion_t16.md`: este reporte.

## Comandos ejecutados

- `python3 -m py_compile src/lymphoma/data/augmentations.py`
- `git diff --check`
- `git add src/lymphoma/data/augmentations.py reporte_correccion_t16.md`
- `git commit -m "fix(T16): replace RandomMultiply with custom transform"`
- `git push origin feat/12-joint-augmentations`
- `gh pr comment 75 --body "Se ha reemplazado tio.RandomMultiply (que no existe en TorchIO) por una transformación personalizada RandomMultiply que escala solo el PET."`
- `gh pr edit 75 --add-reviewer Ronald1301`
