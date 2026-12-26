# Informe final

Equipo 9 · Universidad de La Habana · Proyecto de Machine Learning.

**Título provisional:** Optimización de la detección y evaluación de lesiones en linfomas mediante PET/CT.

Cada sección es un archivo, para que cada integrante escriba la suya sin conflictos. El formato de entrega (PDF, Word u otro) está pendiente de confirmar con el profesor (T06); al final se unen en el orden de la tabla.

| Sección | Archivo | Tarea y responsable | Estado |
|---|---|---|---|
| Resumen | [00_resumen.md](00_resumen.md) | Sin asignar | Pendiente |
| 1. Introducción | [01_introduccion.md](01_introduccion.md) | T48, Agustin | Borrador |
| 2. Estado del arte | [02_estado_del_arte.md](02_estado_del_arte.md) | T48, Agustin | Borrador |
| 3. Datos | [03_datos.md](03_datos.md) | T49, Agustin | Esqueleto |
| 4. Métodos | [04_metodos.md](04_metodos.md) | T50, Ronald; evaluación: T51, Dylan; despliegue: T46, Ronald | Esqueleto |
| 5. Resultados | [05_resultados.md](05_resultados.md) | T51, Dylan | Esqueleto |
| 6. Discusión | [06_discusion.md](06_discusion.md) | Sin asignar | Esqueleto |
| 7. Limitaciones | [07_limitaciones.md](07_limitaciones.md) | T52, Ronald | Esqueleto |
| 8. Conclusiones | [08_conclusiones.md](08_conclusiones.md) | Sin asignar | Esqueleto |
| Referencias | [referencias.md](referencias.md) | Todos | 59 fuentes |

## Reglas de escritura

1. **Ninguna cifra nuestra se escribe a mano.** Tablas y figuras salen de un script que lee `results/`. Las cifras de otros trabajos llevan su cita.
2. **Citas:** `[19]`, `[5,6]` o `[10–12]`, sin espacios dentro de los corchetes. Los intervalos numéricos llevan espacio: `[0, 1]`. La numeración es la de `docs/referencias/estado_del_arte.md`.
3. **Una fuente nueva** se añade al final de `referencias.md` con el siguiente número, después de abrirla y comprobar título, autores y DOI.
4. **No se comparan Dice de datasets distintos** como si fueran equivalentes.
5. **Lo que falta** se marca con `> **Pendiente (Txx, responsable):** …` y se borra al completarlo.

`tests/test_informe.py` comprueba que toda cita tenga su referencia y que ninguna referencia quede sin citar. Para ver lo que falta:

```bash
git grep -n "Pendiente (" docs/informe
```
