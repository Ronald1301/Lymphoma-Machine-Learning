# 3. Datos

> **Pendiente (T49, Agustin):** sección completa. Cada decisión debe llevar su justificación. Las cifras salen de los archivos indicados, no se copian a mano.

## 3.1 Fuente y licencia

- Colección FDG-PET-CT-Lesions [13,42]: origen, anotación y condiciones de uso.
- Fuente: `docs/reproducibilidad/licencia_datos.md`.

## 3.2 Cohorte y exclusiones

- Pacientes y estudios de linfoma, controles negativos, criterio de estudio basal y motivos de exclusión.
- Tabla descriptiva: edad, sexo, número de lesiones y TMTV.
- Fuente: `data/manifest.csv`, `results/manifest_lymphoma.csv`, `results/exclusion_log.csv`.

## 3.3 Control de calidad

- Correspondencia de PET, CT y máscara, geometría y máscaras vacías; revisión visual.
- Fuente: `results/qc_report.md` (T09, aún no está en el repositorio) y T14.

## 3.4 Preprocesado

- Conversión a SUV, `log1p` y escalado de PET; recorte y escalado de CT; remuestreo a 3 mm; recorte del cuerpo.
- Efecto del remuestreo sobre el volumen de las lesiones pequeñas.
- Fuente: `configs/preprocess.yaml`, `src/lymphoma/data/preprocess.py`.

## 3.5 Partición

- División por paciente, estratificación, semilla y equilibrio entre conjuntos.
- Fuente: decisión T10 en `docs/decisiones.md` y salidas de T11.
