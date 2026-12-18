# 2. Estado del arte

Esta sección resume la revisión completa del equipo, disponible en `docs/referencias/estado_del_arte.md`.

## 2.1 FDG-PET/CT en el linfoma

El linfoma de Hodgkin clásico, el linfoma difuso de células B grandes (DLBCL) y el linfoma folicular suelen ser ávidos por FDG. La FDG-PET/CT combina metabolismo y anatomía: detecta enfermedad ganglionar y extranodal, establece la extensión basal y documenta la respuesta durante y después del tratamiento [1–3].

La clasificación de Lugano adapta la evaluación de la respuesta a la avidez por FDG e incorpora la escala Deauville, de cinco puntos, que compara la captación del tumor con la del mediastino y el hígado [1,2]. El ensayo RATHL mostró que la PET interina puede guiar una reducción del tratamiento en el linfoma de Hodgkin avanzado [4].

El valor pronóstico de la PET interina depende del criterio de lectura. En un metaanálisis sobre DLBCL con 66 estudios y 9.335 pacientes, un resultado positivo se asoció con peor supervivencia libre de progresión (HR 3,05). Al considerar positivo solo el grado 5 de Deauville, el HR fue de 5,72 [53]. Automatizar la escala implica, por tanto, heredar una elección de umbral. También se ha propuesto automatizar la medida de las referencias hepática y mediastínica [40].

## 2.2 Biomarcadores cuantitativos

El valor máximo de captación estandarizada (SUVmax) es fácil de obtener, pero procede de un único vóxel y es sensible al ruido y a la reconstrucción [3]. El volumen metabólico tumoral (MTV) mide el tejido activo de cada lesión, y el TMTV es la suma de todas las lesiones del paciente. La glucólisis total de la lesión (TLG) multiplica ese volumen por la captación media. La distancia máxima entre lesiones (Dmax) describe la diseminación y aporta información distinta de la del volumen [9].

La asociación entre TMTV y pronóstico se ha descrito en linfoma folicular, de Hodgkin y DLBCL [5,6,10,11]. En linfoma folicular, un análisis agrupado situó el punto de corte óptimo en 510 cm³ [5]. Los puntos de corte cambian, sin embargo, con la población y el método de medida [7,11]. El *International Metabolic Prognostic Index* evita ese problema al tratar el volumen como variable continua, junto con la edad y el estadio [12].

Los metaanálisis apoyan esta asociación. En linfoma folicular de alta carga tumoral, un TMTV elevado se asoció con un HR de 1,91 para la supervivencia libre de progresión y de 1,78 para la supervivencia global; el trabajo se publicó como resumen de congreso [50]. En otro, con 16 estudios y 2.313 pacientes, MTV y TLG predijeron ambas supervivencias, mientras que SUVmax solo predijo la libre de progresión [51].

La calidad de la evidencia es limitada. Una revisión de 41 estudios en Hodgkin y DLBCL encontró capacidad predictiva del MTV en 17 de 19 estudios de DLBCL y en 6 de 8 de Hodgkin, pero todos tenían un riesgo de sesgo moderado o alto [52].

La radiómica añade descriptores de textura, forma y distribución. En Hodgkin, los modelos radiómicos o multimodales superaron a los clínicos o volumétricos en 7 de 9 estudios retrospectivos [58]. Para el diagnóstico, un metaanálisis de 20 estudios obtuvo un AUC resumen de 0,90 con heterogeneidad alta [59]. En ambos casos, el límite principal es la falta de validación externa multicéntrica.

## 2.3 Conjuntos de datos y bancos de prueba

| Recurso | Contenido | Uso y límites |
|---|---|---|
| FDG-PET-CT-Lesions (autoPET) [13,42] | 1.014 estudios de 900 pacientes: 501 con melanoma, linfoma o cáncer de pulmón y 513 controles negativos | Público, con lesiones anotadas a mano. Procede de un solo centro y mezcla diagnósticos |
| autoPET III [22] | 1.014 estudios con FDG y 597 con PSMA para desarrollo; 200 de test | No es específico de linfoma y el test no se distribuye |
| Banco internacional de TMTV [15] | 60 estudios basales: 20 de linfoma folicular, 20 de Hodgkin y 20 de DLBCL | Cada caso tiene 3 o 4 lectores. Es pequeño para entrenar |
| HECKTOR 2022 [24,48] | 524 casos de segmentación y 356 de prueba, de cabeza y cuello | No es linfoma; sirve como referencia multicéntrica |
| CALGB 50303, subestudio PET [14] | 158 pacientes con DLBCL | No se encontró un repositorio público de imágenes |
| RECOMIA [41] | Plataforma de investigación | Es una infraestructura con acceso autenticado, no un conjunto descargable |

Como algunos pacientes de FDG-PET-CT-Lesions tienen más de un estudio [13], la partición debe hacerse por paciente. Si se hiciera por estudio, la misma persona podría aparecer en entrenamiento y en test.

En autoPET predominaron las variantes de 3D U-Net, y un ensamble de los mejores métodos superó a los modelos individuales [21]. autoPET III evaluó la generalización a combinaciones nuevas de centro y trazador. Participaron 17 equipos con 27 algoritmos, y el mejor obtuvo un Dice medio de 0,66, con 3,18 mL de falsos negativos y 2,78 mL de falsos positivos [22].

En el banco internacional de TMTV, los lectores coincidieron en 52 de 60 casos, con una diferencia inferior al 10 % o a 10 cm³. Las discrepancias se debieron a la interpretación de las lesiones y de la captación fisiológica, no al programa usado [15]. Una 3D U-Net entrenada con 1.500 estudios quedó dentro de ese margen en 50 de los 60 casos [18].

## 2.4 Métodos de segmentación

Las revisiones recientes agrupan la inteligencia artificial en PET/CT de linfoma en segmentación, diagnóstico diferencial y pronóstico [49,54]. La segmentación condiciona a las demás, porque de ella dependen el TMTV, la Dmax y la mayoría de los descriptores.

### 2.4.1 Umbrales

Los umbrales absolutos de SUV son rápidos y transparentes. En DLBCL, el umbral de 2,5 mostró la menor variación entre observadores [7], y varios métodos de cálculo se han comparado por su valor pronóstico [8]. La propuesta más reciente es un SUV de al menos 4 con un volumen mínimo de 3 cm³, que necesita poca intervención del lector [15,16]. En 1.960 pacientes de ensayos LYSA, este umbral y el del 41 % del SUVmax tuvieron una capacidad pronóstica comparable, aunque sus volúmenes se correlacionaron mejor en DLBCL que en folicular o Hodgkin [17].

Ningún umbral distingue por sí solo el tumor de la captación del cerebro, el corazón, los riñones o la vejiga. Estos métodos necesitan una corrección humana o un modelo que aporte contexto.

### 2.4.2 Redes convolucionales y transformers

La 3D U-Net y sus variantes dominan el campo. nnU-Net ajusta automáticamente el preprocesado, el tamaño de parche y el entrenamiento a cada conjunto de datos [25]; sus versiones con codificador residual se proponen como nueva referencia, con un coste mayor [26]. MONAI ofrece implementaciones abiertas de U-Net, SegResNet, DynUNet y SwinUNETR [27]. Los transformers UNETR y SwinUNETR se validaron sobre todo en otras modalidades y tareas, no en PET/CT de linfoma [28,29].

El estudio más cercano a este trabajo comparó ResUNet, SegResNet, DynUNet y SwinUNETR en 611 casos de linfoma de varias instituciones [19], con código público [46]. SegResNet tuvo la mediana de Dice más alta en los dos conjuntos de test: 0,76 en el interno y 0,68 en el externo. Su mediana de volumen de falsos positivos pasó de 4,55 a 21,46 mL. Este descenso fuera de los centros de entrenamiento indica que la generalización pesa más que la elección entre arquitecturas parecidas.

Otros trabajos específicos de linfoma son:

- **TMTV-Net** combina un ensamble de 3D U-Net con una red de refinamiento. Se desarrolló con 900 estudios y se evaluó en 518 externos [20].
- **Jiang et al.** entrenaron una 3D U-Net con solo PET en 297 pacientes con DLBCL. En 117 pacientes de otro centro obtuvieron un Dice medio de 0,78, y el TMTV predicho fue un factor pronóstico independiente [57].
- **Izadi et al.** unieron U-Net y DenseNet con una pérdida Tversky para no perder lesiones pequeñas en Hodgkin, con un Dice medio de 0,759 en tests de 20 casos [55].
- **PSR-Nets** añade una regularización frente al desequilibrio de clases y busca probabilidades calibradas [56].

### 2.4.3 Fusión de PET y CT

La fusión temprana, que une PET y CT como canales de entrada, es la opción más habitual en autoPET [21,22]. Es sencilla, pero supone que ambas imágenes están bien alineadas, algo que la respiración y el movimiento pueden impedir.

El equipo ganador de la categoría centrada en el modelo de autoPET III entrenó con desalineaciones artificiales entre PET y CT, preentrenamiento multimodal y supervisión de órganos. En su propia evaluación, el Dice subió del 57,61 % de nnU-Net al 68,40 % [23]. Esa cifra no equivale al 0,66 del test oficial, porque los datos son distintos. Además, la mejora corresponde al conjunto de técnicas y no aísla el efecto de la desalineación, que es lo que este trabajo estudia por separado (H2).

### 2.4.4 Modelos fundacionales y anatomía

TotalSegmentator delimita 104 estructuras anatómicas en CT [30]. Puede aportar un prior anatómico para distinguir la captación fisiológica, pero no segmenta tumores en PET. MedSAM [31], SAM-Med3D [32] y MedSAM2 [33] segmentan a partir de indicaciones del usuario. Son útiles para ayudar en la anotación, pero no se encontró evidencia de que superen a las redes especializadas en la segmentación automática de linfoma en FDG-PET/CT.

### 2.4.5 Aplicaciones clínicas posteriores

AutoLugano encadena segmentación, localización anatómica y reglas para asignar el estadio. Distinguió la enfermedad limitada de la avanzada con una exactitud del 85,07 % en 67 pacientes externos [34]. Otros enfoques usan radiómica, con un AUC externo de 0,87 [35], o varias vistas de proyección, con un AUC de 0,942 pero sin un centro externo [36].

En pronóstico, un modelo profundo alcanzó en validación externa un índice C de 0,760 para la supervivencia libre de progresión en DLBCL [37]. En Hodgkin recaído o refractario, un modelo que une radiómica y datos clínicos separó grupos de riesgo [38]. Un metaanálisis de 75 estudios confirma la asociación, con alta heterogeneidad [39]. Son análisis retrospectivos: no demuestran que cambiar una decisión clínica a partir de ellos beneficie al paciente.

## 2.5 Evaluación

La evaluación debe cubrir tres niveles:

1. **Vóxel.** El Dice mide el solapamiento relativo. Los volúmenes de falsos positivos y falsos negativos, en mL, indican cuánto tejido se añade o se omite.
2. **Lesión.** La sensibilidad y los falsos positivos por paciente dependen de cuándo se considera detectada una lesión. Ese criterio debe declararse, porque cambia las conclusiones [19].
3. **Paciente.** El acuerdo en TMTV se estudia con el análisis de Bland-Altman y el coeficiente de correlación intraclase (ICC). Conviene usar los dos: un ICC alto puede ocultar un sesgo cuando el rango de volúmenes es muy amplio.

Los pacientes sin lesiones se informan aparte, porque su Dice no está definido. Cuando hay varios lectores, la referencia adecuada es si el error del modelo queda dentro de la variación entre ellos [15,18].

## 2.6 Comparación de trabajos

Las cifras de esta tabla **no son comparables entre sí**: cambian la cohorte, el trazador, la partición y la definición de lesión. Sirven para situar el rango de resultados publicados.

| Trabajo | Tarea | Método | Test | Resultado |
|---|---|---|---|---|
| Ahamed et al. [19] | Linfoma, PET+CT | SegResNet | 145 externos | Dice 0,68 (mediana); falsos positivos, 21,46 mL |
| Jiang et al. [57] | DLBCL, PET | 3D U-Net | 117 externos | Dice 0,78 (media) |
| Izadi et al. [55] | Hodgkin, PET/CT | U-Net y DenseNet | Dos tests de 20 | Dice 0,759 (media) |
| Sadik et al. [18] | TMTV en linfoma | 3D U-Net | 60, varios lectores | 50 de 60 dentro de ±10 % o ±10 cm³ |
| TMTV-Net [20] | TMTV en linfoma | Cascada de 3D U-Net | 518 externos | Depende del centro |
| autoPET III [22] | FDG y PSMA | Mejor de 27 algoritmos | 200 | Dice 0,66 (media) |

## 2.7 Recursos de cómputo y despliegue

La configuración de referencia de autoPET para nnU-Net usa 16 GB de memoria de GPU, 1.000 épocas y cinco particiones [47], un presupuesto difícil de repetir con GPU gratuitas. Esto motiva el uso de un modelo más compacto.

Para la inferencia, ONNX permite separar el modelo del entorno de entrenamiento [45]. ONNX Runtime ofrece cuantización a 8 bits, que puede alterar la exactitud y obliga a repetir la evaluación [43]. Las herramientas de Ryzen AI reparten las operaciones entre la NPU y la CPU [44]. No se encontró ninguna medida publicada de una red 3D completa para PET/CT en esa NPU.

## 2.8 Brechas y posición de este trabajo

| Brecha | Respuesta de este trabajo |
|---|---|
| El rendimiento baja fuera de los centros de entrenamiento [19,22] | No se resuelve: los datos proceden de un solo centro. Se declara como limitación |
| La desalineación entre PET y CT rara vez se estudia por separado [23] | Ablación controlada con desplazamientos sintéticos (H2) |
| El Dice oculta lesiones omitidas y errores de volumen [15,18,19] | Evaluación por vóxel, lesión y paciente (H4) |
| La captación fisiológica produce falsos positivos [23,30] | Análisis de errores por órgano y, si hay tiempo, prior anatómico suave (H3) |
| Faltan medidas reales de despliegue [43–45] | Medida de tiempo y memoria en CPU |

Hay una relación directa con el estudio de Ahamed et al. [19]. Su test externo son los estudios de linfoma de FDG-PET-CT-Lesions: 145 estudios de 144 pacientes. Es la misma fuente de la que procede la cohorte de este trabajo. Aun así, los resultados no son equivalentes: ese modelo se entrenó con datos de otros centros y se evaluó en todos esos pacientes, mientras que aquí se entrena y se evalúa con particiones distintas de ellos.
