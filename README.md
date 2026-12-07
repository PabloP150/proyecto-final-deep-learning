# Proyecto final: Introducción a Deep Learning

- Estudiante: Pablo Andrés Pineda Polanco
- Curso: Introducción a Deep Learning, Universidad Galileo

En este proyecto usé tres arquitecturas de redes neuronales (MLP, CNN y RNN) para resolver tres problemas reales, y
para los puntos extra implementé un Transformer. Todas las redes están hechas en PyTorch. Entrené los modelos en la GPU
de un Apple M4 Pro (MPS), menos el MLP del notebook 01, que entrené en CPU. El código también está preparado para una
GPU NVIDIA (CUDA, por ejemplo en Google Colab) o para correr solo con CPU.

| Notebook | Arquitectura | Problema | Dataset | Resultado principal (test) |
|---|---|---|---|---|
| [`01_MLP.ipynb`](01_MLP.ipynb) | Multi-Layer Perceptron | Predecir si un estudiante abandona, sigue inscrito o se gradúa | Deserción estudiantil del repositorio UCI (4,424 estudiantes) | Accuracy 0.798, recall de *Abandonó* 0.822 |
| [`02_CNN.ipynb`](02_CNN.ipynb) | CNN propia (desde cero) | Clasificar el uso de suelo en imágenes satelitales | EuroSAT (27,000 imágenes de Sentinel-2) | Accuracy 0.979 |
| [`03_RNN.ipynb`](03_RNN.ipynb) | LSTM y GRU | Pronosticar la temperatura de las próximas 24 h | Clima horario de la Ciudad de Guatemala, 2015-2025 (API de Open-Meteo, 95,688 horas) | MAE 0.775 °C (GRU) |
| [`04_Transformer.ipynb`](04_Transformer.ipynb) (puntos extra) | Transformer encoder (atención escrita a mano) | El mismo pronóstico del notebook 03 | El mismo | MAE 0.750 °C |

Dejé los cuatro notebooks ejecutados, con todas sus salidas y gráficas, así que se pueden leer en GitHub sin correr
nada. Si GitHub no logra mostrar alguno (el 02 es el más pesado, con unos 3 MB), ábrelo en nbviewer:
[01](https://nbviewer.org/github/PabloP150/proyecto-final-deep-learning/blob/main/01_MLP.ipynb),
[02](https://nbviewer.org/github/PabloP150/proyecto-final-deep-learning/blob/main/02_CNN.ipynb),
[03](https://nbviewer.org/github/PabloP150/proyecto-final-deep-learning/blob/main/03_RNN.ipynb) y
[04](https://nbviewer.org/github/PabloP150/proyecto-final-deep-learning/blob/main/04_Transformer.ipynb).

## Datasets

No subí los datos al repositorio. Los notebooks 01, 02 y 03 descargan su dataset automáticamente la primera vez, y el
04 reutiliza los datos que prepara el 03.

### 1. Deserción y éxito académico estudiantil (MLP)

Viene del [UCI Machine Learning Repository #697: *Predict Students' Dropout and Academic Success*](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
(Realinho et al., 2021) y tiene licencia CC BY 4.0. Incluye 4,424 estudiantes de un instituto politécnico de Portugal
y 36 variables: demográficas (edad, estado civil), socioeconómicas (beca, colegiatura al día, deudas, ocupación de los
padres), macroeconómicas (desempleo, inflación) y académicas (notas y cursos aprobados en el primer y el segundo
semestre). La variable objetivo tiene 3 clases desbalanceadas: *Graduado* (50 %), *Abandonó* (32 %) y
*Sigue inscrito* (18 %).

Lo elegí porque la deserción universitaria es un problema real y costoso, también en Guatemala, y un modelo así podría
ser la base de un sistema de alerta temprana.

### 2. EuroSAT: imágenes satelitales de Sentinel-2 (CNN)

[EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al., 2019) tiene licencia MIT y lo descargo con `torchvision`.
Son 27,000 imágenes RGB de 64×64 px (10 m por píxel) de 34 países europeos, tomadas por los satélites Sentinel-2 del
programa Copernicus, en 10 clases de uso de suelo: cultivo anual, bosque, vegetación herbácea, carretera, industrial,
pastizal, cultivo permanente, residencial, río y mar / lago.

Clasificar el uso de suelo en imágenes satelitales gratuitas sirve para monitorear la deforestación y el crecimiento
urbano, y los mismos satélites Sentinel-2 también toman imágenes de Guatemala. Por eso lo elegí.

### 3. Clima horario de la Ciudad de Guatemala (RNN y Transformer): dataset propio armado con una API

Este dataset lo construí con la [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
En la petición no fijé ningún modelo meteorológico, así que la API usa su opción por defecto. En 2015 y 2016 combina
dos reanálisis de Copernicus: ERA5-Land (cuadrícula de 0.1°, unos 11 km) para la temperatura, la humedad relativa y el
punto de rocío, y ERA5 (0.25°, unos 28 km) para las otras seis variables (presión, lluvia, nubosidad, velocidad y
dirección del viento y radiación solar). Desde 2017 todo sale del modelo ECMWF IFS, de 9 km. Lo comprobé pidiéndole a
la API algunos días con cada modelo por separado y comparándolos con los datos que descargué. El cambio de fuente de
2017 se nota en los datos, sobre todo en el viento y la lluvia (sección 5.1 del notebook 03). La licencia de los datos es CC BY 4.0.

El dataset tiene 95,688 horas (de enero de 2015 a noviembre de 2025) con 9 variables: temperatura, humedad, punto de
rocío, presión, lluvia, nubosidad, velocidad y dirección del viento y radiación solar. La tarea es pronosticar la
temperatura de cada una de las próximas 24 horas a partir de las últimas 72.

Elegí este problema porque es un dataset local que armé yo mismo y tiene un patrón secuencial claro (el ciclo diario
y el estacional), además de eventos irregulares, como los frentes fríos, que exigen memoria.

## Modelos

En cada notebook comparo las redes con al menos un baseline sencillo.

### MLP (`01_MLP.ipynb`)

Primero agrego 3 variables nuevas (la tasa de aprobación de cada semestre y el total de cursos no aprobados). Después
preproceso los datos con un `ColumnTransformer`: one-hot para las 9 variables categóricas, las 8 binarias sin cambios y
estandarización de las 22 numéricas (incluidas las 3 nuevas). Con eso quedan 120 features. La red está hecha de
bloques `Linear → BatchNorm → ReLU → Dropout`, la salida son 3 logits y la loss es `CrossEntropyLoss`.

Probé 24 configuraciones (learning rate, weight decay, arquitectura con su dropout y pesos por clase) y elegí la de
mejor F1 macro en validación. Esa configuración tiene dos capas ocultas (256 → 128), dropout 0.5 y weight decay
1e-2 (65,027 parámetros). Comparo el MLP con 3 baselines: clase mayoritaria, regresión logística y Random Forest.

### CNN (`02_CNN.ipynb`)

La CNN es propia: la escribí y la entrené desde cero. Tiene 4 bloques `[Conv3×3 → BN → ReLU] ×2 → MaxPool`
(32 → 64 → 128 → 256 filtros), Global Average Pooling, Dropout y una capa lineal, con 1,175,786 parámetros en total.
Hago data augmentation en la GPU con volteos, rotaciones de 90° y cambios de brillo y contraste. La entreno con AdamW y
cosine annealing, guardo checkpoints y uso early stopping. En el notebook también muestro los mapas de activación y los
filtros que aprendió.

Para comparar uso un MLP sobre los píxeles (baseline) y, como referencia, una ResNet18 preentrenada
(*transfer learning*). Lo preentrenado son los pesos de todas sus capas menos la última, que vienen de ImageNet
(`torchvision`, `IMAGENET1K_V1`). Lo que hice yo fue reemplazar esa capa final por una nueva de 512 → 10 clases,
redimensionar las imágenes a 128×128 con la normalización de ImageNet y afinar (*fine-tuning*) toda la red durante
8 épocas, con el mismo loop de entrenamiento y la misma augmentation. Todos los demás modelos del
proyecto los entrené desde cero.

### RNN (`03_RNN.ipynb`)

Cada entrada es una ventana de 72 h × 14 variables: las 9 originales (la lluvia en escala `log1p` y la dirección del
viento como seno y coseno) más la codificación seno/coseno de la hora y del día del año. La división es cronológica:
train 2015-2022, validation 2023 y test de enero de 2024 a noviembre de 2025.

La LSTM y la GRU tienen 2 capas de 64 unidades, y del último estado oculto saco 24 salidas, una por hora. Las entreno
con MSE, Adam, gradient clipping, ReduceLROnPlateau y early stopping, y de cada una guardo el checkpoint de la época con
menor loss de validación. De las dos redes me quedo con la de menor MAE en validación. El test solo lo uso al final,
para reportar. Los baselines son la persistencia diaria (la misma hora del día anterior) y
la climatología (el promedio de train para ese mes y esa hora).

### Transformer de puntos extra (`04_Transformer.ipynb`)

Lo implementé desde cero: atención multicabeza (*scaled dot-product*), bloques encoder pre-norm, red feed-forward y
codificación posicional sinusoidal. En el notebook verifico numéricamente que mi atención da lo mismo que
`nn.MultiheadAttention`. Tiene 3 bloques, d_model = 64 y 4 cabezas (103,064 parámetros), y resuelve la misma tarea
con las mismas ventanas que las RNN. También grafico la atención para ver a qué horas del pasado mira el modelo cuando
pronostica.

## Resultados principales (conjunto de test)

En las tablas del MLP, la CNN y las RNN, la negrita marca el mejor valor de cada métrica.

### MLP: deserción estudiantil (664 estudiantes de test)

La tabla compara el MLP con los tres baselines. El recall y la precisión son de la clase *Abandonó*, que es la que
interesa detectar para una alerta temprana.

| Modelo | Accuracy | F1 macro | Recall *Abandonó* | Precisión *Abandonó* | F1 *Sigue inscrito* |
|---|---|---|---|---|---|
| Clase mayoritaria | 0.498 | 0.222 | 0.000 | 0.000 | 0.000 |
| Regresión logística | 0.768 | 0.733 | 0.752 | 0.852 | 0.554 |
| Random Forest | **0.800** | **0.760** | 0.804 | **0.878** | **0.574** |
| MLP (este proyecto) | 0.798 | 0.726 | **0.822** | 0.793 | 0.488 |

![Matriz de confusión MLP](figures/mlp_confusion_matrix.png)

### CNN: EuroSAT (4,050 imágenes de test)

La CNN propia aparece junto al MLP sobre los píxeles (baseline) y a la red preentrenada, que dejo solo como referencia
porque no la entrené desde cero.

| Modelo | Parámetros | Accuracy | F1 macro | Entrenamiento |
|---|---|---|---|---|
| MLP sobre los píxeles (baseline) | 6,358,922 | 0.642 | 0.638 | 0.2 min · mejor época 18 |
| CNN propia (desde cero) | 1,175,786 | 0.979 | 0.978 | 5.3 min · mejor época 28 |
| ResNet18 preentrenada (*transfer learning*, referencia) | 11,181,642 | **0.985** | **0.985** | 3.3 min · mejor época 7 |

![Matriz de confusión CNN](figures/cnn_confusion_matrix.png)
<img src="figures/cnn_wrong_predictions.png" alt="Errores de la CNN" width="640">

### RNN y Transformer: pronóstico de 24 h (16,705 ventanas de test, 2024-2025)

La columna de mejora compara el MAE de cada modelo con el de la persistencia diaria. En las primeras horas esa
comparación favorece a las redes, porque a +1 h la persistencia copia un valor de hace 23 h, mientras que las redes ven
la última hora.

| Modelo | MAE (°C) | RMSE (°C) | MAE a +1 h | MAE a +24 h | Mejora vs. persistencia | Parámetros |
|---|---|---|---|---|---|---|
| Persistencia diaria | 0.983 | 1.388 | 0.984 | 0.983 | - | - |
| Climatología (mes × hora) | 1.323 | 1.784 | 1.323 | 1.322 | -34.5 % | - |
| LSTM | 0.812 | 1.102 | 0.635 | 0.913 | +17.4 % | 55,320 |
| GRU | 0.775 | 1.064 | 0.532 | 0.873 | +21.2 % | 41,880 |
| Transformer (puntos extra) | **0.750** | **1.038** | **0.413** | **0.868** | **+23.7 %** | 103,064 |

En la primera gráfica está el MAE de cada modelo en cada hora del pronóstico, y abajo, la diferencia entre el
Transformer y la GRU: el Transformer le saca más ventaja en las primeras horas, y en los horizontes largos los dos
quedan casi iguales. La segunda es la atención de la última capa del Transformer: cuánto peso le da la última hora de
la ventana a cada una de las 72 horas de entrada, en promedio sobre las primeras 8,000 ventanas del test (pronósticos
de enero a principios de diciembre de 2024). En el eje, −1 h es la última hora que ve el modelo. El pico más alto está
en −5 h y hay un segundo pico cerca de −28 h, unas 24 h antes, o sea en las mismas horas del día anterior. La figura es
ancha: para leer los rótulos, ábrela con un clic.

![Error por horizonte](figures/transformer_mae_by_horizon.png)
![Atención del Transformer](figures/transformer_attention.png)

### Loss final de cada modelo

| Modelo | Función de pérdida | Train | Validation | Test |
|---|---|---|---|---|
| MLP · deserción estudiantil | Cross-entropy | 0.4754 | 0.5824 | 0.5067 |
| MLP sobre los píxeles · EuroSAT (baseline) | Cross-entropy | 0.8127 | 1.0217 | 1.0081 |
| CNN propia · EuroSAT | Cross-entropy | 0.0539 | 0.0694 | 0.0628 |
| ResNet18 preentrenada · EuroSAT | Cross-entropy | 0.0269 | 0.0431 | 0.0365 |
| LSTM · clima | MSE | 0.0856 | 0.0844 | 0.0851 |
| GRU · clima | MSE | 0.0734 | 0.0821 | 0.0795 |
| Transformer · clima (puntos extra) | MSE | 0.0517 | 0.0769 | 0.0756 |

*Train* y *validation* son la loss de la época que guardé en el checkpoint (la mejor en validación). La de train es el
promedio durante esa época, con el dropout activo (y la augmentation, en las CNN), y no sirve para medir la brecha
con validación: la LSTM, por ejemplo, tiene un poco más de loss en train que en validación, y en la CNN propia la loss
de train medida sin dropout ni augmentation baja a 0.036 (sección 13 del notebook 02). *Test* es la misma loss,
evaluada una sola vez en el conjunto de test. En las series de tiempo el MSE está calculado sobre la temperatura
estandarizada (1 unidad = 3.78 °C), por eso no se compara directamente con el MAE en °C.

## Instalación y ejecución

Necesitas Python 3.11 o más reciente (yo lo probé con Python 3.12).

```bash
python3 --version              # debe decir 3.11 o más
git clone https://github.com/PabloP150/proyecto-final-deep-learning.git
cd proyecto-final-deep-learning
python3 -m venv .venv          # en Windows: python -m venv .venv
source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Ejecuta los notebooks en orden (`01` → `04`). Ojo: `04_Transformer.ipynb` necesita que `03_RNN.ipynb` se haya
ejecutado antes, porque reutiliza sus ventanas y sus predicciones. Los notebooks 01, 02 y 03 descargan su dataset
automáticamente, así que la primera vez necesitas internet.

| Notebook | Tiempo aprox. de ejecución (Apple M4 Pro) |
|---|---|
| 01_MLP | ~1 min (CPU) |
| 02_CNN | ~9 min (GPU, MPS) |
| 03_RNN | ~4 min (GPU, MPS) |
| 04_Transformer | ~3 min (GPU, MPS) |

### Google Colab (opcional)

Abre el notebook en Colab con uno de estos enlaces:
[01](https://colab.research.google.com/github/PabloP150/proyecto-final-deep-learning/blob/main/01_MLP.ipynb),
[02](https://colab.research.google.com/github/PabloP150/proyecto-final-deep-learning/blob/main/02_CNN.ipynb),
[03](https://colab.research.google.com/github/PabloP150/proyecto-final-deep-learning/blob/main/03_RNN.ipynb) y
[04](https://colab.research.google.com/github/PabloP150/proyecto-final-deep-learning/blob/main/04_Transformer.ipynb).
Activa la GPU (*Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU*) y ejecuta primero una celda con
estas tres líneas, para que el notebook encuentre `dl_utils.py` y la única librería que Colab no trae instalada:

```
!git clone https://github.com/PabloP150/proyecto-final-deep-learning.git
%cd /content/proyecto-final-deep-learning
!pip install -q torchinfo
```

En Colab cada notebook corre en su propia máquina virtual, así que el 04 no encuentra los datos que preparó el 03 si
lo ejecutaste en otra pestaña. Para el 04, agrega al final de esa misma celda esta línea, que ejecuta antes el 03
completo en la misma máquina (descarga los datos y vuelve a entrenar la LSTM y la GRU):

```
!jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir /tmp 03_RNN.ipynb
```

Los notebooks 02, 03 y 04 eligen solos el dispositivo (CUDA → MPS → CPU), y el 01 siempre usa la CPU. Estos pasos no
los probé en Colab: todos los resultados de este README los obtuve en mi computadora.

### Reproducibilidad

Todas las semillas están fijas (`SEED = 42`). Volví a ejecutar todos los notebooks en mi computadora, incluso desde un
clon limpio con un entorno nuevo, y salieron exactamente las mismas métricas. Para que salgan iguales, cada notebook se
tiene que correr completo y en orden, de la primera celda a la última. En otro hardware (por ejemplo, CUDA en
Colab) los resultados pueden variar un poco, porque PyTorch no garantiza números idénticos entre plataformas.

### Estructura del repositorio

```
├── 01_MLP.ipynb            # MLP · deserción estudiantil
├── 02_CNN.ipynb            # CNN · EuroSAT
├── 03_RNN.ipynb            # LSTM y GRU · clima de Guatemala
├── 04_Transformer.ipynb    # Transformer desde cero (puntos extra) · clima de Guatemala
├── dl_utils.py             # utilidades compartidas (semillas, dispositivo, gráficas)
├── requirements.txt
├── models/                 # checkpoints (.pt) de los mejores modelos (*)
├── results/                # métricas finales en JSON
├── figures/                # todas las gráficas en PNG
└── data/                   # (no versionado) se descarga al ejecutar 01, 02 y 03; el 04 usa los datos del 03
```

(*) Los checkpoints de la ResNet18 (45 MB) y del MLP sobre los píxeles (25 MB) no los subí porque pesan mucho. Se
vuelven a generar al ejecutar `02_CNN.ipynb`.

Los de la CNN propia, la LSTM, la GRU y el Transformer los guardé con los tensores en la GPU de Apple (MPS). Para
abrirlos en una computadora sin esa GPU (por ejemplo, en Colab) hay que cargarlos en la CPU:
`torch.load("models/transformer.pt", map_location="cpu")`. El del MLP (`mlp_best.pt`) ya está guardado en la CPU.

## Conclusiones y aprendizajes

### Sobre los resultados

1. En el problema de deserción, el MLP llega a 79.8 % de accuracy y tiene el mejor recall de *Abandonó* de los cuatro
   modelos: detecta al 82 % de los estudiantes que abandonan, contra 80 % del Random Forest y 75 % de la regresión
   logística. Frente al Random Forest son solo 4 estudiantes más (176 contra 172 de los 214 que abandonaron), a cambio
   de casi el doble de falsas alarmas (46 contra 24), así que no lo tomo como una ventaja clara. Además, en F1 macro
   (0.726) queda por debajo del Random Forest (0.760) y de la regresión logística (0.733), y el Random Forest tiene un
   accuracy casi igual (80.0 %). Con 4,424 filas de datos tabulares el deep learning no gana automáticamente. La
   clase más difícil es *Sigue inscrito* (F1 de 0.49), porque es un estado intermedio y el modelo la confunde tanto
   con *Abandonó* como con *Graduado*.
2. En las imágenes pesó más la arquitectura que la cantidad de parámetros. La CNN propia, con 1.2 millones de
   parámetros, llega a 97.9 % de accuracy, mientras que el MLP sobre los píxeles, con 6.4 millones, se queda en
   64.2 %. Ese MLP lo entrené sin data augmentation y con 20 épocas en lugar de 30, así que una parte de la diferencia
   puede venir de eso, pero con una brecha de más de 33 puntos la mayor parte se la atribuyo a la arquitectura. Las
   convoluciones comparten pesos y miran vecindarios locales, y eso es justo lo que necesita una imagen. La ResNet18
   preentrenada llega a 98.5 % en 8 épocas, pero con 9.5 veces más parámetros. La mayoría de los
   errores de la CNN propia (49 de 87) son entre clases agrícolas (*Cultivo anual*, *Cultivo permanente*, *Pastizal*
   y *Vegetación herbácea*), que a 10 m por píxel se ven muy parecidas.
3. En el pronóstico del clima todas las redes superan a la persistencia diaria (repetir la temperatura de 24 h antes),
   que es un baseline difícil de vencer. La GRU (0.775 °C) le gana a la LSTM (0.812 °C) con menos parámetros, y el
   Transformer que escribí desde cero tiene el menor error de los modelos que probé (0.750 °C, 24 % mejor que la
   persistencia). Frente a la GRU la ventaja es de solo 3 % y está en las primeras horas del pronóstico (a +1 h, 0.41
   contra 0.53 °C). Desde unas 18 h de horizonte desaparece, y como entrené cada red una sola vez, no puedo asegurar
   que se mantenga con otra semilla. El Transformer recibe la hora del día como variable, pero no le dije a qué horas
   del pasado mirar. Su atención aprendió sola a consultar las últimas horas y las mismas horas del día anterior. Los
   peores errores del pronóstico coinciden con frentes fríos, que con datos de una sola ciudad no se anticipan bien.

### Lo que aprendí

- Siempre hay que comparar contra un baseline: sin la persistencia o el Random Forest, un MAE de 0.8 °C o un 80 % de
  accuracy no dicen nada.
- La forma de dividir los datos depende del problema: estratificada para clasificación y cronológica para series de
  tiempo (nunca al azar), y las estadísticas de normalización se calculan solo con train.
- El sobreajuste lo vigilé desde el inicio. En todas las redes guardé el checkpoint de la mejor época y usé early
  stopping, que cortó el entrenamiento del MLP, de las dos RNN y del Transformer. En el notebook de imágenes no llegó
  a activarse, porque la validación siguió mejorando casi hasta el final (en la CNN, la mejor época fue la 28 de 30).
  Además puse dropout en todas las que entrené desde cero, weight decay en el MLP, la CNN y el Transformer, y data
  augmentation en la CNN. En el MLP y en la LSTM las curvas de entrenamiento y validación me mostraron en qué época
  empezaba el sobreajuste, y en la CNN casi no lo hubo.
- Aprendí a escoger la arquitectura según el tipo de dato: convoluciones para imágenes y recurrencia o atención para
  secuencias. Con los datos tabulares el MLP funcionó, pero el Random Forest lo igualó en accuracy y le ganó en F1
  macro, así que ahí conviene probar también modelos de árboles. Escribir la atención a mano y verificarla contra
  PyTorch me sirvió para entender qué hace cada pieza (Q, K, V, el escalado por la raíz de d_k y las cabezas).
- En el análisis de errores vi dónde falla cada modelo. En la CNN, la mayoría de los errores son entre clases
  agrícolas (punto 2). En el pronóstico, la llegada de un frente frío se alcanza a ver en el viento de las últimas
  horas, pero ese viento también es común en días normales, y ningún modelo anticipa cuánto va a bajar la
  temperatura.

### Limitaciones y trabajo futuro

El dataset de deserción es de una sola institución de Portugal y no sé si sus patrones se trasladan a una universidad
de Guatemala. Además el MLP usa los datos del segundo semestre, y para una alerta temprana de verdad habría que
predecir solo con los datos de inscripción y del primer semestre. EuroSAT solo tiene imágenes de Europa, y de las 13
bandas de Sentinel-2 usé solo las 3 RGB. La división de train, validation y test la hice al azar por imagen
(estratificada por clase), así que imágenes vecinas de una misma zona pueden quedar unas en train y otras en test, y el
accuracy de test probablemente es un poco optimista para una región que el modelo nunca vio. Los datos del clima salen de modelos del ECMWF en una cuadrícula (de 9 a
28 km, según el modelo) y no de una estación: describen el área de la ciudad y no un punto exacto. La fuente
también cambia en 2017 (de los reanálisis ERA5-Land y ERA5 a ECMWF IFS) y las dos etapas no dan lo mismo: en 2015 y
2016 el viento medio es de 6.4 y 6.5 km/h y llueven 490 y 410 mm al año, contra 10.4-11.0 km/h y 1,141-2,004 mm de
2017 a 2022. Train mezcla las dos etapas, mientras que validation y test son solo de ECMWF IFS. Y entrené cada red una
sola vez, con la semilla 42.

Si siguiera con el proyecto, entrenaría un MLP solo con los datos de inscripción y del primer semestre, usaría las 13
bandas de Sentinel-2 y ajustaría la CNN con imágenes de Guatemala. En el pronóstico entrenaría solo con 2017-2022, para
que train tenga la misma fuente que validation y test, agregaría variables de una región más amplia que la ciudad para
anticipar los frentes fríos y compararía las redes con una regresión lineal que reciba la misma ventana de 72 h.
También repetiría los entrenamientos con varias semillas para medir la variabilidad, y en el MLP probaría embeddings
para las variables categóricas en lugar del one-hot.

## Referencias

Estas son las referencias completas de los tres datasets. Debajo de la lista va lo que piden sus licencias: el crédito,
el enlace a la licencia y qué cambié en los datos.

- Realinho, V., Vieira Martins, M., Machado, J. y Baptista, L. (2021). *Predict Students' Dropout and Academic Success*
  [dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. Licencia
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Helber, P., Bischke, B., Dengel, A. y Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark for land
  use and land cover classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote
  Sensing*, 12(7), 2217-2226. https://doi.org/10.1109/JSTARS.2019.2918242. El dataset tiene licencia
  [MIT](https://github.com/phelber/EuroSAT/blob/master/LICENSE).
- Helber, P., Bischke, B., Dengel, A. y Borth, D. (2018). Introducing EuroSAT: A novel dataset and deep learning
  benchmark for land use and land cover classification. En *IGARSS 2018, IEEE International Geoscience and Remote
  Sensing Symposium* (pp. 204-207). https://doi.org/10.1109/IGARSS.2018.8519248
- Zippenfenig, P. (2023). *Open-Meteo.com Weather API* [software]. Zenodo. https://doi.org/10.5281/zenodo.7970649
- Hersbach, H. et al. (2023). *ERA5 hourly data on single levels from 1940 to present* [dataset]. ECMWF.
  https://doi.org/10.24381/cds.adbb2d47
- Muñoz Sabater, J. (2019). *ERA5-Land hourly data from 2001 to present* [dataset]. ECMWF.
  https://doi.org/10.24381/cds.e2161bac

En el notebook 01 hice estos cambios a los datos de deserción: traduje al español los nombres de las clases, agregué 3
variables (la tasa de aprobación de cada semestre y el total de cursos no aprobados), pasé las categóricas a one-hot y
estandaricé las numéricas con las estadísticas de train.

Los datos del clima son de [Open-Meteo.com](https://open-meteo.com/) y tienen licencia
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Los descargué con la API y en el notebook 03 los
transformé: pasé la lluvia a `log1p` y la dirección del viento a seno y coseno, agregué la hora y el día del año como
seno y coseno, y estandaricé todas las variables con las estadísticas de train. La parte que viene de ERA5 y ERA5-Land
lleva el aviso que pide Copernicus: "Generated using Copernicus Climate Change Service information 2026". Las imágenes
de EuroSAT, y las figuras del notebook 02 que las muestran, contienen datos modificados de Copernicus Sentinel.
