# EdgeAI-Lab

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-notebook-F9AB00?logo=googlecolab&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-visi%C3%B3n-5C3EE8?logo=opencv&logoColor=white)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-int8-FF6F00?logo=tensorflow&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-Nano%2033%20BLE%20Sense-00979D?logo=arduino&logoColor=white)

Proyecto académico de SENATI, semana 16, HT-04. El objetivo es preparar imágenes y señales IMU, entrenar y comparar modelos en Colab y ejecutar inferencia en el dispositivo de destino. La aplicación de escritorio reconoce dígitos sin Internet. El sketch de Arduino lleva un modelo de gestos a TensorFlow Lite Micro.

[Abrir el notebook de main en Google Colab](https://colab.research.google.com/github/javapgr/EdgeAI-Lab/blob/main/notebooks/S16_HT04_Herramientas_IA.ipynb) · [Notebook de este checkout](notebooks/S16_HT04_Herramientas_IA.ipynb)

## Stack y arquitectura

| Entorno | Tecnologías y función |
| --- | --- |
| Colab | Python, OpenCV, NumPy, pandas y Matplotlib para procesamiento y evidencia. TensorFlow/Keras para entrenamiento y TensorFlow Lite para conversión e inferencia. |
| Escritorio Windows | Python 3.12.10, Tkinter 8.6, OpenCV 5.1.0, Pillow 13.0.0, NumPy 2.4.6 y TensorFlow 2.22.0. El perfil usa Contrib, cuya API Haar se verificó por separado a la misma versión. |
| Arduino | Nano 33 BLE Sense Rev1, core Arduino Mbed OS Nano 4.6.0, Arduino_LSM9DS1 1.1.1 y Chirale_TensorFLowLite 2.0.0. |

```mermaid
flowchart LR
    Data["Imágenes, MNIST y señales IMU sintéticas"] --> Colab["Colab · HO-08, HO-09 y HO-10"]
    Colab --> Results["Figuras, métricas y resumen"]
    Colab --> Digits["mnist_int8.tflite"]
    Digits --> Desktop["Escritorio · OpenCV, Tkinter y TFLite"]
    Colab --> Gestures["gestos.tflite · model.h"]
    Gestures --> Arduino["Arduino · TFLite Micro, LED y salida serie"]
```

| Ruta | Contenido |
| --- | --- |
| [notebooks/](notebooks/) | Notebook integrado de las tres operaciones y exportación ZIP en Colab. |
| [app/](app/) | Reconocimiento de dígitos con Tkinter y detección facial Haar con webcam. |
| [arduino/](arduino/) | Sketch, modelo incorporado como arreglo C y reporte de compilación. |
| [data/samples/](data/samples/) | Muestras versionadas de OpenCV 4.11.0 y copia de la licencia publicada por el repositorio de origen. |
| [models/](models/) | Modelo Keras, cuatro variantes TFLite de MNIST y modelo TFLite de gestos. |
| [results/ho08_opencv/](results/ho08_opencv/) | Figuras de visión, segmentación y detección facial sobre una imagen pública. |
| [results/ho09_tensorflow_lite/](results/ho09_tensorflow_lite/) | Comparación de modelos y evaluación pareada MNIST. |
| [results/ho10_tinyml/](results/ho10_tinyml/) | Resumen y secuencia de simulación de gestos y LED. |
| [results/desktop-mnist/](results/desktop-mnist/) | Inferencias históricas y tres pruebas con dígitos manuscritos. |
| [results/resultadoscolab/](results/resultadoscolab/) | Tres capturas de Colab y el resumen exportado de HT-04. |
| [tests/](tests/) | Regresiones de OpenCV, escritorio y TinyML, y benchmark pareado de MNIST. |
| [src/](src/) | Carpetas reservadas para módulos por operación. Las prácticas integradas se ejecutan en el notebook. |

El dataset MNIST descargado se guarda en `data/mnist.npz`, fuera de Git.

## Instalación y ejecución

### Google Colab

Abre el [notebook integrado](notebooks/S16_HT04_Herramientas_IA.ipynb), conecta un entorno Python y ejecuta las secciones en orden. El notebook usa Internet para las descargas de muestras y de MNIST si faltan. La última sección genera salidas_HT04.zip. Conserva las opciones de muestra y omite las entradas personales para reproducir el flujo sin cámara. El notebook usa primero las muestras locales y descarga las faltantes desde OpenCV 4.11.0. Para Haar usa el OpenCV 4 del runtime si expone la API o un OpenCV Contrib compatible. Si el runtime usa OpenCV 5 base y no ofrece Haar, usa un runtime limpio con un único paquete OpenCV Contrib y reinícialo después de instalarlo. La celda indica cuándo omite detección facial.

### Escritorio en Windows

Desde la raíz del repositorio, usa Windows x64 con Python 3.12.10 y Tkinter. El perfil de [requirements.txt](requirements.txt) se instala en un entorno nuevo para que Contrib sea el único paquete que proporciona cv2.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m tkinter
.\.venv\Scripts\python.exe app/S16_HT04_App_Escritorio_Digitos.py
```

La instalación inicial requiere conexión. Con las dependencias y el modelo disponibles, el reconocimiento se ejecuta localmente sin Internet. Para abrir una foto al iniciar:

```powershell
.\.venv\Scripts\python.exe app/S16_HT04_App_Escritorio_Digitos.py --modelo models/mnist_int8.tflite --imagen data/mi_digito.jpg
```

La app muestra el original, la entrada de 28 × 28, el dígito, la confianza y la latencia. Puede abrir una imagen o usar la cámara. Para probar la cámara, pulsa **Abrir cámara**, coloca el dígito completo dentro del recuadro verde y pulsa **Reconocer captura**. La app procesa el interior del recuadro y muestra su entrada de 28 × 28. El modo archivo guarda la imagen anotada en results/desktop-local/resultado.jpg. La tecla **q** cierra la ventana. [Guía de escritorio](app/README.md)

### Detección facial con webcam

~~~powershell
.\.venv\Scripts\python.exe app/deteccion_rostros.py
~~~

El detector muestra recuadros verdes y un contador por fotograma. Pulsa **Q** o **Esc** para cerrar. Las capturas de rostros identificables se conservan localmente.

### Arduino CLI

Para reproducir la compilación desde la raíz, usa Arduino CLI disponible en PATH.

```powershell
arduino-cli core update-index
arduino-cli core install arduino:mbed_nano@4.6.0
arduino-cli lib install Arduino_LSM9DS1@1.1.1 Chirale_TensorFLowLite@2.0.0
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble arduino/S16_HT04_Gestos_TinyML
```

El sketch usa la IMU LSM9DS1 de la Rev1. Para la Rev2 queda pendiente adaptar y verificar el controlador de la IMU. [Guía del sketch y compilación](arduino/S16_HT04_Gestos_TinyML/README.md)

## HO-08 · Visión por computadora

El notebook lee las propiedades de la imagen, cambia espacios de color, redimensiona, recorta y rota. Aplica suavizado gaussiano, Otsu y Canny. El conteo usa saturación HSV, apertura, contornos y transformada de distancia. La segmentación de verde usa los límites HSV de la guía. La detección facial usa Haar Cascade y ofrece carga de foto y captura en el navegador.

La exportación de Colab registró **14 objetos, 3 verdes y 1 rostro detectado**. El resumen exportado no identifica si se usó muestra, archivo o cámara. Las siguientes figuras se obtuvieron en las pruebas locales históricas de HO-08. Con las muestras versionadas y OpenCV 5.1.0, el cuaderno usa un ROI de **250 × 250** y da **5 356 píxeles verdes**, con 14 objetos y 3 verdes. Su fuente facial predeterminada es Lena de OpenCV 4.11.0. La figura facial de la tabla usa NASA. [Resumen de Colab](results/resultadoscolab/resumen_exportado_ht04.txt)

| Evidencia local | Resultado |
| --- | --- |
| [Lectura de fruits.jpg](results/ho08_opencv/lectura_frutas.png) | 480 × 512 píxeles, 3 canales BGR, uint8. Píxel central (43, 84, 129). |
| [Transformaciones](results/ho08_opencv/transformaciones_frutas.png) | Redimensionado a 224 × 224, recorte central de 240 × 256 y rotación de 30°. |
| [Filtros](results/ho08_opencv/filtros_otsu_canny.png) | Otsu seleccionó el umbral 81 y Canny encontró 4 801 píxeles de borde. |
| [Conteo de objetos](results/ho08_opencv/conteo_smarties.png) | 13 regiones tras la apertura y 14 piezas separadas. |
| [Segmentación verde](results/ho08_opencv/segmentacion_hsv_verde.png) | 3 piezas verdes y 5 362 píxeles de máscara. |
| [Detección facial](results/ho08_opencv/deteccion_facial_nasa.png) | 1 rostro en una fotografía pública de NASA. |

![Máscara HSV y piezas verdes marcadas en la muestra de OpenCV](results/ho08_opencv/segmentacion_hsv_verde.png)

Fuentes de las muestras y de las evidencias faciales. [fruits.jpg en OpenCV 4.11.0](https://github.com/opencv/opencv/blob/4.11.0/samples/data/fruits.jpg) · [smarties.png en OpenCV 4.11.0](https://github.com/opencv/opencv/blob/4.11.0/samples/data/smarties.png) · [Licencia de OpenCV](data/samples/LICENSE.opencv) · [Fotografía de NASA distribuida por scikit-image](https://scikit-image.org/docs/0.22.x/api/skimage.data.html#skimage.data.astronaut)

## HO-09 · MNIST y TensorFlow Lite

Se entrenó una CNN en Keras y se exportaron cuatro variantes TFLite. El flujo de inferencia convierte el trazo en una entrada de 28 × 28, cuantiza a int8 y descuantiza la salida para obtener la confianza. El modelo int8 exportado es el mismo que usa la app.

| Modelo | Tamaño (KiB) | Reducción (×) | Exactitud | Latencia (ms/imagen) |
| --- | ---: | ---: | ---: | ---: |
| Keras | 703,309 | 1,000 | 98,73 % | 76,252 |
| TFLite float32 | 225,828 | 3,114 | 98,73 % | 0,054 |
| TFLite rango dinámico | 63,539 | 11,069 | 98,72 % | 0,059 |
| TFLite float16 | 116,359 | 6,044 | 98,73 % | 0,055 |
| TFLite int8 completo | 63,375 | 11,098 | 98,73 % | 0,114 |

La tabla transcribe la exportación real de Colab. La exactitud corresponde a los 10 000 dígitos de prueba de MNIST. El CSV y el gráfico históricos rotulan KB para valores calculados en KiB. El notebook mide Keras con 200 llamadas individuales a predict y TFLite con 1 000 inferencias individuales. Las rutas de llamada y las cantidades difieren, por lo que esas latencias describen esa ejecución y no permiten comparar ambos motores en igualdad de condiciones. [CSV de Colab](results/ho09_tensorflow_lite/tabla_comparativa.csv) · [Modelo int8](models/mnist_int8.tflite)

![Comparación de tamaño, exactitud y latencia de los modelos MNIST](results/ho09_tensorflow_lite/grafico_comparativo.png)

## HO-10 · Gestos TinyML

El notebook genera 900 ventanas sintéticas con 119 muestras de seis ejes. Normaliza aceleración y giroscopio, entrena la red 714 → 50 → 15 → 3 y simula quieto, golpe y flexión. El LED se activa si la clase es golpe o flexión y la confianza alcanza 0,70.

| Validación | Resultado | Alcance |
| --- | --- | --- |
| Modelo de gestos de Colab | 41 312 bytes (40,3 KiB) | El binario coincide byte por byte con el arreglo de model.h. |
| Evaluación de Colab | 100,0 % de exactitud | Conjunto de prueba sintético. |
| Evaluación sintética local | 180/180 ventanas | Inferencia con el modelo TFLite archivado. |
| Secuencia simulada | 6/6 gestos y 6/6 estados del LED | Simulación Python de inferencia y LED. |
| Compilación Arduino | 184 056 de 983 040 bytes de Flash (18 %) | Arduino CLI 1.5.1, FQBN arduino:mbed_nano:nano33ble. |
| RAM reportada al compilar | 79 192 de 262 144 bytes (30 %) | Variables globales, con 182 952 bytes disponibles para variables locales. |

El 3,9 % de Flash que figura en el resumen de Colab corresponde al peso del modelo frente a 1 MiB. La compilación incluye el firmware completo. El core emitió una advertencia sobre la fuente del reloj de baja frecuencia. [Modelo de gestos](models/gestos.tflite) · [Resumen de Colab](results/resultadoscolab/resumen_exportado_ht04.txt) · [Informe de Arduino](arduino/S16_HT04_Gestos_TinyML/README.md) · [Resumen de simulación](results/ho10_tinyml/tinyml_summary.json) · [Secuencia y estados LED](results/ho10_tinyml/tinyml_validation.csv)

## Pruebas de escritorio y evaluación pareada

Con el mismo modelo INT8 y un hilo, los primeros 100 ejemplos MNIST dieron **100/100** al usar la entrada original y **92/100** al pasar por la app. La ruta de escritorio usó ampliación 4×, margen de 16 píxeles y la polaridad de cada índice del CSV histórico. Hubo ocho regresiones, siete de ellas en el dígito 9, y cero recuperaciones. Las medianas fueron 0,14465 ms en entrada directa y 0,14820 ms en escritorio para escritura del tensor, invocación y lectura. El preprocesamiento queda fuera de ese intervalo. [Resumen pareado](results/ho09_tensorflow_lite/mnist_summary.json) · [CSV pareado](results/ho09_tensorflow_lite/mnist_paired.csv)

La prueba histórica de escritorio registró **92/100** y una mediana de inferencia de **0,0144 ms** en su propio entorno. Las tres pruebas manuscritas registran resultados individuales. [CSV histórico](results/desktop-mnist/inferencia.csv) · [Ejemplo de error 9 → 8](results/desktop-mnist/mnist_test_009.png)

| Dígito manuscrito reconocido | Confianza mostrada | Latencia mostrada | Evidencia |
| --- | ---: | ---: | --- |
| 3 | 71,1 % | 0,15 ms | [Interfaz](results/desktop-mnist/manuscritos/digito_3_captura.png) · [Exportación](results/desktop-mnist/manuscritos/digito_3_resultado.jpg) |
| 9 | 37,9 % | 0,12 ms | [Interfaz](results/desktop-mnist/manuscritos/digito_9_captura.png) · [Exportación](results/desktop-mnist/manuscritos/digito_9_resultado.jpg) |
| 2 | 57,0 % | 0,16 ms | [Interfaz](results/desktop-mnist/manuscritos/digito_2_captura.png) · [Exportación](results/desktop-mnist/manuscritos/digito_2_resultado.jpg) |

![Dígito 9 manuscrito y su entrada de 28 × 28](results/desktop-mnist/manuscritos/digito_9_resultado.jpg)

Desde PowerShell se pueden repetir las pruebas de software. El benchmark necesita el archivo oficial de Keras en la ruta ignorada `data/mnist.npz`.

~~~powershell
.\.venv\Scripts\python.exe -B -X utf8 tests/validate_opencv.py
.\.venv\Scripts\python.exe -B -X utf8 tests/validate_desktop.py
.\.venv\Scripts\python.exe -B -X utf8 tests/validate_tinyml.py
curl.exe --fail --location --output data/mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
.\.venv\Scripts\python.exe -B -X utf8 tests/benchmark_mnist.py --dataset data/mnist.npz
~~~

## Evidencias de Colab

- [HO-08 · Transformaciones y filtros](results/resultadoscolab/ho08_transformaciones_filtros.png)
- [HO-08 · Segmentación HSV](results/resultadoscolab/ho08_segmentacion_hsv.png)
- [HO-09 · Comparación de modelos](results/resultadoscolab/ho09_comparacion_modelos.png)
- [Resumen exportado de HT-04](results/resultadoscolab/resumen_exportado_ht04.txt)

El cuaderno versionado contiene el código integrado. El cuaderno ejecutado se entrega por separado al docente.

## Limitaciones conocidas

- La confianza de escritorio depende del encuadre, contraste y trazos ajenos al dígito. Las capturas manuscritas muestran resultados de casos individuales. El recuadro actual se verificó con fotogramas simulados de ambas polaridades.
- Haar requiere un paquete OpenCV que exponga el clasificador y una entrada con el rostro visible. La captura en Colab depende de los permisos del navegador.
- TinyML se validó por simulación. La compilación documentada corresponde a Nano 33 BLE Sense Rev1. La ejecución del firmware, la toma de señales IMU y el LED físico están pendientes de prueba en placa.
- Tkinter y TensorFlow Lite se probaron en Windows x64. El runtime de Colab puede variar. Los ejemplos derivados de MNIST conservan su licencia. [Fuente y licencia de MNIST](https://keras.io/api/datasets/mnist/)
