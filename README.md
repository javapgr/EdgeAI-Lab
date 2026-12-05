# EdgeAI-Lab

Proyecto académico de SENATI para la HT-04. Reúne prácticas de visión por computadora con OpenCV e inferencia en dispositivos con TensorFlow Lite y TinyML.

## Estructura

| Carpeta | Propósito |
| --- | --- |
| docs/ | Documentación técnica del proyecto. |
| notebooks/ | Cuadernos de las prácticas para Google Colab. |
| src/ho08_opencv/ | HO-08, procesamiento de imágenes con OpenCV. |
| src/ho09_tensorflow_lite/ | HO-09, conversión, evaluación e inferencia de modelos TensorFlow Lite. |
| src/ho10_tinyml/ | HO-10, reconocimiento de gestos y simulación TinyML. |
| app/ | Aplicación local de reconocimiento de dígitos. |
| arduino/ | Sketch de referencia para reconocimiento de gestos. |
| data/ | Datos de entrada para las prácticas. |
| models/ | Modelos exportados. |
| results/ | Métricas, gráficos y evidencias de las ejecuciones. |

Cada carpeta incluye un archivo .gitkeep para que Git pueda conservarla.

## Muestras y resultados de HO-08

Las dos muestras se conservan en `data/samples/` sin cambios respecto a OpenCV 4.11.0.

- `fruits.jpg` se usa en T03–T05. [Fotografía en OpenCV 4.11.0](https://github.com/opencv/opencv/blob/4.11.0/samples/data/fruits.jpg)
- `smarties.png` se usa en T06. [Imagen en OpenCV 4.11.0](https://github.com/opencv/opencv/blob/4.11.0/samples/data/smarties.png)

La etiqueta 4.11.0 publica la licencia Apache 2.0 en la raíz del repositorio. En `samples/data/` no se encontró un archivo de licencia o aviso específico para estas dos imágenes. La copia local conserva el [texto de licencia de la etiqueta 4.11.0](data/samples/LICENSE.opencv). [Licencia en OpenCV 4.11.0](https://github.com/opencv/opencv/blob/4.11.0/LICENSE)

Abre el [notebook de HO-08](notebooks/HO08_T03_lectura_imagenes.ipynb) y ejecuta las celdas en orden. Si las muestras no están en el directorio de trabajo, el notebook las descarga desde esa misma etiqueta, también en Colab.

Resultados de la ejecución local con OpenCV 4.11.0. Las dimensiones se expresan como alto × ancho.

| Tarea | Resultado | Evidencia |
| --- | --- | --- |
| T03 | 480 × 512, 3 canales BGR, `uint8`. Píxeles BGR en `[0, 0]` (13, 62, 130), `[240, 256]` (43, 84, 129) y `[479, 511]` (17, 40, 55). | [Lectura](results/ho08_t03_lectura.png) |
| T04 | Redimensionada a 224 × 224, recorte central de 240 × 256 y rotación de 30° que conserva 480 × 512. | [Transformaciones](results/ho08_t04_transformaciones.png) |
| T05 | Umbral de Otsu de 81 y 4 801 píxeles de borde con Canny (50, 150). | [Filtros](results/ho08_t05_filtros.png) |
