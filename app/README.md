
# Aplicación local de dígitos · HT-04

La aplicación carga el modelo int8 una sola vez y procesa las imágenes sin conexión. Usa Python 3.12.10, Tkinter 8.6, OpenCV 5.1.0, NumPy 2.4.6, Pillow 13.0.0 y TensorFlow 2.22.0, comprobados en el entorno existente de Windows. TensorFlow emitió un aviso de deprecación de `tf.lite.Interpreter`; la API funcionó con la versión indicada.

Prepara el entorno desde la [guía de instalación](../README.md#escritorio-en-windows). Desde la raíz del repositorio, en PowerShell:

```powershell
.\.venv\Scripts\python.exe app/S16_HT04_App_Escritorio_Digitos.py
.\.venv\Scripts\python.exe app/S16_HT04_App_Escritorio_Digitos.py --modelo models/mnist_int8.tflite --imagen data/mi_digito.jpg
```

**Abrir imagen** clasifica el archivo y guarda automáticamente `results/desktop-local/resultado.jpg`. **Abrir cámara** muestra la vista previa con un recuadro verde central. **Reconocer captura** procesa únicamente el interior de ese recuadro y cierra la cámara. **Guardar resultado** exporta la vista original, la entrada de 28 × 28 y las métricas. Pulsa **q** para salir. La carpeta de guardado automático está excluida de Git para mantener las imágenes personales en local.

`models/mnist_int8.tflite` es el artefacto de 64 896 bytes de `salidas_HT04.zip`, exportado en Colab. Su SHA-256 es `db03e1622b920fe0aa9af6ed0dcb4073f53df0c4c3fab37f6b564a8cd4cf070b`.

El preprocesamiento reutiliza el suavizado, Otsu y encuadre de 20 píxeles en un lienzo de 28 × 28 del cuaderno. Detecta la polaridad según el borde y rechaza imágenes de contraste insuficiente. Limita los valores al rango int8 antes de convertir y descuantiza la salida para mostrar la confianza. La latencia mide la escritura del tensor, la inferencia y la lectura de salida, con el modelo ya cargado.

## Pruebas de T19 y T20

Se ejecutó el punto de entrada de Tkinter con `--modelo` y `--imagen`. Se comprobó la visualización de ambas vistas, el guardado de imágenes anotadas, el rechazo de entradas inválidas y el cierre de la cámara en la prueba simulada. La prueba con cámara física y con una fotografía de escritura propia queda pendiente.

Se clasificaron las primeras 100 imágenes manuscritas del conjunto de prueba MNIST. Se ampliaron por vecino más cercano, se añadió un margen y se alternó el fondo claro y oscuro para pasar por el flujo completo de preprocesamiento. Se obtuvieron **92 aciertos de 100**, con una mediana de latencia de **0,0144 ms** en una ejecución local con CPU y un hilo. Es una prueba de esta app sobre esa muestra, con dígitos escaneados. [CSV con los 100 resultados](../results/desktop-mnist/inferencia.csv)

El benchmark pareado 004 usó el mismo modelo INT8 en las dos rutas, ampliación 4× y margen de 16 píxeles. Obtuvo 100/100 en los tensores originales y 92/100 tras pasar por la app. Siete de las ocho regresiones fueron dígitos 9. [Resumen pareado](../results/ho09_tensorflow_lite/mnist_summary.json)

Las imágenes anotadas documentan ejemplos correctos e incorrectos. Son adaptaciones de MNIST, por Yann LeCun y Corinna Cortes, con la misma licencia CC BY-SA 3.0. [Fuente de MNIST](https://keras.io/api/datasets/mnist/) · [Licencia CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

## Detección facial

Desde la raíz del repositorio, ejecuta el detector Haar independiente. Requiere acceso a la cámara y un OpenCV con Haar, como el perfil Contrib de la instalación. **Q** o **Esc** cierran la ventana y liberan la cámara.

~~~powershell
.\.venv\Scripts\python.exe app/deteccion_rostros.py
~~~
