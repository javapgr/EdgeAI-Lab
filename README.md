# EdgeAI-Lab

Proyecto de SENATI, Semana 16 · HT-04. Explora visión por computadora, reconocimiento de dígitos y clasificación de gestos con modelos ligeros.

[Abrir en Google Colab](https://colab.research.google.com/github/javapgr/EdgeAI-Lab/blob/main/notebooks/S16_HT04_Herramientas_IA.ipynb) · [Detalle técnico y resultados](https://github.com/javapgr/EdgeAI-Lab/blob/08de5747de8797ce180d26265d505e1ce8e44574/README.md#stack-y-arquitectura)

| Práctica | Qué hace |
| --- | --- |
| **HO-08 · OpenCV** | Procesa imágenes, cuenta objetos y detecta rostros con una webcam. |
| **HO-09 · TensorFlow Lite** | Reconoce dígitos manuscritos en una app de escritorio que funciona sin Internet después de la instalación. |
| **HO-10 · TinyML** | Clasifica tres gestos y simula el control de un LED. Incluye un sketch compilado para Arduino Nano 33 BLE Sense Rev1, pendiente de prueba en placa. |

## Cómo probarlo

Abre el cuaderno en Colab y ejecuta las celdas en orden para recorrer las tres prácticas.

### Escritorio en Windows

Desde la raíz del repositorio, con Python 3.12 y Tkinter:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app/S16_HT04_App_Escritorio_Digitos.py
```

Para usar el detector facial, ejecuta `.\.venv\Scripts\python.exe app/deteccion_rostros.py`. También puedes consultar las [instrucciones de la app](app/README.md) y la [guía de Arduino](arduino/S16_HT04_Gestos_TinyML/README.md).

## Capturas

**Detección facial con OpenCV.** El detector Haar marcó un rostro en una imagen pública de NASA.

<a href="results/ho08_opencv/deteccion_facial_nasa.png"><img src="results/ho08_opencv/deteccion_facial_nasa.png" width="260" alt="Detección de un rostro con OpenCV en una imagen pública de NASA"></a>

**Dígito 3.** 71,1 % de confianza y 0,15 ms de inferencia.

![Aplicación de escritorio con predicción 3, confianza de 71,1 % y latencia de 0,15 ms](results/desktop-mnist/manuscritos/digito_3_captura.png)

**Dígito 9.** 37,9 % de confianza y 0,12 ms de inferencia.

![Aplicación de escritorio con predicción 9, confianza de 37,9 % y latencia de 0,12 ms](results/desktop-mnist/manuscritos/digito_9_captura.png)
