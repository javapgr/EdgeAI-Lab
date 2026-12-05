# T18 · Gestos TinyML en Arduino Nano 33 BLE Sense

El sketch `S16_HT04_Gestos_TinyML.ino` está preparado para la Nano 33 BLE Sense original (Rev1), que usa la IMU LSM9DS1. La Rev2 usa otra IMU y requiere adaptar y verificar su controlador. [Guía oficial Rev1](https://docs.arduino.cc/tutorials/nano-33-ble-sense/get-started-with-machine-learning) · [Guía oficial Rev2](https://docs.arduino.cc/tutorials/nano-33-ble-sense-rev2/get-started-with-machine-learning)

## Modelo y funcionamiento

`model.h` procede de la exportación `salidas_HT04.zip` de Colab. Se verificó que los 41 312 bytes del arreglo, alineado a 16 bytes, coinciden con `gestos.tflite` del mismo ZIP. El SHA-256 del modelo binario es `f0729891b73cd293f2f6c0ad03e116f894f477e5dd15a828a351c50cb12d8845`. Se comprobó el esquema 3 y los tensores `float32 [1,714]` y `float32 [1,3]`. El resolver registra las cuatro operaciones del modelo: Quantize, FullyConnected, Softmax y Dequantize.

El sketch espera 119 pares de lecturas de aceleración y giro. Por cada par escribe `aX, aY, aZ, gX, gY, gZ` en el tensor de entrada, limita al rango del entrenamiento y aplica `(a + 4) / 8` y `(g + 2000) / 4000`. TensorFlow Lite Micro ejecuta el modelo y el puerto serie, a 115 200 baudios, muestra las probabilidades y la clase ganadora. El LED se enciende con golpe o flexión si la confianza alcanza 0,70. El sketch reserva una arena estática de 32 KiB.

## Compilación sin placa

Desde la raíz del repositorio, con Arduino CLI disponible en PATH:

```powershell
arduino-cli core update-index
arduino-cli core install arduino:mbed_nano@4.6.0
arduino-cli lib install Arduino_LSM9DS1@1.1.1 Chirale_TensorFLowLite@2.0.0
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble arduino/S16_HT04_Gestos_TinyML
```

Bibliotecas de referencia. [Arduino_LSM9DS1](https://github.com/arduino-libraries/Arduino_LSM9DS1) · [Chirale_TensorFlowLite](https://github.com/spaziochirale/Chirale_TensorFlowLite)

La carga del firmware, la lectura de la IMU, la reserva efectiva de tensores al arrancar y el reconocimiento de gestos reales quedan pendientes de una prueba en placa.

## Resultado de compilación

Arduino CLI 1.5.1 compiló y enlazó el sketch para `arduino:mbed_nano:nano33ble` con el core 4.6.0 y las versiones indicadas de ambas bibliotecas.

| Recurso | Uso reportado por Arduino CLI | Disponible para el sketch |
| --- | ---: | ---: |
| Flash | 184 056 bytes (18 %) | 983 040 bytes |
| RAM de variables globales | 79 192 bytes (30 %) | 262 144 bytes |

Arduino CLI reportó 182 952 bytes restantes para variables locales. El core emitió una advertencia sobre el reloj de baja frecuencia e indicó que usará la fuente de cristal predeterminada.
