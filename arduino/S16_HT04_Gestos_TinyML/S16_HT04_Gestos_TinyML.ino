#include <Arduino.h>
#include <Arduino_LSM9DS1.h>
#include <Chirale_TensorFlowLite.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "model.h"

namespace {
constexpr int kLecturas = 119;
constexpr int kEjes = 6;
constexpr int kEntradas = kLecturas * kEjes;
constexpr int kClases = 3;
constexpr int kQuieto = 0;
constexpr float kUmbral = 0.70f;
constexpr unsigned long kEsperaImuMs = 250;
constexpr const char* kGestos[kClases] = {"quieto", "golpe", "flexion"};

alignas(16) uint8_t arena[32 * 1024];
tflite::MicroInterpreter* interprete = nullptr;
TfLiteTensor* entrada = nullptr;
TfLiteTensor* salida = nullptr;
int lecturas = 0;
unsigned long ultimaLectura = 0;
bool ledActivo = false;

void actualizarLed(bool activo) {
  ledActivo = activo;
  digitalWrite(LED_BUILTIN, activo ? HIGH : LOW);
}

bool tensorFloatValido(const TfLiteTensor* tensor, int ancho) {
  return tensor != nullptr && tensor->type == kTfLiteFloat32 &&
         tensor->dims != nullptr && tensor->dims->size == 2 &&
         tensor->dims->data[0] == 1 && tensor->dims->data[1] == ancho;
}

bool inicializarModelo() {
  const tflite::Model* modelo = tflite::GetModel(model);
  if (modelo->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Version de esquema TFLite incompatible.");
    return false;
  }

  static tflite::MicroMutableOpResolver<4> operaciones;
  if (operaciones.AddQuantize() != kTfLiteOk ||
      operaciones.AddFullyConnected() != kTfLiteOk ||
      operaciones.AddSoftmax() != kTfLiteOk ||
      operaciones.AddDequantize() != kTfLiteOk) {
    Serial.println("No se pudieron registrar las operaciones TFLite Micro.");
    return false;
  }

  static tflite::MicroInterpreter micro(modelo, operaciones, arena, sizeof(arena));
  if (micro.AllocateTensors() != kTfLiteOk) {
    Serial.println("No se pudieron reservar los tensores del modelo.");
    return false;
  }

  entrada = micro.input(0);
  salida = micro.output(0);
  if (!tensorFloatValido(entrada, kEntradas) || !tensorFloatValido(salida, kClases)) {
    Serial.println("Se esperaban tensores float32 [1,714] y [1,3].");
    return false;
  }

  interprete = &micro;
  return true;
}

void clasificarVentana() {
  if (interprete->Invoke() != kTfLiteOk) {
    actualizarLed(false);
    Serial.println("Fallo de inferencia.");
    return;
  }

  const float* probabilidades = salida->data.f;
  int clase = kQuieto;
  for (int i = 1; i < kClases; ++i) {
    if (probabilidades[i] > probabilidades[clase]) {
      clase = i;
    }
  }
  const float confianza = probabilidades[clase];
  actualizarLed(clase != kQuieto && confianza >= kUmbral);

  for (int i = 0; i < kClases; ++i) {
    Serial.print(kGestos[i]);
    Serial.print('=');
    Serial.print(probabilidades[i], 3);
    Serial.print(' ');
  }
  Serial.print("| Prediccion: ");
  Serial.print(kGestos[clase]);
  Serial.print(" | Confianza: ");
  Serial.print(confianza, 3);
  Serial.print(" | LED ");
  Serial.println(ledActivo ? "ON" : "OFF");
}
}  // namespace

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  actualizarLed(false);
  Serial.begin(115200);

  if (!IMU.begin()) {
    Serial.println("No se pudo iniciar la IMU LSM9DS1.");
    return;
  }
  if (inicializarModelo()) {
    Serial.println("TinyML listo: quieto, golpe, flexion.");
  }
}

void loop() {
  if (interprete == nullptr) {
    delay(10);
    return;
  }

  if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) {
    if ((lecturas > 0 || ledActivo) && millis() - ultimaLectura > kEsperaImuMs) {
      lecturas = 0;
      actualizarLed(false);
      Serial.println("Ventana descartada: la IMU dejo de entregar lecturas.");
    }
    return;
  }

  float ax, ay, az, gx, gy, gz;
  if (!IMU.readAcceleration(ax, ay, az) || !IMU.readGyroscope(gx, gy, gz)) {
    lecturas = 0;
    actualizarLed(false);
    Serial.println("Lectura IMU invalida.");
    return;
  }
  ultimaLectura = millis();

  // El cuaderno aplana por fila: aX, aY, aZ, gX, gY, gZ por lectura.
  float* fila = entrada->data.f + lecturas * kEjes;
  fila[0] = (constrain(ax, -4.0f, 4.0f) + 4.0f) / 8.0f;
  fila[1] = (constrain(ay, -4.0f, 4.0f) + 4.0f) / 8.0f;
  fila[2] = (constrain(az, -4.0f, 4.0f) + 4.0f) / 8.0f;
  fila[3] = (constrain(gx, -2000.0f, 2000.0f) + 2000.0f) / 4000.0f;
  fila[4] = (constrain(gy, -2000.0f, 2000.0f) + 2000.0f) / 4000.0f;
  fila[5] = (constrain(gz, -2000.0f, 2000.0f) + 2000.0f) / 4000.0f;

  if (++lecturas == kLecturas) {
    lecturas = 0;
    clasificarVentana();
  }
}
