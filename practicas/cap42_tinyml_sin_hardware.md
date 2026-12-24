# Capítulo 42 — TinyML sin hardware: la escalera del navegador al chip

Capítulo del libro: **42 — IA en el Borde: Modelos Diminutos en Todas Partes** (Parte XI · La IA en el mundo real).
Requisitos: **ninguno** — un navegador y una computadora cualquiera (Windows, macOS o Linux; una laptop de 2015 sirve). Costo: **0**. Todo es gratuito y corre en el navegador.

La regla de esta guía: cada peldaño termina con algo *funcionando* que puedas mostrarle a alguien. Si un peldaño se atasca más de media hora, vuelve al anterior y rompe cosas ahí: romper modelos es como se aprenden sus límites.

## Peldaño 1 · Cinco minutos: entrena una IA en vivo (Teachable Machine)

1. Ve a `teachablemachine.withgoogle.com` y elige un proyecto de **imagen** (con cámara web) o de **audio** (con micrófono).
2. Graba 20-30 ejemplos por clase. Ideas divertidas:
   - Imagen: "yo en pose normal" / "yo levantando la mano" / "yo desaparecido" (sale del cuadro).
   - Audio: **silencio / aplauso / tu voz diciendo "hola"**.
3. Pulsa **Entrenar** y pruébalo en vivo.
4. **Experimento para romper (importante):** apaga la luz, cambia de lugar, o usa la mano de otra persona. ¿Cuándo falla? Escribe *por qué* falla: eso es exactamente la lección de datos representativos de la sección 42.2.

Lo que acabas de hacer es el ciclo completo (datos → entrenamiento → prueba) con las mismas decisiones de un proyecto real, sin una sola línea de código.

## Peldaño 2 · El detector de aplausos en un ESP32 simulado (Wokwi)

1. Crea cuenta gratis en `wokwi.com` y abre un proyecto nuevo **ESP32**.
2. Agrega del menú de piezas un **potenciómetro** (actuará como micrófono analógico simulado) conectado al pin GPIO 34, y un **LED** en el GPIO 2.
3. Programa el esqueleto de todo sistema de borde (sección 42.2):

```cpp
// Detector de aplausos - esqueleto mínimo
const int PIN_MIC = 34;   // potenciómetro simulando el micrófono
const int PIN_LED = 2;

void setup() {
  pinMode(PIN_LED, OUTPUT);
  Serial.begin(115200);
}

void loop() {
  // 1. Muestrear: una "ventana" de 50 lecturas rápidas
  int pico = 0;
  for (int i = 0; i < 50; i++) {
    int lectura = analogRead(PIN_MIC);
    if (lectura > pico) pico = lectura;
    delay(2);
  }
  // 2. Extraer característica: el pico de energía de la ventana
  // 3. Decidir: umbral (aún sin modelo; el modelo aprende el umbral por ti)
  bool aplauso = pico > 3000;
  // 4. Actuar
  if (aplauso) {
    digitalWrite(PIN_LED, HIGH);
    Serial.println("¡aplauso!");
    delay(400);           // evita contar dos veces el mismo aplauso
    digitalWrite(PIN_LED, LOW);
  }
}
```

4. Pulsa **Play**: mueve el potenciómetro con el ratón como si fuera el micrófono y busca tu LED encendido.
5. **Experimento:** ¿qué pasa con los falsos positivos cuando bajas el umbral a 2000? ¿Y con los falsos negativos a 3500? Ese tirón entre dos errores es el mismo de toda métrica del capítulo 4.

## Peldaño 3 · Tu propia voz dentro del chip simulado (Edge Impulse + Wokwi)

Este es el peldaño estrella: una red neuronal **entrenada con tu voz, corriendo dentro del ESP32 simulado**.

1. Crea cuenta gratis en `studio.edgeimpulse.com` y crea un proyecto **Keyword spotting**.
2. Con el asistente de recolección de datos, graba con tu micrófono **30 ejemplos por palabra** de dos palabras que elijas (por ejemplo "luz" y "ventilador"), más 30 de ruido de fondo.
3. Sigue el tutorial oficial *Continuous audio classification* (o el bloque **Keyword spotting** del panel): usa espectrogramas (la ventana de 1 segundo de la sección 42.2), entrena la red pequeña 1D, y revisa la matriz de confusión.
4. En **Deployment**, elige **Quantized (INT8)** — ¿ves cuánto pesa ahora? compáralo con el FP32 del panel — y exporta como **Arduino library**.
5. En Wokwi, crea un proyecto ESP32 y añade la librería exportada. Wokwi no tiene micrófono: usa el ejemplo `static_buffer` de la librería, pega las muestras de una de tus grabaciones (Edge Impulse las muestra como *raw features*) y pulsa Play: el monitor serial dice qué palabra detectó y cuántos milisegundos tardó.

Lo que estás viendo: espectrogramas, cuantización INT8, inferencia y postproceso — el capítulo entero ejecutándose en una pestaña del navegador.

## Peldaño 4 · Gestos con el acelerómetro (micro:bit en el navegador)

1. Ve a `makecode.microbit.org` (simulador gratuito en el navegador, de Micro:bit Educational Foundation) y crea un proyecto nuevo.
2. En el simulador, programa reglas para 3 gestos del acelerómetro virtual: **sacudir / inclinar a la izquierda / quieto**.
3. Si detecta "sacudir", muestra una cara feliz; "inclinar", suma un punto en un contador.
4. Si tienes una placa V2 real, entrena tus propios gestos con **micro:bit CreateAI** (`createai.microbit.org`) y compara el modelo con tus reglas. El simulador solo no graba datos de entrenamiento.
5. **Juego:** haz "piedra, papel o tijera" contra la placa, o un dado electrónico que "lanzas" sacudiendo.

Alternativa igual de buena para empezar: **Tinkercad Circuits** (`tinkercad.com` → Circuits), muy usado en talleres de Latinoamérica, con simulación de Arduino y una interfaz de bloques amable.

## Peldaño 5 · Tu computadora como dispositivo de borde (TFLite local)

1. En Teachable Machine, exporta tu modelo del peldaño 1 en formato **TensorFlow Lite (Quantized)**.
2. Descárgalo y cárgalo en tu propia computadora con Python y el intérprete LiteRT de Google (Python 3.10 a 3.13; `pip install -r requirements-cap42-tinyml.txt`; no hay versión para Mac con procesador Intel). Guarda el `model.tflite` junto a este programa:

```python
# tu primer despliegue TFLite en tu propio equipo
from ai_edge_litert.interpreter import Interpreter
interp = Interpreter(model_path="model.tflite")
interp.allocate_tensors()
entrada  = interp.get_input_details()[0]
salida   = interp.get_output_details()[0]
print("Tamaño de entrada:", entrada["shape"])       # lo que exige el modelo
print("Tipo de datos:", entrada["dtype"])           # int8 si lo exportaste cuantizado
```

3. **Experimento de contención en miniatura** (sección 42.6): corre el clasificador de imágenes y, a la vez, reproduce música mientras grabas audio. Observa tu monitor de recursos: dos modelos "peleando" por CPU es la contención del estudio de caso de N cámaras, en escala de laptop.

## Para llevar al mundo físico (cuando quieras, no cuando toca)

El modelo del peldaño 3 es el mismo en un ESP32 real; lo que cambia es el código que lee el micrófono. Cuando decidas comprar uno (cuesta lo que un almuerzo en tiendas de electrónica de cualquier ciudad del continente), el checklist mínimo:

- ESP32 DevKit + cable micro-USB de **datos** (no de carga: el error clásico).
- Conecta el micrófono real (INMP441 o MAX9814) donde estaba el potenciómetro.
- Mide lo que el simulador no puede: consumo real (sección 42.2) y latencia real por inferencia.

## Registro (formato del libro)

Guarda tu carpeta de experimentos con los tres archivos por peldaño: `notas.md` (lo que entendiste), `experimento.*` (el código que tocaste) y `errores.md` (qué falló y cómo lo descubriste). El tercero es el que vale oro dentro de seis meses.
