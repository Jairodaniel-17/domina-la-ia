# Capítulo 42 — Del rostro al LED: percepción + actuador con Arduino simulado

Capítulos del libro: **42 — IA en el Borde** (la cadena completa), **9 — Redes Convolucionales** (cómo "ve" la máquina) y **40 — Robótica** (del píxel al actuador).
Requisitos: una webcam, Python 3.10 a 3.13 con las librerías de `requirements-cap42-rostro.txt` (`pip install -r requirements-cap42-rostro.txt`; no uses OpenCV 5, que ya no trae el detector de rostros de esta práctica), y **Proteus** (si tu universidad lo tiene) **o Wokwi en el navegador (gratis)** como alternativa.
Origen: adaptado de un examen real de *Simulación de Sistemas* (2023) de una universidad peruana — el clásico "une todo lo que aprendiste" de un ciclo completo.

## El desafío original

1. Si un rostro está dentro de un marco (un rectángulo central que dibuja el propio programa), el LED se **enciende**; si no, se **apaga**.
2. La tecla **'n'** activa el comportamiento *normal* ( LED encendido con rostro dentro); la tecla **'i'** activa el *inverso* (encendido con rostro fuera).

Lo interesante es que une las tres piezas que este libro separa en capítulos: **percepción** (¿hay rostro y dónde está?), **decisión** (¿está dentro del marco?) y **actuación** (un LED en un microcontrolador que recibe la orden por serial).

## Pieza 1 · La percepción y la decisión (Python + OpenCV)

```python
# rostro_a_led.py — percepción en la PC, actuación en el Arduino
import cv2, serial, sys

# Serial: el puerto se pasa al ejecutar (COM4, /dev/ttyUSB0...); la tasa, la del simulador
puerto = sys.argv[1] if len(sys.argv) > 1 else "COM4"
try:
    arduino = serial.Serial(puerto, 9600, timeout=1)
except serial.SerialException as e:
    print(f"Sin puerto serial ({e}). Sigo solo con la cámara; el LED no se moverá.")
    arduino = None

cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("No pude abrir la cámara."); sys.exit(1)

modo = "n"           # 'n' normal, 'i' inverso (teclas en la ventana)
encendido_anterior = None

while True:
    ok, frame = cam.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    alto, ancho = frame.shape[:2]

    # El "marco": un rectángulo central de un tercio del ancho y la mitad del alto
    m_ancho, m_alto = ancho // 3, alto // 2
    x0, y0 = (ancho - m_ancho) // 2, (alto - m_alto) // 2
    cv2.rectangle(frame, (x0, y0), (x0 + m_ancho, y0 + m_alto), (0, 200, 0), 2)

    grises = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rostros = cascade.detectMultiScale(grises, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    dentro = False
    for (x, y, w, h) in rostros:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 160, 0), 2)
        cx, cy = x + w // 2, y + h // 2          # centro del rostro
        if x0 < cx < x0 + m_ancho and y0 < cy < y0 + m_alto:
            dentro = True

    encendido = (dentro and modo == "n") or (not dentro and modo == "i")
    cv2.putText(frame, f"modo {modo.upper()}  |  {'ENCENDIDO' if encendido else 'apagado'}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Enviar SOLO cuando cambia el estado (¿por qué? piensa en 30 envíos por segundo...)
    if encendido != encendido_anterior:
        if arduino:
            arduino.write(b"1" if encendido else b"0")
        encendido_anterior = encendido

    cv2.imshow("rostro -> led", frame)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("n"): modo = "n"
    if tecla == ord("i"): modo = "i"
    if tecla == 27: break                      # ESC para salir

cam.release()
if arduino:
    arduino.close()
```

Fíjate en la línea del envío condicional: sin ella, el script enviaría un carácter en *cada* fotograma (~30 por segundo) y saturarías el serial con información repetida. Enviar **solo cuando cambia el estado** es tu primera lección de eficiencia en un canal estrecho — la misma idea del "envío de eventos, no de crudos" del borde.

Guárdalo como `rostro_a_led.py` y ejecútalo con tu puerto: `python rostro_a_led.py COM4` en Windows, `python rostro_a_led.py /dev/ttyUSB0` en Linux, `python rostro_a_led.py /dev/tty.usbserial-XXXX` en Mac (en Mac y Linux puede ser `python3`; en Mac acepta el permiso de cámara para la terminal, y en Linux añade tu usuario al grupo `dialout` si el puerto da «permiso denegado»). Para salir, ESC.

## Pieza 2 · El actuador (sketch de Arduino)

```cpp
// LED en el pin 7; modo 'n' normal o 'i' inverso llega por serial
const int PIN_LED = 7;
char modo = 'n';

void setup() {
  pinMode(PIN_LED, OUTPUT);
  Serial.begin(9600);
}

void loop() {
  if (Serial.available()) {
    char c = (char)Serial.read();
    if (c == 'n' || c == 'i') modo = c;   // cambia el modo
    if (c == '1' || c == '0') {
      bool dentro = (c == '1');
      bool encendido = (modo == 'n') ? dentro : !dentro;
      digitalWrite(PIN_LED, encendido ? HIGH : LOW);
    }
  }
}
```

## Pieza 3 · El circuito en el simulador

### Opción A — Proteus (la del examen original)

1. Componentes: **SIMULINO UNO**, **LED-BLUE**, una resistencia de 220 Ω y **COMPIM** (el manejador de puerto serial de Proteus).
2. Cableado: ánodo del LED → resistencia 220 Ω → pin digital 7; cátodo → GND.
3. **COMPIM**: asígnale un COM físico o virtual y 9600 baudios. El truco de laboratorio: en Windows, crea un **par de puertos virtuales** con com0com (p. ej. COM3 ↔ COM4), apunta el COMPIM a COM3 y abre COM4 en el script de Python. Lo que Python escribe en COM4 "aparece" en el Arduino simulado.
4. Carga el `.hex` del sketch en el SIMULINO (compila con el IDE de Arduino y toma el `.hex` de la carpeta temporal o de las preferencias) y dale Play a la simulación.

### Opción B — Wokwi (gratis, sin instalar nada)

Si no tienes Proteus, monta el mismo circuito en `wokwi.com` (Arduino Uno + LED en el pin 7 con su resistencia), pega el sketch, y usa el **monitor serial integrado** para escribir a mano `n`, `i`, `1` y `0`. No hay webcam en el circuito, pero puedes validar *toda la lógica del actuador* (los cuatro casos: N/encendido, N/apagado, I/encendido, I/apagado) antes de conectar la pieza de Python. La parte de la cámara corre aparte en tu PC con el mismo script, que funciona aunque no haya puerto serial.

## Checklist de pruebas (los "casos N" y "casos I" del examen)

| Modo | Rostro dentro del marco | Rostro fuera | Tecla 'i' después de 'n' |
|---|---|---|---|
| n | LED encendido | LED apagado | invierte el comportamiento al instante |
| i | LED apagado | LED encendido | vuelve al comportamiento original |

## Rompe una cosa (siempre)

- Apaga la luz de la sala: ¿el detector de rostros (Haar) sigue funcionando? ¿Por qué se cae tanto?
- Acércate demasiado o aleja mucho: el `minSize=(80, 80)` y el `scaleFactor=1.2` tienen opinión.
- Pon dos rostros: ¿qué hace tu regla de "dentro del marco"? ¿Debería bastar con uno?
- Quita el envío condicional: abre el monitor serial y mira la inundación. Mídelo.

## Registro (formato del libro)

`notas.md` (qué entendiste), `experimento.py` (tu versión del script) y `errores.md` (qué falló y cómo lo descubriste). Este ejercicio es candidato perfecto: une percepción, decisión y actuación, y cada una de las tres piezas puede fallar por separado.
