# Chapter 42 — From Face to LED: Perception + Actuator with a Simulated Arduino

Book chapters: **42 — AI at the Edge** (the whole chain), **9 — Convolutional Neural Networks** (how the machine "sees"), and **40 — Robotics** (from pixel to actuator).
Requirements: a webcam, Python 3.10 to 3.13 with the libraries in `requirements-ch42-face.txt` (`pip install -r requirements-ch42-face.txt`; don't use OpenCV 5, which no longer ships this project's face detector), and **Proteus** (if your school has it) **or Wokwi in the browser (free)** as an alternative.
Origin: adapted from a real 2023 *Systems Simulation* exam at a university in Peru—the classic "put together everything you learned" of a full term.

## The Original Challenge

1. If a face is inside a frame (a central rectangle the program itself draws), the LED turns **on**; if not, it turns **off**.
2. The **'n'** key enables *normal* behavior (LED on with a face inside); the **'i'** key enables *inverted* behavior (on with the face outside).

The interesting part is that it joins the three pieces this book splits into chapters: **perception** (is there a face, and where?), **decision** (is it inside the frame?), and **actuation** (an LED on a microcontroller that receives the command over serial).

## Piece 1 · Perception and Decision (Python + OpenCV)

```python
# face_to_led.py — perception on the PC, actuation on the Arduino
import cv2, serial, sys

# Serial: pass the port on the command line (COM4, /dev/ttyUSB0...); use the simulator's baud rate
port = sys.argv[1] if len(sys.argv) > 1 else "COM4"
try:
    arduino = serial.Serial(port, 9600, timeout=1)
except serial.SerialException as e:
    print(f"No serial port ({e}). Going on with the camera only; the LED won't move.")
    arduino = None

cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Couldn't open the camera."); sys.exit(1)

mode = "n"           # 'n' normal, 'i' inverted (keys in the window)
previous_state = None

while True:
    ok, frame = cam.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]

    # The "frame": a central rectangle, one third of the width, half the height
    box_w, box_h = width // 3, height // 2
    x0, y0 = (width - box_w) // 2, (height - box_h) // 2
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (0, 200, 0), 2)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    inside = False
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 160, 0), 2)
        cx, cy = x + w // 2, y + h // 2          # center of the face
        if x0 < cx < x0 + box_w and y0 < cy < y0 + box_h:
            inside = True

    led_on = (inside and mode == "n") or (not inside and mode == "i")
    cv2.putText(frame, f"mode {mode.upper()}  |  {'ON' if led_on else 'off'}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Send ONLY when the state changes (why? think about 30 sends per second...)
    if led_on != previous_state:
        if arduino:
            arduino.write(b"1" if led_on else b"0")
        previous_state = led_on

    cv2.imshow("face -> led", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("n"): mode = "n"
    if key == ord("i"): mode = "i"
    if key == 27: break                        # ESC to quit

cam.release()
if arduino:
    arduino.close()
```

Look at the conditional send: without it, the script would send a character on *every* frame (~30 per second) and flood the serial line with repeated information. Sending **only when the state changes** is your first lesson in efficiency on a narrow channel—the same "send events, not raw data" idea from the edge.

Save it as `face_to_led.py` and run it with your port: `python face_to_led.py COM4` on Windows, `python face_to_led.py /dev/ttyUSB0` on Linux, `python face_to_led.py /dev/tty.usbserial-XXXX` on a Mac (on Mac and Linux it may be `python3`; on a Mac, allow the terminal to use the camera, and on Linux add your user to the `dialout` group if the port says "permission denied"). Press ESC to quit.

## Piece 2 · The Actuator (Arduino Sketch)

```cpp
// LED on pin 7; mode 'n' normal or 'i' inverted arrives over serial
const int LED_PIN = 7;
char mode = 'n';

void setup() {
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(9600);
}

void loop() {
  if (Serial.available()) {
    char c = (char)Serial.read();
    if (c == 'n' || c == 'i') mode = c;   // switch mode
    if (c == '1' || c == '0') {
      bool inside = (c == '1');
      bool ledOn = (mode == 'n') ? inside : !inside;
      digitalWrite(LED_PIN, ledOn ? HIGH : LOW);
    }
  }
}
```

## Piece 3 · The Circuit in the Simulator

### Option A — Proteus (the one from the original exam)

1. Parts: **SIMULINO UNO**, **LED-BLUE**, a 220 Ω resistor, and **COMPIM** (Proteus's serial port driver).
2. Wiring: LED anode → 220 Ω resistor → digital pin 7; cathode → GND.
3. **COMPIM**: assign it a physical or virtual COM port and 9600 baud. The lab trick: on Windows, create a **pair of virtual ports** with com0com (e.g. COM3 ↔ COM4), point COMPIM at COM3, and open COM4 in the Python script. Whatever Python writes to COM4 "shows up" on the simulated Arduino.
4. Load the sketch's `.hex` into the SIMULINO (compile it with the Arduino IDE and grab the `.hex` from the temporary folder shown in the output) and start the simulation.

### Option B — Wokwi (free, nothing to install)

If you don't have Proteus, build the same circuit at `wokwi.com` (Arduino Uno + LED on pin 7 with its resistor), paste the sketch, and use the **built-in serial monitor** to type `n`, `i`, `1`, and `0` by hand. There's no webcam in the circuit, but you can validate *all the actuator logic* (the four cases: N/on, N/off, I/on, I/off) before connecting the Python piece. The camera part runs separately on your PC with the same script, which works even without a serial port.

## Test Checklist (the Exam's "N Cases" and "I Cases")

| Mode | Face inside the frame | Face outside | 'i' key after 'n' |
|---|---|---|---|
| n | LED on | LED off | inverts the behavior instantly |
| i | LED off | LED on | returns to the original behavior |

## Break One Thing (Always)

- Turn off the room light: does the (Haar) face detector still work? Why does it fail so badly?
- Get too close or move far away: `minSize=(80, 80)` and `scaleFactor=1.2` have opinions.
- Put two faces in view: what does your "inside the frame" rule do? Should one be enough?
- Remove the conditional send: open the serial monitor and look at the flood. Measure it.

## Log (the Book's Format)

`notes.md` (what you understood), `experiment.py` (your version of the script), and `errors.md` (what failed and how you found out). This exercise is a perfect candidate: it joins perception, decision, and actuation, and each of the three pieces can fail on its own.
