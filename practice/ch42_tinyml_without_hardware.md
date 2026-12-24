# Chapter 42 — TinyML Without Hardware: The Ladder from Browser to Chip

Book chapter: **42 — AI at the Edge: Tiny Models Everywhere** (Part XI · Open Frontiers: AI in the Real World).
Requirements: **none**—a browser and any computer (Windows, macOS, or Linux; a 2015 laptop will do). Cost: **\$0**. Everything is free and runs in the browser.

The rule of this guide: each rung ends with something *working* that you can show someone. If a rung stalls for more than half an hour, go back to the previous one and break things there: breaking models is how you learn their limits.

## Rung 1 · Five Minutes: Train an AI Live (Teachable Machine)

1. Go to `teachablemachine.withgoogle.com` and pick an **image** project (with a webcam) or an **audio** project (with a microphone).
2. Record 20–30 examples per class. Fun ideas:
   - Image: "me in a normal pose" / "me raising my hand" / "me gone" (out of the frame).
   - Audio: **silence / clap / your voice saying "hello"**.
3. Click **Train** and try it live.
4. **Experiment to break it (important):** turn off the light, move somewhere else, or use someone else's hand. When does it fail? Write down *why* it fails: that's exactly the lesson about representative data in Section 42.2.

What you just did is the full cycle (data → training → test) with the same decisions as a real project, without a single line of code.

## Rung 2 · The Clap Detector on a Simulated ESP32 (Wokwi)

1. Create a free account at `wokwi.com` and open a new **ESP32** project.
2. From the parts menu, add a **potentiometer** (it will act as a simulated analog microphone) connected to GPIO 34, and an **LED** on GPIO 2.
3. Program the skeleton of every edge system (Section 42.2):

```cpp
// Clap detector - minimal skeleton
const int MIC_PIN = 34;   // potentiometer standing in for the microphone
const int LED_PIN = 2;

void setup() {
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
}

void loop() {
  // 1. Sample: a "window" of 50 quick readings
  int peak = 0;
  for (int i = 0; i < 50; i++) {
    int reading = analogRead(MIC_PIN);
    if (reading > peak) peak = reading;
    delay(2);
  }
  // 2. Extract the feature: the energy peak of the window
  // 3. Decide: threshold (no model yet; a model learns the threshold for you)
  bool clap = peak > 3000;
  // 4. Act
  if (clap) {
    digitalWrite(LED_PIN, HIGH);
    Serial.println("clap!");
    delay(400);           // avoid counting the same clap twice
    digitalWrite(LED_PIN, LOW);
  }
}
```

4. Click **Play**: move the potentiometer with your mouse as if it were the microphone and watch for your LED to light up.
5. **Experiment:** what happens to false positives when you lower the threshold to 2000? And to false negatives at 3500? That tug-of-war between two errors is the same one behind every metric in Chapter 4.

## Rung 3 · Your Own Voice Inside the Simulated Chip (Edge Impulse + Wokwi)

This is the star rung: a neural network **trained on your voice, running inside the simulated ESP32**.

1. Create a free account at `studio.edgeimpulse.com` and create a **Keyword spotting** project.
2. With the data collection wizard, use your microphone to record **30 examples per word** of two words you choose (for example "light" and "fan"), plus 30 of background noise.
3. Follow the official *Continuous audio classification* tutorial (or the **Keyword spotting** block in the dashboard): use spectrograms (the 1-second window from Section 42.2), train the small 1D network, and check the confusion matrix.
4. Under **Deployment**, pick **Quantized (INT8)**—see how big it is now? Compare it with the FP32 figure in the dashboard—and export it as an **Arduino library**.
5. In Wokwi, create an ESP32 project and add the exported library. Wokwi has no microphone: use the library's `static_buffer` example, paste in the samples from one of your recordings (Edge Impulse shows them as *raw features*), and click Play: the serial monitor tells you which word it detected and how many milliseconds it took.

What you're looking at: spectrograms, INT8 quantization, inference, and postprocessing—the whole chapter running in a browser tab.

## Rung 4 · Gestures with the Accelerometer (micro:bit in the Browser)

1. Go to `makecode.microbit.org` (a free in-browser simulator from the Micro:bit Educational Foundation) and create a new project.
2. In the simulator, program rules for 3 gestures of the virtual accelerometer: **shake / tilt left / still**.
3. If it detects "shake," show a happy face; "tilt," add a point to a counter.
4. If you have a real V2 board, train your own gestures with **micro:bit CreateAI** (`createai.microbit.org`) and compare the model with your rules. The simulator alone doesn't record training data.
5. **Game:** play rock-paper-scissors against the board, or build an electronic die you "roll" by shaking it.

An equally good alternative for getting started: **Tinkercad Circuits** (`tinkercad.com` → Circuits), widely used in workshops, with Arduino simulation and a friendly block interface.

## Rung 5 · Your Computer as an Edge Device (Local TFLite)

1. In Teachable Machine, export your model from rung 1 in **TensorFlow Lite (Quantized)** format.
2. Download it and load it on your own computer with Python and Google's LiteRT interpreter (Python 3.10 to 3.13; `pip install -r requirements-ch42-tinyml.txt`; there's no build for Intel Macs). Save `model.tflite` next to this program:

```python
# your first TFLite deployment on your own machine
from ai_edge_litert.interpreter import Interpreter
interp = Interpreter(model_path="model.tflite")
interp.allocate_tensors()
input_info  = interp.get_input_details()[0]
output_info = interp.get_output_details()[0]
print("Input shape:", input_info["shape"])      # what the model requires
print("Data type:", input_info["dtype"])        # int8 if you exported it quantized
```

3. **Contention experiment in miniature** (Section 42.6): run the image classifier and, at the same time, play music while you record audio. Watch your resource monitor: two models "fighting" over the CPU is the contention of the N-camera case study, at laptop scale.

## Taking It to the Physical World (When You Want To, Not Because You Have To)

The model from rung 3 is the same on a real ESP32; what changes is the code that reads the microphone. When you decide to buy one (it costs about as much as a lunch at electronics stores), the minimum checklist:

- ESP32 DevKit + a micro-USB **data** cable (not a charge-only one: the classic mistake).
- Connect the real microphone (INMP441 or MAX9814) where the potentiometer was.
- Measure what the simulator can't: real power draw (Section 42.2) and real latency per inference.

## Log (the Book's Format)

Keep your experiments folder with three files per rung: `notes.md` (what you understood), `experiment.*` (the code you touched), and `errors.md` (what failed and how you found out). The third one is worth gold six months from now.
