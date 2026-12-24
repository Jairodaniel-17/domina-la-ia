# Cambios

## 2026-12-24

- Prácticas en inglés para la edición en inglés: carpeta `practice/` (código, datos, guías y `requirements`) e índice en `README.en.md`.
- Índice por libro e instalación en Windows, Mac y Linux en `README.md`; en `practicas/README.md`, qué pide cada práctica y hasta dónde se comprobó.
- Archivos `requirements-cap*.txt` con versiones probadas.
- Arreglado: `faster-whisper` fallaba con `av` 18 o superior; «del rostro al LED» fallaba con OpenCV 5 y no corría sin puerto serial.
- Arreglado: la guía del capítulo 43 pedía un `app.py` y un `requirements.txt` que no existían, y no tenía las correcciones ya hechas en el libro (igual las de los capítulos 1 y 35).
- El capítulo 13 usa las cifras de la tabla del libro; texto del capítulo 15 aclarado.
- `cap42_comprimir_detector.py --npz` genera el `calib.npz` que pide el capítulo 23.
