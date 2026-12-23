"""Visión clásica y fuga por grupos, con biblioteca estándar y datos sintéticos.

Uso: python practicas/cap9_vision_sintetica.py [--umbral 100]
No entrena un modelo: hace visibles dos controles previos al entrenamiento.
"""
import argparse
from collections import deque


def componentes(imagen, umbral):
    """Áreas y cajas (x0,y0,x1,y1 exclusivo), vecindad de cuatro píxeles."""
    alto, ancho = len(imagen), len(imagen[0])
    vistos, objetos = set(), []
    for y in range(alto):
        for x in range(ancho):
            if imagen[y][x] <= umbral or (x, y) in vistos:
                continue
            cola, puntos = deque([(x, y)]), []
            vistos.add((x, y))
            while cola:
                px, py = cola.popleft()
                puntos.append((px, py))
                for nx, ny in ((px-1, py), (px+1, py), (px, py-1), (px, py+1)):
                    if (0 <= nx < ancho and 0 <= ny < alto
                            and (nx, ny) not in vistos
                            and imagen[ny][nx] > umbral):
                        vistos.add((nx, ny))
                        cola.append((nx, ny))
            xs, ys = zip(*puntos)
            objetos.append({"area": len(puntos),
                            "caja": (min(xs), min(ys), max(xs)+1, max(ys)+1)})
    return objetos


def escena():
    imagen = [[20]*16 for _ in range(12)]
    for y in range(2, 5):
        for x in range(2, 6):
            imagen[y][x] = 200
    for y in range(6, 10):
        for x in range(10, 13):
            imagen[y][x] = 240
    imagen[0][15] = 255  # polvo: componente de un píxel
    return imagen


def grupos(particion):
    return {fila["pieza"] for fila in particion}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--umbral", type=int, default=100)
    args = ap.parse_args()
    if not 0 <= args.umbral <= 255:
        ap.error("el umbral debe estar entre 0 y 255")
    filas = [{"pieza": pieza, "foto": foto}
             for pieza in range(12) for foto in range(10)]
    train_filas = [f for f in filas if f["foto"] < 8]
    test_filas = [f for f in filas if f["foto"] >= 8]
    train = [f for f in filas if f["pieza"] < 8]
    valid = [f for f in filas if 8 <= f["pieza"] < 10]
    test = [f for f in filas if f["pieza"] >= 10]
    fuga = grupos(train_filas) & grupos(test_filas)
    assert len(fuga) == 12
    assert not (grupos(train) & grupos(valid))
    assert not (grupos(train) & grupos(test))
    assert not (grupos(valid) & grupos(test))
    objetos = [o for o in componentes(escena(), args.umbral) if o["area"] >= 4]
    assert len(componentes([[0, 0], [0, 0]], 100)) == 0
    assert componentes([[200]], 100)[0]["area"] == 1
    if args.umbral == 100:
        assert objetos == [{"area": 12, "caja": (2, 2, 6, 5)},
                           {"area": 12, "caja": (10, 6, 13, 10)}]
    if args.umbral == 220:
        assert objetos == [{"area": 12, "caja": (10, 6, 13, 10)}]
    print("Grupos compartidos en split por fotos:", len(fuga))
    print("Grupos train/valid/test:", len(grupos(train)), len(grupos(valid)), len(grupos(test)))
    print("Objetos tras filtro de área:", objetos)
    print("Controles sintéticos: OK. No demuestra exactitud en imágenes reales.")


if __name__ == "__main__":
    main()
