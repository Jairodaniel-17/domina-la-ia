# -*- coding: utf-8 -*-
"""practicas/cap15_rag_minimo.py — Capítulo 15: RAG mínimo sin dependencias.

Ejecuta:  python cap15_rag_minimo.py
Requisitos: solo la librería estándar.

Qué practicas:
  1. Indexar documentos como vectores (bolsa de palabras, el primo pobre de los embeddings).
  2. Recuperar por similitud de coseno, como un buscador semántico.
  3. Ver por qué un reranker (capítulo 15) importa: el orden de los resultados cambia la respuesta.

Rompe una cosa: agrega un documento distractor que comparta palabras con la
consulta pero NO con su significado, y mira si el sistema se equivoca.
"""

import math
import re

DOCUMENTOS = {
    "d1": "El KV cache guarda las claves y valores de los tokens ya procesados para no recomputarlos.",
    "d2": "La cuantización a 4 bits reduce a la mitad la memoria necesaria para ejecutar un modelo.",
    "d3": "RAG busca documentos relevantes en una base de conocimiento y los entrega al modelo como contexto.",
    "d4": "El chunking divide documentos largos en fragmentos para indexarlos en una base vectorial.",
    "d5": "Un reranking con cross-encoder reordena los candidatos recuperados y mejora la precisión final.",
}

CONSULTA = "¿Cómo evito recortar mal los documentos largos para mi buscador?"

def tokenizar(texto):
    return re.findall(r"[a-záéíóúñü0-9]+", texto.lower())

def vectorizar(texto, vocabulario):
    """Bolsa de palabras: cuenta ocurrencias. Sin embeddings, sin magia."""
    vec = {t: 0 for t in vocabulario}
    for t in tokenizar(texto):
        if t in vec:
            vec[t] += 1
    return vec

def coseno(a, b):
    num = sum(a[t] * b[t] for t in a)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0

def main():
    vocabulario = set()
    for doc in DOCUMENTOS.values():
        vocabulario.update(tokenizar(doc))
    vocabulario.update(tokenizar(CONSULTA))

    indice = {k: vectorizar(v, vocabulario) for k, v in DOCUMENTOS.items()}
    q = vectorizar(CONSULTA, vocabulario)

    puntajes = sorted(
        ((coseno(q, v), k) for k, v in indice.items()), reverse=True
    )

    print("=" * 62)
    print(f"Consulta: {CONSULTA}")
    print("=" * 62)
    print("\n[1] Similitud de coseno de la consulta contra cada documento:")
    for s, k in puntajes:
        print(f"    {k}  {s:.3f}  | {DOCUMENTOS[k][:58]}...")

    print("\n[2] Recuperación simple: el mejor resultado va al modelo como contexto")
    mejor = puntajes[0][1]
    print(f"    Contexto elegido -> {DOCUMENTOS[mejor]}")

    print("\n[3] Reranking: aquí d4 gana porque comparte las palabras 'documentos' y")
    print("    'largos' con la consulta, no porque se haya entendido la pregunta.")
    print("    Mira d1 (KV cache), que empata con d3 (RAG) sin tener relación: el")
    print("    cross-encoder del capítulo está para corregir ese orden.")

    print("\nRompe una cosa: agrega el documento")
    print("  'El chunking también se usa en redes para dividir datos grandes.'")
    print("y observa si el sistema puede distinguirlo del significado correcto.")
    print("Eso que acabas de sentir es la diferencia entre contar palabras y")
    print("entender significado: por eso existen los embeddings reales.")

if __name__ == "__main__":
    main()
