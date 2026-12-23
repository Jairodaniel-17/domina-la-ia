# -*- coding: utf-8 -*-
"""practicas/cap22_presupuesto_entrenamiento.py — Capítulo 22 (y apéndice de hardware).

Ejecuta:  python cap22_presupuesto_entrenamiento.py
Requisitos: solo la librería estándar.

Qué practicas:
  1. El presupuesto de memoria de un entrenamiento: pesos + gradientes + estados de Adam.
  2. Cómo ZeRO-2 reparte optimizer y gradientes entre k GPUs.
  3. El tiempo estimado con la regla 6ND del apéndice de FLOPs.

Rompe una cosa: cambia k (número de GPUs) a 4 y predice la memoria por GPU
ANTES de correr. ¿Por qué los pesos NUNCA se reparten en ZeRO-2?
"""

GB = 1024 ** 3

def presupuesto(N_parametros, k_gpus=8, bytes_por_peso=2, tflops_efectivos=350):
    """N en parámetros; bytes_por_peso: 2 = fp16/bf16."""
    pesos = N_parametros * bytes_por_peso            # pesos en memoria
    grads = N_parametros * bytes_por_peso            # gradientes
    adam = N_parametros * 8                          # m + v en fp32 (8 bytes/param)
    total_1gpu = pesos + grads + adam

    # ZeRO-2: pesos enteros por GPU; gradientes y estados de Adam repartidos
    por_gpu = pesos + grads / k_gpus + adam / k_gpus

    # Tiempo: C = 6ND (apéndice B), N aquí es parámetros, D tokens
    D = 20 * N_parametros                # regla Chinchilla: ~20 tokens por parámetro
    flops = 6 * N_parametros * D
    segundos = flops / (tflops_efectivos * 1e12 * k_gpus)
    return total_1gpu, por_gpu, D, segundos

def humano(n_bytes):
    """GB decimales (como el capítulo: 7B x 2 bytes = 14 GB)."""
    n = float(n_bytes)
    for unidad in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000:
            return f"{n:,.1f} {unidad}"
        n /= 1000
    return f"{n:,.1f} PB"

print("=" * 62)
print("PRESUPUESTO DE ENTRENAMIENTO (bf16 + Adam)")
print("=" * 62)

for nombre, N in (("7B", 7e9), ("13B", 13e9), ("70B", 70e9)):
    t1, pg, D, seg = presupuesto(N, k_gpus=8)
    dias = seg / 86400
    print(f"\nModelo {nombre}: {N:,.0f} parámetros, dataset ~{D / 1e9:,.0f} B tokens")
    print(f"  Memoria 1 GPU (sin repartir): {humano(t1)}")
    print(f"  ZeRO-2 con 8 GPUs (por GPU) : {humano(pg)}")
    print(f"  Tiempo ideal 8 GPUs @350 TF/s: {dias:,.0f} días")

print()
print("Lectura: los PESOS no se reparten en ZeRO-2 (cada GPU necesita el modelo");
print("completo para su partición de datos). ZeRO-3 reparte también los pesos,")
print("a cambio de comunicar mucho más. ¿A partir de qué tamaño te obliga a pasar a ZeRO-3?")
