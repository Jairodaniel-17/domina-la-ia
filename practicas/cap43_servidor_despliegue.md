# Capítulo 43 — De cero a tu IA en un servidor: guía de despliegue

Capítulo del libro: **43 — IA en la Nube: AWS, GCP, OCI y tu Propio VPS** (Etapa 3 · Llevar a producción).
Requisitos: un VPS básico (2-4 GB de RAM basta para empezar) y 60 minutos. Los comandos asumen Ubuntu 22.04+.

## Checklist de despliegue en orden

### 1. Acceso seguro (antes que cualquier cosa)

```bash
ssh-keygen -t ed25519 -C "tu-cursor"          # en TU equipo, no en el servidor
ssh-copy-id usuario@IP_DEL_SERVIDOR           # copia tu llave pública
sudo nano /etc/ssh/sshd_config                # PasswordAuthentication no
sudo systemctl restart ssh
```

### 2. Firewall: cerrar todo, abrir lo mínimo

```bash
sudo ufw default deny incoming
sudo ufw allow OpenSSH
sudo ufw allow 80,443/tcp                     # HTTP y HTTPS para el proxy
sudo ufw enable
sudo ufw status
```

### 3. Instalar el modelo (Ollama) y probarlo SOLO en local

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1:8b
curl http://localhost:11434/api/generate -d '{"model":"llama3.1:8b","prompt":"hola","stream":false}'
```

El puerto 11434 **no** se abre al mundo: el proxy lo expone con HTTPS.

### 4. Contenedor con la API (reproducible)

```bash
# Dockerfile mínimo en /opt/mi-api
# FROM python:3.12-slim
# WORKDIR /app
# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt
# COPY app.py .
# ENV MODELO_URL=http://host.containers.internal:11434
# CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
sudo docker build -t mi-api /opt/mi-api && sudo docker run -d --restart unless-stopped -p 127.0.0.1:8000:8000 mi-api
```

### 5. TLS con Caddy (certificado automático)

```bash
sudo apt install -y caddy
# /etc/caddy/Caddyfile:
#   ia.tudominio.com {
#       reverse_proxy 127.0.0.1:8000
#   }
sudo systemctl reload caddy
```

### 6. Verificación observable (la "salida esperada" del experimento)

```bash
curl -s https://ia.tudominio.com/health                 # {"status":"ok"}
sudo ss -tlnp | grep -v 127.0.0.1                       # nada inesperado escuchando
sudo journalctl -u ollama --since "10 min ago"          # logs del modelo
```

### 7. Presupuesto antes del alta (llenar con números reales)

| Concepto | Costo mensual estimado |
|---|---|
| VPS (RAM/CPU) | |
| GPU dedicada (si la necesitas) | |
| IP elástica / ancho de banda | |
| Backups | |
| **Total** | |

Regla de bolsillo del capítulo: `costo_mensual ≈ precio_por_hora × 24 × 30`. Compara contra `llamadas_mensuales × costo_API` para hallar tu punto de equilibrio.

### 8. Las cinco reglas de seguridad (del capítulo, en una línea cada una)

1. Llaves SSH, nunca contraseñas.
2. Puertos cerrados por defecto; `ufw status` es tu amigo.
3. Secretos en variables de entorno del servidor, jamás en Git.
4. Backups probados (un backup que nunca restauraste no existe).
5. Actualizaciones de seguridad automáticas (`unattended-upgrades`).

## Errores clásicos para auto-diagnosticar

| Síntoma | Causa probable |
|---|---|
| "El modelo no responde" desde fuera | puerto no abierto o proxy mal apuntado |
| El servidor muere al cargar el modelo | RAM insuficiente: revisa `dmesg` por OOM killer |
| Factura inesperada | IP elástica sin usar, snapshot olvidado o spot interrumpido sin autostart |
| Certificado vencido | Caddy/certbot sin permiso en el puerto 80 para renovar |

Marca cada casilla al completarla: el despliegue termina cuando la lista está completa, no cuando "ya funciona en mi terminal".
