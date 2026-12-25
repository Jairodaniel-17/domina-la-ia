# Capítulo 43 — De cero a tu IA en un servidor: guía de despliegue

Capítulo del libro: **43 — IA en la Nube: AWS, GCP, OCI y tu Propio VPS** (Etapa 3 · Llevar a producción).
Requisitos: un VPS con 4-8 GB de RAM y 60 minutos. Los comandos asumen Ubuntu 26.04 o 24.04 (LTS).

## Checklist de despliegue en orden

### 1. Acceso seguro (antes que cualquier cosa)

`ssh-keygen` y `ssh` funcionan en Windows, Mac y Linux. `ssh-copy-id` no existe en Windows: desde PowerShell usa `type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh usuario@IP_DEL_SERVIDOR "mkdir -p .ssh; cat >> .ssh/authorized_keys"`.

```bash
ssh-keygen -t ed25519 -C "tu-cursor"          # en TU equipo, no en el servidor
ssh-copy-id usuario@IP_DEL_SERVIDOR           # copia tu llave pública
sudo nano /etc/ssh/sshd_config                # PasswordAuthentication no
sudo systemctl restart ssh
sudo sshd -T | grep passwordauthentication    # debe decir "no"; si no, revisa sshd_config.d/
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
ollama pull llama3.2
curl http://localhost:11434/api/generate -d '{"model":"llama3.2","prompt":"hola","stream":false}'
```

El puerto 11434 **no** se abre al mundo: el proxy expone con HTTPS tu API, y solo tu API habla con el modelo.

### 4. Contenedor con la API (reproducible)

En el servidor, crea la carpeta `/opt/mi-api` (`sudo mkdir -p /opt/mi-api`) con estos tres archivos (`sudo nano /opt/mi-api/app.py`, etc.).

`app.py`:

```python
import hmac
import json
import os
import urllib.request

from fastapi import FastAPI, Header, HTTPException

MODELO_URL = os.environ.get("MODELO_URL", "http://127.0.0.1:11434")
CLAVE_API = os.environ.get("CLAVE_API", "")
app = FastAPI()


@app.get("/salud")
def salud():
    return {"estado": "ok"}


@app.get("/preguntar")
def preguntar(q: str, x_clave: str = Header("")):
    # Sin clave, cualquiera en internet gastaría tu servidor.
    if not CLAVE_API or not hmac.compare_digest(x_clave.encode(), CLAVE_API.encode()):
        raise HTTPException(401, "clave incorrecta")
    cuerpo = json.dumps({"model": "llama3.2", "prompt": q, "stream": False}).encode()
    pedido = urllib.request.Request(MODELO_URL + "/api/generate", cuerpo,
                                    {"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=300) as r:
        return {"respuesta": json.load(r)["response"]}
```

`requirements.txt`:

```text
fastapi==0.168.4
uvicorn==0.58.0
```

`Dockerfile`:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
ENV MODELO_URL=http://127.0.0.1:11434
USER nobody
CMD ["uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"]
```

Construye y arranca. La clave se genera en el servidor y no se guarda en Git:

```bash
sudo apt install -y docker.io
openssl rand -hex 24                          # copia el resultado: es tu CLAVE_API
sudo docker build -t mi-api /opt/mi-api
# --network host: el contenedor usa la red del servidor y así alcanza a Ollama en 127.0.0.1
sudo docker run -d --restart unless-stopped --network host -e CLAVE_API=PEGA_AQUI_TU_CLAVE mi-api
curl http://127.0.0.1:8000/salud
curl -H "X-Clave: PEGA_AQUI_TU_CLAVE" "http://127.0.0.1:8000/preguntar?q=hola"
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
curl -s https://ia.tudominio.com/salud                  # {"estado":"ok"}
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
