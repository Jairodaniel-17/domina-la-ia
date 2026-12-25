# Chapter 43 — From Zero to Your AI on a Server: A Deployment Guide

Book chapter: **43 — AI in the Cloud: AWS, GCP, OCI, and Your Own VPS** (Stage 3 · Ship).
Requirements: a VPS with 4–8 GB of RAM and 60 minutes. The commands assume Ubuntu 26.04 or 24.04 (LTS).

## Deployment Checklist, in Order

### 1. Secure access (before anything else)

`ssh-keygen` and `ssh` work on Windows, Mac, and Linux. `ssh-copy-id` doesn't exist on Windows: from PowerShell use `type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh user@SERVER_IP "mkdir -p .ssh; cat >> .ssh/authorized_keys"`.

```bash
ssh-keygen -t ed25519 -C "my-laptop"          # on YOUR computer, not on the server
ssh-copy-id user@SERVER_IP                    # copies your public key
sudo nano /etc/ssh/sshd_config                # PasswordAuthentication no
sudo systemctl restart ssh
sudo sshd -T | grep passwordauthentication    # must say "no"; if not, check sshd_config.d/
```

### 2. Firewall: close everything, open the minimum

```bash
sudo ufw default deny incoming
sudo ufw allow OpenSSH
sudo ufw allow 80,443/tcp                     # HTTP and HTTPS for the proxy
sudo ufw enable
sudo ufw status
```

### 3. Install the model (Ollama) and test it ONLY locally

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
curl http://localhost:11434/api/generate -d '{"model":"llama3.2","prompt":"hello","stream":false}'
```

Port 11434 is **not** opened to the world: the proxy exposes your API over HTTPS, and only your API talks to the model.

### 4. Container with the API (reproducible)

On the server, create the folder `/opt/my-api` (`sudo mkdir -p /opt/my-api`) with these three files (`sudo nano /opt/my-api/app.py`, and so on).

`app.py`:

```python
import hmac
import json
import os
import urllib.request

from fastapi import FastAPI, Header, HTTPException

MODEL_URL = os.environ.get("MODEL_URL", "http://127.0.0.1:11434")
API_KEY = os.environ.get("API_KEY", "")
app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ask")
def ask(q: str, x_key: str = Header("")):
    # Without a key, anyone on the internet would burn through your server.
    if not API_KEY or not hmac.compare_digest(x_key.encode(), API_KEY.encode()):
        raise HTTPException(401, "wrong key")
    body = json.dumps({"model": "llama3.2", "prompt": q, "stream": False}).encode()
    request = urllib.request.Request(MODEL_URL + "/api/generate", body,
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as r:
        return {"answer": json.load(r)["response"]}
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
ENV MODEL_URL=http://127.0.0.1:11434
USER nobody
CMD ["uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"]
```

Build and start it. The key is generated on the server and never goes into Git:

```bash
sudo apt install -y docker.io
openssl rand -hex 24                          # copy the result: it's your API_KEY
sudo docker build -t my-api /opt/my-api
# --network host: the container uses the server's network, so it reaches Ollama on 127.0.0.1
sudo docker run -d --restart unless-stopped --network host -e API_KEY=PASTE_YOUR_KEY_HERE my-api
curl http://127.0.0.1:8000/health
curl -H "X-Key: PASTE_YOUR_KEY_HERE" "http://127.0.0.1:8000/ask?q=hello"
```

### 5. TLS with Caddy (automatic certificate)

```bash
sudo apt install -y caddy
# /etc/caddy/Caddyfile:
#   ai.yourdomain.com {
#       reverse_proxy 127.0.0.1:8000
#   }
sudo systemctl reload caddy
```

### 6. Observable verification (the experiment's "expected output")

```bash
curl -s https://ai.yourdomain.com/health                # {"status":"ok"}
sudo ss -tlnp | grep -v 127.0.0.1                       # nothing unexpected listening
sudo journalctl -u ollama --since "10 min ago"          # model logs
```

### 7. Budget before you sign up (fill in with real numbers)

| Item | Estimated monthly cost |
|---|---|
| VPS (RAM/CPU) | |
| Dedicated GPU (if you need it) | |
| Elastic IP / bandwidth | |
| Backups | |
| **Total** | |

The chapter's rule of thumb: `monthly_cost ≈ price_per_hour × 24 × 30`. Compare it with `monthly_calls × API_cost` to find your break-even point.

### 8. The five security rules (from the chapter, one line each)

1. SSH keys, never passwords.
2. Ports closed by default; `ufw status` is your friend.
3. Secrets in environment variables on the server, never in Git.
4. Tested backups (a backup you've never restored doesn't exist).
5. Automatic security updates (`unattended-upgrades`).

## Classic Mistakes to Self-Diagnose

| Symptom | Likely cause |
|---|---|
| "The model isn't responding" from outside | port not open or proxy pointing at the wrong place |
| The server dies while loading the model | not enough RAM: check `dmesg` for the OOM killer |
| Unexpected bill | unused elastic IP, forgotten snapshot, or an interrupted spot instance with no autostart |
| Expired certificate | Caddy/certbot not allowed on port 80 to renew |

Check each box as you complete it: deployment is done when the list is complete, not when "it works on my terminal."
