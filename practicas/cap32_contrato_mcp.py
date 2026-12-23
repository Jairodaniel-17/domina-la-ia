"""Subconjunto MCP didáctico por stdio, sin SDK ni servicios externos.

Revisión de la especificación: 2026-07-28 (sin initialize ni sesiones; cada
petición declara su versión y sus capacidades en `_meta`).

python practicas/cap32_contrato_mcp.py --self-test
python practicas/cap32_contrato_mcp.py --servidor

No es una implementación completa ni apta para producción: omite HTTP,
autorización, cancelación, paginación, concurrencia y varias notificaciones.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPACIDADES = "io.modelcontextprotocol/clientCapabilities"
SERVIDOR = {"name": "inventario-didactico", "version": "1.0"}
CACHEABLES = {"server/discover", "tools/list", "resources/list", "resources/read", "prompts/list"}
URI = "inventario://catalogo"
CATALOGO = {"P-001": 7, "P-002": 0}


class ErrorProtocolo(Exception):
    def __init__(self, codigo, mensaje, datos=None):
        self.codigo, self.mensaje, self.datos = codigo, mensaje, datos


class Servidor:
    """No guarda nada entre peticiones: cada una se atiende por sí sola."""

    def atender(self, mensaje):
        identificador = mensaje.get("id") if isinstance(mensaje, dict) else None
        try:
            if (not isinstance(mensaje, dict) or mensaje.get("jsonrpc") != "2.0"
                    or not isinstance(mensaje.get("method"), str)
                    or ("id" in mensaje and (isinstance(identificador, bool)
                        or not isinstance(identificador, (str, int))))):
                raise ErrorProtocolo(-32600, "Solicitud no válida")
            metodo = mensaje["method"]
            params = mensaje.get("params", {})
            if not isinstance(params, dict):
                raise ErrorProtocolo(-32602, "params debe ser un objeto")
            if "id" not in mensaje:
                return None
            meta = params.get("_meta")
            if (not isinstance(meta, dict) or not isinstance(meta.get(META_VERSION), str)
                    or not isinstance(meta.get(META_CAPACIDADES), dict)):
                raise ErrorProtocolo(-32602, f"Falta _meta; este servidor habla {VERSION}")
            if meta[META_VERSION] != VERSION:
                raise ErrorProtocolo(-32022, "Versión de protocolo no admitida",
                                     {"supported": [VERSION], "requested": meta[META_VERSION]})
            if metodo == "server/discover":
                resultado = {"supportedVersions": [VERSION],
                             "capabilities": {"tools": {}, "resources": {}, "prompts": {}}}
            elif metodo == "tools/list":
                resultado = {"tools": [{"name": "consultar_stock",
                    "description": "Consulta unidades de un SKU del catálogo ficticio; no escribe.",
                    "inputSchema": {"type": "object", "properties": {"sku": {"type": "string"}},
                                    "required": ["sku"], "additionalProperties": False}}]}
            elif metodo == "tools/call":
                args = params.get("arguments", {})
                if (params.get("name") != "consultar_stock" or not isinstance(args, dict)
                        or set(args) != {"sku"} or not isinstance(args.get("sku"), str)):
                    raise ErrorProtocolo(-32602, "Herramienta o argumentos no válidos")
                sku = args["sku"]
                dato = {"sku": sku, "unidades": CATALOGO.get(sku)}
                resultado = {"content": [{"type": "text", "text": json.dumps(dato)}],
                             "isError": sku not in CATALOGO}
            elif metodo == "resources/list":
                resultado = {"resources": [{"uri": URI, "name": "Catálogo ficticio",
                                             "mimeType": "application/json"}]}
            elif metodo == "resources/read":
                if params.get("uri") != URI:
                    raise ErrorProtocolo(-32602, "URI no permitida en esta demo")
                resultado = {"contents": [{"uri": URI, "mimeType": "application/json",
                                           "text": json.dumps(CATALOGO)}]}
            elif metodo == "prompts/list":
                resultado = {"prompts": [{"name": "resumir_catalogo",
                    "description": "Plantilla de lectura del catálogo ficticio."}]}
            elif metodo == "prompts/get":
                if params.get("name") != "resumir_catalogo":
                    raise ErrorProtocolo(-32602, "Plantilla desconocida")
                resultado = {"messages": [{"role": "user", "content": {"type": "text",
                    "text": "Resume el catálogo autorizado; no inventes existencias."}}]}
            else:
                raise ErrorProtocolo(-32601, "Método no encontrado")
            resultado["resultType"] = "complete"
            resultado["_meta"] = {"io.modelcontextprotocol/serverInfo": SERVIDOR}
            if metodo in CACHEABLES:
                resultado.update(ttlMs=0, cacheScope="private")
            return {"jsonrpc": "2.0", "id": identificador, "result": resultado}
        except ErrorProtocolo as error:
            detalle = {"code": error.codigo, "message": error.mensaje}
            if error.datos:
                detalle["data"] = error.datos
            return {"jsonrpc": "2.0", "id": identificador, "error": detalle}


def servir():
    servidor = Servidor()
    for linea in sys.stdin:
        try:
            mensaje = json.loads(linea)
        except json.JSONDecodeError:
            respuesta = {"jsonrpc": "2.0", "id": None,
                         "error": {"code": -32700, "message": "JSON no válido"}}
        else:
            respuesta = servidor.atender(mensaje)
        if respuesta is not None:
            print(json.dumps(respuesta, ensure_ascii=True), flush=True)


def autoprueba():
    def peticion(i, metodo, params=None, version=VERSION):
        meta = {META_VERSION: version, META_CAPACIDADES: {}}
        return {"jsonrpc": "2.0", "id": i, "method": metodo,
                "params": {**(params or {}), "_meta": meta}}
    mensajes = [{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                peticion(2, "server/discover"),
                {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}},
                peticion(3, "tools/list"), peticion(4, "tools/call",
                    {"name": "consultar_stock", "arguments": {"sku": "P-001"}}),
                peticion(5, "tools/call", {"name": "consultar_stock", "arguments": {"sku": 7}}),
                peticion(6, "resources/list"), peticion(7, "resources/read", {"uri": URI}),
                peticion(8, "resources/read", {"uri": "file:///secreto"}),
                peticion(9, "prompts/list"), peticion(10, "prompts/get", {"name": "resumir_catalogo"}),
                peticion(11, "no_existe"), peticion(12, "tools/call",
                    {"name": "consultar_stock", "arguments": {"sku": "NO-EXISTE"}}),
                peticion(13, "tools/list", version="1900-01-01")]
    entrada = "\n".join(json.dumps(m) for m in mensajes) + "\n{\n"
    proceso = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--servidor"],
                             input=entrada, text=True, capture_output=True, timeout=10, check=True)
    respuestas = [json.loads(l) for l in proceso.stdout.splitlines()]
    assert len(respuestas) == 14, respuestas
    por_id = {r["id"]: r for r in respuestas}
    assert por_id[1]["error"]["code"] == -32602
    assert por_id[2]["result"]["supportedVersions"] == [VERSION]
    assert set(por_id[2]["result"]["capabilities"]) == {"tools", "resources", "prompts"}
    assert por_id[3]["result"]["tools"][0]["name"] == "consultar_stock"
    assert json.loads(por_id[4]["result"]["content"][0]["text"])["unidades"] == 7
    assert por_id[5]["error"]["code"] == -32602
    assert por_id[6]["result"]["resources"][0]["uri"] == URI
    assert json.loads(por_id[7]["result"]["contents"][0]["text"]) == CATALOGO
    assert por_id[8]["error"]["code"] == -32602
    assert por_id[9]["result"]["prompts"][0]["name"] == "resumir_catalogo"
    assert por_id[10]["result"]["messages"][0]["role"] == "user"
    assert por_id[11]["error"]["code"] == -32601
    assert por_id[12]["result"]["isError"] is True
    assert por_id[13]["error"]["code"] == -32022
    assert por_id[13]["error"]["data"]["supported"] == [VERSION]
    assert all(r["result"]["resultType"] == "complete" for r in respuestas if "result" in r)
    assert por_id[None]["error"]["code"] == -32700
    assert proceso.stderr == "", proceso.stderr
    print("Autoprueba stdio: 14 respuestas verificadas; notificación sin respuesta: OK")
    print("Subconjunto didáctico. No certifica compatibilidad ni seguridad de producción.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    modos = ap.add_mutually_exclusive_group(required=True)
    modos.add_argument("--servidor", action="store_true")
    modos.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    autoprueba() if args.self_test else servir()
