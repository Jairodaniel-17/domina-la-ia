"""Teaching subset of MCP over stdio, with no SDK or external services.

Specification revision: 2026-07-28 (no initialize or sessions; every request
declares its version and capabilities in `_meta`).

python practice/ch32_mcp_contract.py --self-test
python practice/ch32_mcp_contract.py --server

It is neither a complete implementation nor fit for production: it leaves out
HTTP, authorization, cancellation, pagination, concurrency, and several
notifications.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
SERVER_INFO = {"name": "teaching-inventory", "version": "1.0"}
CACHEABLE = {"server/discover", "tools/list", "resources/list", "resources/read", "prompts/list"}
URI = "inventory://catalog"
CATALOG = {"P-001": 7, "P-002": 0}


class ProtocolError(Exception):
    def __init__(self, code, message, data=None):
        self.code, self.message, self.data = code, message, data


class Server:
    """Keeps nothing between requests: each one is handled on its own."""

    def handle(self, message):
        request_id = message.get("id") if isinstance(message, dict) else None
        try:
            if (not isinstance(message, dict) or message.get("jsonrpc") != "2.0"
                    or not isinstance(message.get("method"), str)
                    or ("id" in message and (isinstance(request_id, bool)
                        or not isinstance(request_id, (str, int))))):
                raise ProtocolError(-32600, "Invalid request")
            method = message["method"]
            params = message.get("params", {})
            if not isinstance(params, dict):
                raise ProtocolError(-32602, "params must be an object")
            if "id" not in message:
                return None
            meta = params.get("_meta")
            if (not isinstance(meta, dict) or not isinstance(meta.get(META_VERSION), str)
                    or not isinstance(meta.get(META_CAPABILITIES), dict)):
                raise ProtocolError(-32602, f"Missing _meta; this server speaks {VERSION}")
            if meta[META_VERSION] != VERSION:
                raise ProtocolError(-32022, "Unsupported protocol version",
                                    {"supported": [VERSION], "requested": meta[META_VERSION]})
            if method == "server/discover":
                result = {"supportedVersions": [VERSION],
                          "capabilities": {"tools": {}, "resources": {}, "prompts": {}}}
            elif method == "tools/list":
                result = {"tools": [{"name": "get_stock",
                    "description": "Looks up units of a SKU in the fictional catalog; does not write.",
                    "inputSchema": {"type": "object", "properties": {"sku": {"type": "string"}},
                                    "required": ["sku"], "additionalProperties": False}}]}
            elif method == "tools/call":
                args = params.get("arguments", {})
                if (params.get("name") != "get_stock" or not isinstance(args, dict)
                        or set(args) != {"sku"} or not isinstance(args.get("sku"), str)):
                    raise ProtocolError(-32602, "Invalid tool or arguments")
                sku = args["sku"]
                record = {"sku": sku, "units": CATALOG.get(sku)}
                result = {"content": [{"type": "text", "text": json.dumps(record)}],
                          "isError": sku not in CATALOG}
            elif method == "resources/list":
                result = {"resources": [{"uri": URI, "name": "Fictional catalog",
                                         "mimeType": "application/json"}]}
            elif method == "resources/read":
                if params.get("uri") != URI:
                    raise ProtocolError(-32602, "URI not allowed in this demo")
                result = {"contents": [{"uri": URI, "mimeType": "application/json",
                                        "text": json.dumps(CATALOG)}]}
            elif method == "prompts/list":
                result = {"prompts": [{"name": "summarize_catalog",
                    "description": "Template for reading the fictional catalog."}]}
            elif method == "prompts/get":
                if params.get("name") != "summarize_catalog":
                    raise ProtocolError(-32602, "Unknown template")
                result = {"messages": [{"role": "user", "content": {"type": "text",
                    "text": "Summarize the authorized catalog; do not make up stock."}}]}
            else:
                raise ProtocolError(-32601, "Method not found")
            result["resultType"] = "complete"
            result["_meta"] = {"io.modelcontextprotocol/serverInfo": SERVER_INFO}
            if method in CACHEABLE:
                result.update(ttlMs=0, cacheScope="private")
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except ProtocolError as error:
            detail = {"code": error.code, "message": error.message}
            if error.data:
                detail["data"] = error.data
            return {"jsonrpc": "2.0", "id": request_id, "error": detail}


def serve():
    server = Server()
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None,
                     "error": {"code": -32700, "message": "Invalid JSON"}}
        else:
            reply = server.handle(message)
        if reply is not None:
            print(json.dumps(reply, ensure_ascii=True), flush=True)


def self_test():
    def request(i, method, params=None, version=VERSION):
        meta = {META_VERSION: version, META_CAPABILITIES: {}}
        return {"jsonrpc": "2.0", "id": i, "method": method,
                "params": {**(params or {}), "_meta": meta}}
    messages = [{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                request(2, "server/discover"),
                {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}},
                request(3, "tools/list"), request(4, "tools/call",
                    {"name": "get_stock", "arguments": {"sku": "P-001"}}),
                request(5, "tools/call", {"name": "get_stock", "arguments": {"sku": 7}}),
                request(6, "resources/list"), request(7, "resources/read", {"uri": URI}),
                request(8, "resources/read", {"uri": "file:///secret"}),
                request(9, "prompts/list"), request(10, "prompts/get", {"name": "summarize_catalog"}),
                request(11, "does_not_exist"), request(12, "tools/call",
                    {"name": "get_stock", "arguments": {"sku": "NO-SUCH-SKU"}}),
                request(13, "tools/list", version="1900-01-01")]
    payload = "\n".join(json.dumps(m) for m in messages) + "\n{\n"
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--server"],
                          input=payload, text=True, capture_output=True, timeout=10, check=True)
    replies = [json.loads(l) for l in proc.stdout.splitlines()]
    assert len(replies) == 14, replies
    by_id = {r["id"]: r for r in replies}
    assert by_id[1]["error"]["code"] == -32602
    assert by_id[2]["result"]["supportedVersions"] == [VERSION]
    assert set(by_id[2]["result"]["capabilities"]) == {"tools", "resources", "prompts"}
    assert by_id[3]["result"]["tools"][0]["name"] == "get_stock"
    assert json.loads(by_id[4]["result"]["content"][0]["text"])["units"] == 7
    assert by_id[5]["error"]["code"] == -32602
    assert by_id[6]["result"]["resources"][0]["uri"] == URI
    assert json.loads(by_id[7]["result"]["contents"][0]["text"]) == CATALOG
    assert by_id[8]["error"]["code"] == -32602
    assert by_id[9]["result"]["prompts"][0]["name"] == "summarize_catalog"
    assert by_id[10]["result"]["messages"][0]["role"] == "user"
    assert by_id[11]["error"]["code"] == -32601
    assert by_id[12]["result"]["isError"] is True
    assert by_id[13]["error"]["code"] == -32022
    assert by_id[13]["error"]["data"]["supported"] == [VERSION]
    assert all(r["result"]["resultType"] == "complete" for r in replies if "result" in r)
    assert by_id[None]["error"]["code"] == -32700
    assert proc.stderr == "", proc.stderr
    print("stdio self-test: 14 responses checked; notification got no reply: OK")
    print("Teaching subset. It does not certify compatibility or production safety.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--server", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    self_test() if args.self_test else serve()
