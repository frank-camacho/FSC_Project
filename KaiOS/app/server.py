import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from .utils.logging import setup_logging
from .auth import verify_token, require_claim
from .nlu.parser import parse_intent
from .dialogue.manager import DialogueManager
from .schemas import QueryRequest, QueryReply, ChatResponse
from .config import settings

setup_logging()
app = FastAPI(title="KaiOS — Assistant Core", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restringir en prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

dm = DialogueManager()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/v1/assistant/query", response_model=QueryReply)
async def query(req: QueryRequest, authorization: str | None = None):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.split(" ",1)[1]
    payload = verify_token(token)
    tenant_id = int(require_claim(payload, "tenant_id"))

    intent = parse_intent(req.text)
    res = await dm.handle(intent, token=token, tenant_id=tenant_id)
    return {"reply": ChatResponse(text=res["text"], meta=res.get("meta"))}

@app.websocket("/ws")
async def ws(ws: WebSocket):
    # Autenticación por query param ?token=...
    token = ws.query_params.get("token")
    if not token:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    payload = verify_token(token)
    tenant_id = int(require_claim(payload, "tenant_id"))

    await ws.accept()
    await ws.send_json({"role":"assistant","text":"Hola, soy KaiOS. ¿Qué necesitas?"})

    try:
        while True:
            msg = await ws.receive_text()
            try:
                data = json.loads(msg)
                text = data.get("text") or data.get("message") or ""
            except Exception:
                text = msg

            intent = parse_intent(text)
            res = await dm.handle(intent, token=token, tenant_id=tenant_id)
            await ws.send_json({"role":"assistant","text":res["text"],"meta":res.get("meta")})
    except WebSocketDisconnect:
        return
