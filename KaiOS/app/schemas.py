from pydantic import BaseModel
from typing import Optional, Dict, Any, List

class ChatMessage(BaseModel):
    text: str

class ChatResponse(BaseModel):
    text: str
    meta: Optional[Dict[str, Any]] = None

class Intent(BaseModel):
    name: str
    device_id: Optional[str] = None
    metric: Optional[str] = None
    window: Optional[str] = None
    threshold: Optional[float] = None

class QueryRequest(BaseModel):
    text: str

class QueryReply(BaseModel):
    reply: ChatResponse
