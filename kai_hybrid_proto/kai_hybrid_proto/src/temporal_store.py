import json, base64, hashlib
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

def b64e(b: bytes) -> str:
    return base64.b64encode(b).decode()

def b64d(s: str) -> bytes:
    return base64.b64decode(s.encode())

def kdf(key_material: str) -> bytes:
    # Derivación determinista simple (demo)
    return hashlib.sha256(key_material.encode()).digest()

def xor_bytes(a: bytes, b: bytes) -> bytes:
    m = max(len(a), len(b))
    a2 = (a * (m // len(a) + 1))[:m]
    b2 = (b * (m // len(b) + 1))[:m]
    return bytes([x ^ y for x, y in zip(a2, b2)])

@dataclass
class Packet:
    hop_idx: int
    ttl_steps: int
    wait_steps: int
    payload: str   # frame cifrado (b64)
    mac: str       # integridad: payload + hop_idx + key
    seq: int       # orden

@dataclass
class Hop:
    name: str
    delay_steps: int  # delay programado en “ticks”
    buffer: List[Packet]

    def tick(self):
        # Envejece paquetes y acumula espera
        for p in self.buffer:
            p.ttl_steps -= 1
            p.wait_steps += 1

    def enqueue(self, packet: Packet):
        self.buffer.append(packet)

    def ready_to_forward(self):
        """
        Reenvía paquetes cuya espera alcanzó 'delay_steps' y siguen vivos.
        Reinicia 'wait_steps' al reenviar.
        """
        out, keep = [], []
        for p in self.buffer:
            if p.ttl_steps > 0 and p.wait_steps >= self.delay_steps:
                out.append(p)
            else:
                keep.append(p)
        self.buffer = keep
        return out

class LatentFlowStore:
    """
    Almacenamiento efímero en flujo:
      - Serializa info -> JSON -> frames {tot, off, len}|b64(data)
      - Cifra cada frame con XOR(key) (demo), añade MAC(payload+hop_idx+key)
      - Rutea por hops con delays programados; al final retorna al origen
      - Reensambla por offset, recorta a 'tot' y limpia inbox
      - Forense: cuenta remanentes en buffers
    """
    def __init__(self, hop_delays: List[int], key_material: str, ttl_steps: int = 12):
        self.hops = [Hop(name=f"H{i}", delay_steps=d, buffer=[]) for i, d in enumerate(hop_delays)]
        self.key = kdf(key_material)
        self.ttl_steps = ttl_steps
        self.origin_inbox: List[Packet] = []
        self.seq_counter = 0
        self.audit_log = []

    def _mac(self, payload_b64: str, hop_idx: int, ttl_steps: int) -> str:
        # MAC sin TTL para que no cambie por tick (demo)
        h = hashlib.sha256()
        h.update(payload_b64.encode())
        h.update(str(hop_idx).encode())
        h.update(self.key)
        return h.hexdigest()

    def _encrypt_chunk(self, header_bytes: bytes, chunk: bytes) -> str:
        # Frame = header_json | b64(data), luego XOR con key y b64 final
        frame = header_bytes + b'|' + base64.b64encode(chunk)
        c = xor_bytes(frame, self.key)
        return b64e(c)

    def _decrypt_chunk(self, payload_b64: str):
        c = b64d(payload_b64)
        frame = xor_bytes(c, self.key)
        try:
            header_part, data_b64 = frame.split(b'|', 1)
        except ValueError:
            return None, None
        header = json.loads(header_part.decode())
        data = base64.b64decode(data_b64)
        return header, data

    def store(self, info: Dict[str, Any]) -> Dict[str, Any]:
        plain = json.dumps(info, sort_keys=True).encode()
        # tamaño de shard para forzar múltiples paquetes
        shard_size = max(16, len(plain)//4)
        chunks = [plain[i:i+shard_size] for i in range(0, len(plain), shard_size)]
        total = len(plain)

        packets = []
        for i, ch in enumerate(chunks):
            header = {"off": i * shard_size, "len": len(ch), "tot": total}
            enc = self._encrypt_chunk(json.dumps(header, separators=(",", ":")).encode(), ch)
            mac = self._mac(enc, 0, self.ttl_steps)
            pkt = Packet(hop_idx=0, ttl_steps=self.ttl_steps, wait_steps=0,
                         payload=enc, mac=mac, seq=self.seq_counter)
            self.seq_counter += 1
            packets.append(pkt)

        # entra al primer hop
        for p in packets:
            self.hops[0].enqueue(p)
        self.audit_log.append({"event": "store_enqueued", "num_packets": len(packets)})
        return {"num_packets": len(packets), "seq_start": packets[0].seq if packets else -1}

    def step(self):
        # 1) envejece
        for h in self.hops:
            h.tick()

        # 2) reenviar en cadena
        for i, h in enumerate(self.hops):
            out = h.ready_to_forward()
            for p in out:
                # verifica MAC en el contexto del hop actual
                if self._mac(p.payload, i, p.ttl_steps) != p.mac:
                    self.audit_log.append({"event":"drop_mac_fail", "hop": i, "seq": p.seq})
                    continue
                nxt = i + 1
                if nxt < len(self.hops):
                    p.hop_idx = nxt
                    p.mac = self._mac(p.payload, nxt, p.ttl_steps)
                    p.wait_steps = 0
                    self.hops[nxt].enqueue(p)
                else:
                    # regresa a origen
                    p.wait_steps = 0
                    self.origin_inbox.append(p)

        # 3) purga expirados
        for i, h in enumerate(self.hops):
            keep = []
            for p in h.buffer:
                if p.ttl_steps <= 0:
                    self.audit_log.append({"event":"expired_drop", "hop": i, "seq": p.seq})
                else:
                    keep.append(p)
            h.buffer = keep

    def collect(self) -> Optional[bytes]:
        """
        Reensambla según (off,len) y recorta a 'tot'. Limpia inbox tras recolectar.
        """
        if not self.origin_inbox:
            return None
        parts = []
        tot = None
        # ordenar por seq sólo para consistencia de lectura
        self.origin_inbox.sort(key=lambda p: p.seq)
        for p in self.origin_inbox:
            header, data = self._decrypt_chunk(p.payload)
            if header is None:
                continue
            if tot is None:
                tot = header.get("tot")
            parts.append((header.get("off"), data))
        parts.sort(key=lambda x: x[0])
        blob = b''.join(d for _, d in parts)
        if tot is not None:
            blob = blob[:tot]
        self.audit_log.append({"event":"collected", "num_chunks": len(parts)})
        self.origin_inbox.clear()
        return blob

    def forensics(self) -> Dict[str, int]:
        """
        Cuenta remanentes en buffers de hops (paquetes y bytes de payload b64).
        """
        residues_packets = 0
        residues_bytes = 0
        for h in self.hops:
            residues_packets += len(h.buffer)
            residues_bytes += sum(len(p.payload) for p in h.buffer)
        return {"residue_packets": residues_packets, "residue_payload_bytes_b64": residues_bytes}
