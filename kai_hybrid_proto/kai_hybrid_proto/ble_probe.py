import sys, asyncio
from bleak import BleakScanner, BleakClient

async def list_devices():
    print("🔍 Scanning (6s)...")
    devices = await BleakScanner.discover(timeout=6.0)
    for d in devices:
        print(f"{d.address}\t{d.name}")

async def dump_services(addr: str):
    print(f"📡 Connecting to {addr} ...")
    async with BleakClient(addr) as client:
        connected = await client.is_connected()
        print("✅ Connected:", connected)
        if not connected:
            return
        await asyncio.sleep(1.0)
        svcs = client.services  # <-- la nueva forma
        for svc in svcs:
            print(f"SERVICE {svc.uuid}  ({svc.description})")
            for ch in svc.characteristics:
                props = ",".join(ch.properties)
                print(f"  CHAR {ch.uuid}  props=[{props}]  handle={ch.handle}")
                for d in ch.descriptors:
                    print(f"    DESC {d.uuid}")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        asyncio.run(list_devices())
    else:
        asyncio.run(dump_services(sys.argv[1]))
