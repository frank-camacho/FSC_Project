import sys, asyncio
from bleak import BleakClient

ADDR = sys.argv[1]
UUID_NOTIFY = sys.argv[2]

def cb(_, data: bytearray):
    print(f"NOTIFY {len(data)} bytes:", data.hex(" "))

async def main():
    async with BleakClient(ADDR) as client:
        print("✅ Connected:", client.is_connected)
        await client.start_notify(UUID_NOTIFY, cb)
        print("Listening 10s...")
        await asyncio.sleep(10.0)
        await client.stop_notify(UUID_NOTIFY)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python ble_notify_test.py <ADDR> <UUID_NOTIFY>")
        sys.exit(1)
    asyncio.run(main())
