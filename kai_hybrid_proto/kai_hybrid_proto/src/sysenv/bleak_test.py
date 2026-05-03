# test_ble_connect.py
import asyncio
from bleak import BleakClient

ADDR = "F4:1A:4A:CA:EC:5B"

async def main():
    print(f"Trying to connect to {ADDR} ...")
    async with BleakClient(ADDR) as client:
        print("Connected!")
        svcs = await client.get_services()
        for s in svcs:
            print(s)
        print("Done.")

asyncio.run(main())
