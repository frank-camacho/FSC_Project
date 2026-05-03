# process_ble_rssi.py
import pandas as pd, numpy as np
from ai_core.waveproc import WaveProcessor, WaveCfg
import matplotlib.pyplot as plt

df = pd.read_csv("outputs/ble_rssi.csv")
wp = WaveProcessor(WaveCfg(band_edges=(0.10,0.45), energy_tau=0.25, min_len=16))
winsz = 64
energies = []
idxs = []
rssi = df["rssi"].fillna(method="ffill").values
for i in range(winsz, len(rssi)+1):
    w = rssi[i-winsz:i].astype(float); w = w - np.mean(w)
    energies.append(wp.band_energy(w))
    idxs.append(i-winsz)
pd.DataFrame({"idx": idxs, "energy": energies}).to_csv("outputs/ble_energy.csv", index=False)
plt.plot(energies); plt.title("BLE energy"); plt.savefig("outputs/ble_energy.png", dpi=120)
