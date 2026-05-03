// PhantASM v0 — Hybrid latency-gated WAV control

const TH_FAST = 80
const TH_SLOW = 120
const ALPHA   = 0.2

const LAT_LO  = 40
const LAT_HI  = 160
const AMP_LO  = 0.10
const AMP_HI  = 1.00

const FREQ    = 440
const BW      = 30

state route = 0
state lat_ew = 0

on tick ms=20 {
  let lat = observe("BLE.RTT")
  lat_ew  = ewma(lat_ew, lat, ALPHA)

  when route == 0 and lat_ew > TH_SLOW then route = 1
  when route == 1 and lat_ew < TH_FAST then route = 0

  let amp = map(lat_ew, LAT_LO, LAT_HI, AMP_LO, AMP_HI) |> clamp(AMP_LO, AMP_HI)

  when route == 0 {
    emit("WAV.SET", band=0, freq=FREQ, bw=BW, amp=amp)
  }

  assert(amp >= AMP_LO and amp <= AMP_HI)
}
