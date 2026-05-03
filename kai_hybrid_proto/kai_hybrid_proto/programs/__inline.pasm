; === PhantASM route test ===
const ALPHA   = 0.2
const LAT_LO  = 40
const LAT_HI  = 160
const AMP_LO  = 0.1
const AMP_HI  = 1.0

; --- histéresis para el cambio de ruta ---
const TH_FAST = 85
const TH_SLOW = 95

on tick ms=20 {
  let lat     = observe("BLE.RTT")
  let lat_ew  = ewma(lat_ew, lat, ALPHA)
  let amp     = map(lat_ew, LAT_LO, LAT_HI, AMP_LO, AMP_HI) |> clamp(AMP_LO, AMP_HI)

  assert(amp >= AMP_LO and amp <= AMP_HI)

  ; esta instrucción solo se ejecutará si route == 0
  emit("WAV.SET", band=0, freq=440, bw=30, amp=amp)

  ; muestra todo: latencia, EWMA, amplitud y estado de ruta
  print "LAT=", lat, " EW=", lat_ew, " AMP=", amp, " ROUTE=", route
}
