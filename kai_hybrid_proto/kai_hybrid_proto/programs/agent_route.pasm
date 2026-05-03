; === Kai Hybrid Proto — agent_route (PhantASM) ===
; Control de una banda WAV según latencia BLE con histéresis de ruta.

const ALPHA   = 0.2
const LAT_LO  = 40
const LAT_HI  = 160
const AMP_LO  = 0.10
const AMP_HI  = 1.00

; Histéresis para conmutar route (la VM/Transpiler implementa el toggle)
const TH_FAST = 85     ; volver a route=0 por debajo de esto
const TH_SLOW = 95     ; pasar a route=1 por encima de esto

; Estados persistentes (la VM los inicializa y persiste en KV)
state lat_ew = 0
state route  = 0

on tick ms=20 {
  let lat     = observe("BLE.RTT")
  let lat_ew  = ewma(lat_ew, lat, ALPHA)

  ; mapping con clamp a la ventana de AMP
  let amp = map(lat_ew, LAT_LO, LAT_HI, AMP_LO, AMP_HI) |> clamp(AMP_LO, AMP_HI)

  ; sanity checks
  assert(amp >= AMP_LO and amp <= AMP_HI)

  ; Nota: el transpiler ya emite WAV.SET solo cuando route == 0
  emit("WAV.SET", band=0, freq=440, bw=30, amp=amp)

  ; logging de estado
  print "LAT=", lat, " EW=", lat_ew, " AMP=", amp, " ROUTE=", route
}
