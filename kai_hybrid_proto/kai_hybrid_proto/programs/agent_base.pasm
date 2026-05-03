; ---- agent_base.pasm ----
#include "stdlib.pasm"

; Constantes iniciales
#define ALPHA 0.2

; Prepara rangos para MAP LAT→AMP
MOV r13, 40       ; LAT low (ms)
MOV r14, 160      ; LAT high (ms)
MOV r15, 0.1      ; AMP min
MOV r6,  1.0      ; AMP max

; Fijos (p.ej. síntesis)
MOV FREQ,   440
MOV DUR_MS, 30

; Loop principal
main:
  ; 1) Observación (dummy BLE.RTT ya setea e.OBS.LAT en VM)
  BLE.RTT r0

  ; 2) EWMA de latencia
  EW_UPDATE EW, LAT, ALPHA

  ; 3) Routing simple por umbral (80..120 ms como ejemplo)
  MOV r2, 80
  MOV r3, 120
  JEQ .route_none, LAT, LAT ; no-op pero etiqueta por simetría
  JLT .route_low,  LAT, r2
  JGT .route_high, LAT, r3
  ; en banda
  STORE "route", 1
  JMP .route_done
.route_low:
  STORE "route", 0
  JMP .route_done
.route_high:
  STORE "route", 2
.route_done:

  ; 4) Normalización LAT→AMP
  LAT_TO_AMP LAT, AMP

  ; 5) Sanidad
  ASSERT_BETWEEN AMP, 0.0999, 1.0001, "AMP in [0.1,1.0]"

  ; 6) Salida (placeholder de audio / IO real)
  ; WAV.SET band=0, freq=FREQ, bw=30, amp=AMP
  WAV.SET 0, FREQ, 30, AMP

  ; 7) Ritmo de lazo
  WAIT 10

  JMP main
