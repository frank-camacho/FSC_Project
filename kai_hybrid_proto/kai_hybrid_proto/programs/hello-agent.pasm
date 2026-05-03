#include "stdlib.pasm"

; init rangos para AMP
MOV r13, 40
MOV r14, 160
MOV r15, 0.1
MOV r6,  1.0

; init
MOV FREQ,   440
MOV DUR_MS, 30
#define ALPHA 0.2

loop:
  BLE.RTT LAT
  EW_UPDATE EW, LAT, ALPHA
  LAT_TO_AMP LAT, AMP
  ASSERT_BETWEEN AMP, 0.0999, 1.0001, "AMP range"
  WAV.SET 0, FREQ, 30, AMP
  WAIT 10
  JMP loop
