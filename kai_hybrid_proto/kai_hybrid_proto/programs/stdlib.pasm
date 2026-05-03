; ---- stdlib.pasm ----

; Constantes útiles
#define EPS 1e-6

; ----- Aliases comunes -----
alias LAT     r0
alias AMP     r1
alias EW      r4
alias FREQ    r11
alias DUR_MS  r12

; ----- Macros -----

; MAP lineal con clamp
%macro MAP dst, x, ilo, ihi, oMin, oMax, clampMin, clampMax
  ; dst = (x-ilo)/(ihi-ilo) -> [0,1]
  SUB r30, {x}, {ilo}
  SUB r31, {ihi}, {ilo}
  DIV r30, r30, r31
  ; escala a [oMin,oMax]
  SUB r31, {oMax}, {oMin}
  MUL r30, r30, r31
  ADD {dst}, r30, {oMin}
  ; clamp
  JEQ .no_min_{dst}, {clampMin}, 0
  JLT .fix_min_{dst}, {dst}, {clampMin}
  JMP .after_min_{dst}
.fix_min_{dst}:
  MOV {dst}, {clampMin}
.after_min_{dst}:

  JEQ .no_max_{dst}, {clampMax}, 0
  JGT .fix_max_{dst}, {dst}, {clampMax}
  JMP .after_max_{dst}
.fix_max_{dst}:
  MOV {dst}, {clampMax}
.after_max_{dst}:
.no_min_{dst}:
.no_max_{dst}:
%end

; EWMA helper: EW <- (1-alpha)*EW + alpha*x
%macro EW_UPDATE ew_reg, x, alpha
  EWMA {ew_reg}, {x}, {alpha}
%end

; Assertions con mensaje opcional (compatibles con VM modificado)
%macro ASSERT_BETWEEN x, lo, hi, msg
  ASSERT_GT {x}, {lo}, {msg}
  ASSERT_LT {x}, {hi}, {msg}
%end

; Pass-through de latencia → AMP (mapea a 0.1..1.0 por defecto)
%macro LAT_TO_AMP x, dst
  ; r13=40 r14=160 r15=0.1 r6=1.0 (si no están inicializados arriba)
  MAP {dst}, {x}, r13, r14, r15, r6, r15, r6
%end
