%macro LATCH_HYST out_reg, x, lo, hi
  ; si x < lo → 0, si x > hi → 1, si entre → conserva
  JLT .set0_{out_reg}, {x}, {lo}
  JGT .set1_{out_reg}, {x}, {hi}
  ; conservar
  JMP .done_{out_reg}
.set0_{out_reg}:
  MOV {out_reg}, 0
  JMP .done_{out_reg}
.set1_{out_reg}:
  MOV {out_reg}, 1
.done_{out_reg}:
%end
