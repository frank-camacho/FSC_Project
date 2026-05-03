%macro EDGE pos_reg, prev_reg, x
  ; pos_reg = 1 si flanco ascendente (x>0 & prev==0)
  MOV {pos_reg}, 0
  JGT .chkpos_{pos_reg}, {x}, 0
  JMP .edge_end_{pos_reg}
.chkpos_{pos_reg}:
  JEQ .raise_{pos_reg}, {prev_reg}, 0
  JMP .edge_end_{pos_reg}
.raise_{pos_reg}:
  MOV {pos_reg}, 1
.edge_end_{pos_reg}:
  MOV {prev_reg}, {x}
%end
