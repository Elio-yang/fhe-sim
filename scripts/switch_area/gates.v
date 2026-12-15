// Map the generic adder logic to minimum-drive gates, without timing optimization.
module \$_AND_ (input A,B, output Y);
  AND2_X1 _TECHMAP_REPLACE_ (.A1(A),.A2(B),.ZN(Y));
endmodule
module \$_OR_ (input A,B, output Y);
  OR2_X1 _TECHMAP_REPLACE_ (.A1(A),.A2(B),.ZN(Y));
endmodule
module \$_XOR_ (input A,B, output Y);
  XOR2_X1 _TECHMAP_REPLACE_ (.A(A),.B(B),.Z(Y));
endmodule
