// One unsigned partial-sum update. The caller supplies zero on first use.
// Operands are aligned; the GPU performs the final modular correction.
module lane(input clk, input [31:0] partial, input [31:0] word,
            output reg [31:0] result);
  always @(posedge clk) result <= partial + word;
endmodule
