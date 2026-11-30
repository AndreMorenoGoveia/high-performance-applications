`timescale 1ns / 1ps
module tb_bench;
    parameter DECAY = 0, REPS = 3;
    reg clk = 0;
    always #10 clk = ~clk;
    scan_bench #(.DECAY(DECAY), .TOKF("scan_tok.hex"), .YF("scan_y.hex")) b (.CLOCK_50(clk));
    initial begin
        #200 b.u_issp.s = {32'd`REPS, 1'b1};
        wait (b.done);
        #100 $display("RESULT done=%0d outs=%0d mism=%0d cycles=%0d", b.done, b.outs, b.mism, b.cycles);
        $finish;
    end
    initial begin #20000000 $display("RESULT timeout"); $finish; end
endmodule
