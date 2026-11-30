// On-board at-speed test of scan_lane for the DE0-CV (Cyclone V E 5CEBA4F23C7).
// Only pin: CLOCK_50. A PLL makes the test clock; control and results go over JTAG
// through In-System Sources and Probes (read by sw/board_bench.py with quartus_stp).
//
//   source = {reps[31:0], start}          probe = {locked, done, mism[31:0], outs[31:0], cycles[47:0]}
//
// One run streams REPS back-to-back sequences of T tokens from on-chip ROM (state cleared
// before each sequence, one bubble cycle), compares every y_t with the golden-model value
// stored in ROM, and counts clock cycles from the first token in to the last output.
`timescale 1ns / 1ps

module scan_bench #(
    parameter integer DECAY   = 0,                 // 0 = CPoT, 1 = Q1.15 multiplier baseline
    parameter integer T       = 1024,
    parameter integer AW      = 10,                // log2(T)
    parameter         PLL_OUT = "60.000000 MHz",
    parameter         TOKF    = "scan_tok.hex",
    parameter         YF      = "scan_y.hex"
) (
    input wire CLOCK_50
);
    localparam integer N  = 16;
    localparam integer YW = 24;
    localparam integer TW = 8 + 16*N + 1 + 4 + 4 + 16;   // same token word as hw/tb/tb_scan.v

    // ---------------- clock ----------------
    wire clk, locked;
    altera_pll #(
        .fractional_vco_multiplier("false"), .reference_clock_frequency("50.0 MHz"),
        .operation_mode("direct"), .number_of_clocks(1),
        .output_clock_frequency0(PLL_OUT), .phase_shift0("0 ps"), .duty_cycle0(50),
        .pll_type("General"), .pll_subtype("General")
    ) u_pll (.refclk(CLOCK_50), .rst(1'b0), .outclk(clk), .locked(locked), .fboutclk(), .fbclk(1'b0));
    wire rst_n = locked;

    // ---------------- JTAG control / readout ----------------
    wire [32:0]  src;
    reg  [127:0] probe;
    altsource_probe #(
        .sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("SCAN"),
        .probe_width(128), .source_width(33), .source_initial_value("0"), .enable_metastability("YES")
    ) u_issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));

    reg [2:0]  start_sync;
    reg [31:0] reps;
    always @(posedge clk) begin start_sync <= {start_sync[1:0], src[0]}; reps <= src[32:1]; end
    wire start_rise = start_sync[1] & ~start_sync[2];

    // ---------------- stimulus and expected outputs (on-chip ROM) ----------------
    reg [TW-1:0] tok_mem [0:T-1];
    reg [YW-1:0] y_mem   [0:T-1];
    initial begin $readmemh(TOKF, tok_mem); $readmemh(YF, y_mem); end

    // ---------------- sequencer ----------------
    localparam S_IDLE = 2'd0, S_CLR = 2'd1, S_FEED = 2'd2, S_WAIT = 2'd3;
    reg [1:0]    st;
    reg [AW-1:0] addr;
    reg [31:0]   rep;
    reg          feed, clr;               // registered together with tok_q, so they are aligned
    reg [TW-1:0] tok_q;
    wire         vin = feed, clear = clr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin st <= S_IDLE; addr <= 0; rep <= 0; feed <= 0; clr <= 0; end
        else begin
            feed <= 0; clr <= 0;
            case (st)
                S_IDLE: if (start_rise && reps != 0) begin st <= S_CLR; rep <= 0; end
                S_CLR:  begin clr <= 1; addr <= 0; st <= S_FEED; end
                S_FEED: begin
                    feed <= 1; addr <= addr + 1'b1;
                    if (addr == T - 1) begin
                        rep <= rep + 1;
                        st  <= (rep + 1 == reps) ? S_WAIT : S_CLR;
                    end
                end
                S_WAIT: if (done) st <= S_IDLE;
            endcase
        end
    end
    always @(posedge clk) tok_q <= tok_mem[addr];

    // ---------------- device under test ----------------
    wire          vout;
    wire [YW-1:0] y;
    scan_lane #(.N(N), .STATE_W(32), .GUARD(10), .ROUND(1), .DECAY(DECAY), .Y_W(YW)) dut (
        .clk(clk), .rst_n(rst_n), .clear(clear), .valid_in(vin),
        .x_in(tok_q[TW-1 -: 8]), .b_flat(tok_q[TW-9 -: 8*N]), .c_flat(tok_q[TW-9-8*N -: 8*N]),
        .m_in(tok_q[24]), .k_in(tok_q[23:20]), .j_in(tok_q[19:16]), .a_q15_in(tok_q[15:0]),
        .valid_out(vout), .y_out(y));

    // ---------------- checker and counters ----------------
    reg [AW-1:0] oidx;
    reg          vd;
    reg [YW-1:0] yd, exp_q;
    reg [31:0]   outs, mism;
    reg [47:0]   cycles;
    reg          busy, done;
    always @(posedge clk) begin exp_q <= y_mem[oidx]; yd <= y; end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin oidx <= 0; vd <= 0; outs <= 0; mism <= 0; cycles <= 0; busy <= 0; done <= 0; end
        else begin
            vd <= vout;
            if (vout) oidx <= oidx + 1'b1;                    // T is a power of two: wraps per sequence
            if (start_rise && st == S_IDLE) begin
                outs <= 0; mism <= 0; cycles <= 0; busy <= 1; done <= 0; oidx <= 0;
            end else begin
                if (busy && (vin || cycles != 0)) cycles <= cycles + 1'b1;   // first token in -> last output
                if (vd) begin
                    outs <= outs + 1'b1;
                    if (yd != exp_q) mism <= mism + 1'b1;
                    if (outs + 1 == reps * T) begin busy <= 0; done <= 1; end
                end
            end
        end
    end
    always @(posedge clk) probe <= {14'd0, locked, done, mism, outs, cycles};
endmodule
