// Behavioural stand-ins for the Intel primitives, simulation only.
`timescale 1ns / 1ps
module altera_pll #(parameter fractional_vco_multiplier = "", reference_clock_frequency = "", operation_mode = "",
    number_of_clocks = 1, output_clock_frequency0 = "", phase_shift0 = "", duty_cycle0 = 50, pll_type = "", pll_subtype = "")
    (input refclk, input rst, output outclk, output reg locked, output fboutclk, input fbclk);
    assign outclk = refclk;
    initial begin locked = 0; #50 locked = 1; end
endmodule
module altsource_probe #(parameter sld_auto_instance_index = "", sld_instance_index = 0, instance_id = "",
    probe_width = 1, source_width = 1, source_initial_value = "", enable_metastability = "")
    (input [probe_width-1:0] probe, output [source_width-1:0] source, input source_clk, input source_ena);
    reg [source_width-1:0] s = 0;
    assign source = s;
endmodule
