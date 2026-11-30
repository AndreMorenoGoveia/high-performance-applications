
read_lef /home/andre/opt/pdk/orfs/flow/platforms/nangate45/lef/NangateOpenCellLibrary.tech.lef
read_lef /home/andre/opt/pdk/orfs/flow/platforms/nangate45/lef/NangateOpenCellLibrary.macro.mod.lef
read_liberty /home/andre/opt/pdk/orfs/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib
read_verilog /home/andre/repos/high-performance-applications/article/hw/asic/build/scan_cpot_s32_g10_round_T4.0/netlist.v
link_design scan_lane
create_clock -name clk -period 4.0 [get_ports clk]
set io [expr {0.2 * 4.0}]
set_input_delay $io -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay $io -clock clk [all_outputs]
set_load 0.005 [all_outputs]
set_driving_cell -lib_cell BUF_X2 -pin Z [delete_from_list [all_inputs] [get_ports clk]]
source /home/andre/opt/pdk/orfs/flow/platforms/nangate45/setRC.tcl
initialize_floorplan -utilization 45 -aspect_ratio 1 -core_space 4 -site FreePDK45_38x28_10R_NP_162NW_34O
source /home/andre/opt/pdk/orfs/flow/platforms/nangate45/make_tracks.tcl
place_pins -hor_layers metal3 -ver_layers metal4
global_placement -density 0.65
estimate_parasitics -placement
repair_design
detailed_placement
clock_tree_synthesis -root_buf CLKBUF_X3 -buf_list CLKBUF_X3 -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -setup
detailed_placement
check_placement
set_routing_layers -signal metal2-metal10 -clock metal2-metal10
global_route -allow_congestion
estimate_parasitics -global_routing
set_power_activity -input_ports [get_ports {x_in[0]}] -activity 0.4780 -duty 0.4873
set_power_activity -input_ports [get_ports {x_in[1]}] -activity 0.2933 -duty 0.4268
set_power_activity -input_ports [get_ports {x_in[2]}] -activity 0.0860 -duty 0.0859
set_power_activity -input_ports [get_ports {x_in[3]}] -activity 0.0137 -duty 0.0088
set_power_activity -input_ports [get_ports {x_in[4]}] -activity 0.0137 -duty 0.0088
set_power_activity -input_ports [get_ports {x_in[5]}] -activity 0.0137 -duty 0.0088
set_power_activity -input_ports [get_ports {x_in[6]}] -activity 0.0137 -duty 0.0088
set_power_activity -input_ports [get_ports {x_in[7]}] -activity 0.0137 -duty 0.0088
set_power_activity -input_ports [get_ports {m_in}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {k_in[0]}] -activity 0.0020 -duty 0.9980
set_power_activity -input_ports [get_ports {k_in[1]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {k_in[2]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {k_in[3]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {j_in[0]}] -activity 0.4770 -duty 0.5088
set_power_activity -input_ports [get_ports {j_in[1]}] -activity 0.4457 -duty 0.5088
set_power_activity -input_ports [get_ports {j_in[2]}] -activity 0.2903 -duty 0.3789
set_power_activity -input_ports [get_ports {j_in[3]}] -activity 0.1515 -duty 0.7412
set_power_activity -input_ports [get_ports {a_q15_in[0]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[1]}] -activity 0.0020 -duty 0.9980
set_power_activity -input_ports [get_ports {a_q15_in[2]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[3]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[4]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[5]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[6]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[7]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[8]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[9]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[10]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[11]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[12]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[13]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[14]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {a_q15_in[15]}] -activity 0.0000 -duty 0.0000
set_power_activity -input_ports [get_ports {b_flat[0]}] -activity 0.4985 -duty 0.4873
set_power_activity -input_ports [get_ports {b_flat[1]}] -activity 0.4800 -duty 0.5420
set_power_activity -input_ports [get_ports {b_flat[2]}] -activity 0.4985 -duty 0.5312
set_power_activity -input_ports [get_ports {b_flat[3]}] -activity 0.4194 -duty 0.4463
set_power_activity -input_ports [get_ports {b_flat[4]}] -activity 0.3959 -duty 0.4141
set_power_activity -input_ports [get_ports {b_flat[5]}] -activity 0.3959 -duty 0.4141
set_power_activity -input_ports [get_ports {b_flat[6]}] -activity 0.3959 -duty 0.4141
set_power_activity -input_ports [get_ports {b_flat[7]}] -activity 0.3959 -duty 0.4141
set_power_activity -input_ports [get_ports {b_flat[8]}] -activity 0.5034 -duty 0.5225
set_power_activity -input_ports [get_ports {b_flat[9]}] -activity 0.4800 -duty 0.5049
set_power_activity -input_ports [get_ports {b_flat[10]}] -activity 0.4633 -duty 0.5244
set_power_activity -input_ports [get_ports {b_flat[11]}] -activity 0.4633 -duty 0.5146
set_power_activity -input_ports [get_ports {b_flat[12]}] -activity 0.4301 -duty 0.4658
set_power_activity -input_ports [get_ports {b_flat[13]}] -activity 0.4340 -duty 0.4512
set_power_activity -input_ports [get_ports {b_flat[14]}] -activity 0.4340 -duty 0.4512
set_power_activity -input_ports [get_ports {b_flat[15]}] -activity 0.4340 -duty 0.4512
set_power_activity -input_ports [get_ports {b_flat[16]}] -activity 0.5171 -duty 0.4902
set_power_activity -input_ports [get_ports {b_flat[17]}] -activity 0.4702 -duty 0.4941
set_power_activity -input_ports [get_ports {b_flat[18]}] -activity 0.4594 -duty 0.3027
set_power_activity -input_ports [get_ports {b_flat[19]}] -activity 0.2219 -duty 0.1328
set_power_activity -input_ports [get_ports {b_flat[20]}] -activity 0.0762 -duty 0.0381
set_power_activity -input_ports [get_ports {b_flat[21]}] -activity 0.0762 -duty 0.0381
set_power_activity -input_ports [get_ports {b_flat[22]}] -activity 0.0762 -duty 0.0381
set_power_activity -input_ports [get_ports {b_flat[23]}] -activity 0.0762 -duty 0.0381
set_power_activity -input_ports [get_ports {b_flat[24]}] -activity 0.5210 -duty 0.5264
set_power_activity -input_ports [get_ports {b_flat[25]}] -activity 0.4770 -duty 0.5176
set_power_activity -input_ports [get_ports {b_flat[26]}] -activity 0.4721 -duty 0.5410
set_power_activity -input_ports [get_ports {b_flat[27]}] -activity 0.4682 -duty 0.5234
set_power_activity -input_ports [get_ports {b_flat[28]}] -activity 0.4624 -duty 0.5146
set_power_activity -input_ports [get_ports {b_flat[29]}] -activity 0.4350 -duty 0.4941
set_power_activity -input_ports [get_ports {b_flat[30]}] -activity 0.4135 -duty 0.4746
set_power_activity -input_ports [get_ports {b_flat[31]}] -activity 0.4135 -duty 0.4746
set_power_activity -input_ports [get_ports {b_flat[32]}] -activity 0.4721 -duty 0.4941
set_power_activity -input_ports [get_ports {b_flat[33]}] -activity 0.5073 -duty 0.5371
set_power_activity -input_ports [get_ports {b_flat[34]}] -activity 0.4673 -duty 0.6182
set_power_activity -input_ports [get_ports {b_flat[35]}] -activity 0.4154 -duty 0.5938
set_power_activity -input_ports [get_ports {b_flat[36]}] -activity 0.4291 -duty 0.5635
set_power_activity -input_ports [get_ports {b_flat[37]}] -activity 0.4291 -duty 0.5625
set_power_activity -input_ports [get_ports {b_flat[38]}] -activity 0.4291 -duty 0.5625
set_power_activity -input_ports [get_ports {b_flat[39]}] -activity 0.4291 -duty 0.5625
set_power_activity -input_ports [get_ports {b_flat[40]}] -activity 0.5005 -duty 0.4756
set_power_activity -input_ports [get_ports {b_flat[41]}] -activity 0.4575 -duty 0.4287
set_power_activity -input_ports [get_ports {b_flat[42]}] -activity 0.4682 -duty 0.4297
set_power_activity -input_ports [get_ports {b_flat[43]}] -activity 0.4164 -duty 0.3438
set_power_activity -input_ports [get_ports {b_flat[44]}] -activity 0.3851 -duty 0.3125
set_power_activity -input_ports [get_ports {b_flat[45]}] -activity 0.3851 -duty 0.3125
set_power_activity -input_ports [get_ports {b_flat[46]}] -activity 0.3851 -duty 0.3125
set_power_activity -input_ports [get_ports {b_flat[47]}] -activity 0.3851 -duty 0.3125
set_power_activity -input_ports [get_ports {b_flat[48]}] -activity 0.4888 -duty 0.4590
set_power_activity -input_ports [get_ports {b_flat[49]}] -activity 0.5034 -duty 0.4980
set_power_activity -input_ports [get_ports {b_flat[50]}] -activity 0.4653 -duty 0.4980
set_power_activity -input_ports [get_ports {b_flat[51]}] -activity 0.4712 -duty 0.4424
set_power_activity -input_ports [get_ports {b_flat[52]}] -activity 0.4184 -duty 0.3906
set_power_activity -input_ports [get_ports {b_flat[53]}] -activity 0.4184 -duty 0.3887
set_power_activity -input_ports [get_ports {b_flat[54]}] -activity 0.4184 -duty 0.3887
set_power_activity -input_ports [get_ports {b_flat[55]}] -activity 0.4184 -duty 0.3887
set_power_activity -input_ports [get_ports {b_flat[56]}] -activity 0.4770 -duty 0.4902
set_power_activity -input_ports [get_ports {b_flat[57]}] -activity 0.5582 -duty 0.5254
set_power_activity -input_ports [get_ports {b_flat[58]}] -activity 0.4839 -duty 0.5459
set_power_activity -input_ports [get_ports {b_flat[59]}] -activity 0.4428 -duty 0.4814
set_power_activity -input_ports [get_ports {b_flat[60]}] -activity 0.4076 -duty 0.4453
set_power_activity -input_ports [get_ports {b_flat[61]}] -activity 0.3763 -duty 0.4082
set_power_activity -input_ports [get_ports {b_flat[62]}] -activity 0.3763 -duty 0.4082
set_power_activity -input_ports [get_ports {b_flat[63]}] -activity 0.3763 -duty 0.4082
set_power_activity -input_ports [get_ports {b_flat[64]}] -activity 0.4907 -duty 0.4717
set_power_activity -input_ports [get_ports {b_flat[65]}] -activity 0.5044 -duty 0.4717
set_power_activity -input_ports [get_ports {b_flat[66]}] -activity 0.4653 -duty 0.4619
set_power_activity -input_ports [get_ports {b_flat[67]}] -activity 0.4360 -duty 0.4062
set_power_activity -input_ports [get_ports {b_flat[68]}] -activity 0.3988 -duty 0.3555
set_power_activity -input_ports [get_ports {b_flat[69]}] -activity 0.3988 -duty 0.3555
set_power_activity -input_ports [get_ports {b_flat[70]}] -activity 0.3988 -duty 0.3555
set_power_activity -input_ports [get_ports {b_flat[71]}] -activity 0.3988 -duty 0.3555
set_power_activity -input_ports [get_ports {b_flat[72]}] -activity 0.5044 -duty 0.4834
set_power_activity -input_ports [get_ports {b_flat[73]}] -activity 0.5171 -duty 0.4941
set_power_activity -input_ports [get_ports {b_flat[74]}] -activity 0.4848 -duty 0.5156
set_power_activity -input_ports [get_ports {b_flat[75]}] -activity 0.4673 -duty 0.4961
set_power_activity -input_ports [get_ports {b_flat[76]}] -activity 0.4262 -duty 0.4355
set_power_activity -input_ports [get_ports {b_flat[77]}] -activity 0.4282 -duty 0.4287
set_power_activity -input_ports [get_ports {b_flat[78]}] -activity 0.4282 -duty 0.4287
set_power_activity -input_ports [get_ports {b_flat[79]}] -activity 0.4282 -duty 0.4287
set_power_activity -input_ports [get_ports {b_flat[80]}] -activity 0.4956 -duty 0.4961
set_power_activity -input_ports [get_ports {b_flat[81]}] -activity 0.5239 -duty 0.4893
set_power_activity -input_ports [get_ports {b_flat[82]}] -activity 0.4848 -duty 0.5322
set_power_activity -input_ports [get_ports {b_flat[83]}] -activity 0.4673 -duty 0.4404
set_power_activity -input_ports [get_ports {b_flat[84]}] -activity 0.4457 -duty 0.4053
set_power_activity -input_ports [get_ports {b_flat[85]}] -activity 0.4457 -duty 0.4053
set_power_activity -input_ports [get_ports {b_flat[86]}] -activity 0.4457 -duty 0.4053
set_power_activity -input_ports [get_ports {b_flat[87]}] -activity 0.4457 -duty 0.4053
set_power_activity -input_ports [get_ports {b_flat[88]}] -activity 0.5152 -duty 0.4951
set_power_activity -input_ports [get_ports {b_flat[89]}] -activity 0.4790 -duty 0.4814
set_power_activity -input_ports [get_ports {b_flat[90]}] -activity 0.4858 -duty 0.5273
set_power_activity -input_ports [get_ports {b_flat[91]}] -activity 0.5406 -duty 0.5391
set_power_activity -input_ports [get_ports {b_flat[92]}] -activity 0.5406 -duty 0.5381
set_power_activity -input_ports [get_ports {b_flat[93]}] -activity 0.5288 -duty 0.5088
set_power_activity -input_ports [get_ports {b_flat[94]}] -activity 0.5249 -duty 0.5049
set_power_activity -input_ports [get_ports {b_flat[95]}] -activity 0.5249 -duty 0.5049
set_power_activity -input_ports [get_ports {b_flat[96]}] -activity 0.5034 -duty 0.4600
set_power_activity -input_ports [get_ports {b_flat[97]}] -activity 0.5122 -duty 0.5029
set_power_activity -input_ports [get_ports {b_flat[98]}] -activity 0.5054 -duty 0.5381
set_power_activity -input_ports [get_ports {b_flat[99]}] -activity 0.4604 -duty 0.5068
set_power_activity -input_ports [get_ports {b_flat[100]}] -activity 0.4682 -duty 0.5117
set_power_activity -input_ports [get_ports {b_flat[101]}] -activity 0.4467 -duty 0.4893
set_power_activity -input_ports [get_ports {b_flat[102]}] -activity 0.4448 -duty 0.4854
set_power_activity -input_ports [get_ports {b_flat[103]}] -activity 0.4448 -duty 0.4854
set_power_activity -input_ports [get_ports {b_flat[104]}] -activity 0.4897 -duty 0.5049
set_power_activity -input_ports [get_ports {b_flat[105]}] -activity 0.4995 -duty 0.4688
set_power_activity -input_ports [get_ports {b_flat[106]}] -activity 0.5142 -duty 0.5410
set_power_activity -input_ports [get_ports {b_flat[107]}] -activity 0.4633 -duty 0.5029
set_power_activity -input_ports [get_ports {b_flat[108]}] -activity 0.4555 -duty 0.4951
set_power_activity -input_ports [get_ports {b_flat[109]}] -activity 0.4555 -duty 0.4951
set_power_activity -input_ports [get_ports {b_flat[110]}] -activity 0.4555 -duty 0.4951
set_power_activity -input_ports [get_ports {b_flat[111]}] -activity 0.4555 -duty 0.4951
set_power_activity -input_ports [get_ports {b_flat[112]}] -activity 0.4966 -duty 0.5146
set_power_activity -input_ports [get_ports {b_flat[113]}] -activity 0.4291 -duty 0.4824
set_power_activity -input_ports [get_ports {b_flat[114]}] -activity 0.4936 -duty 0.4668
set_power_activity -input_ports [get_ports {b_flat[115]}] -activity 0.4370 -duty 0.3740
set_power_activity -input_ports [get_ports {b_flat[116]}] -activity 0.4330 -duty 0.3701
set_power_activity -input_ports [get_ports {b_flat[117]}] -activity 0.4096 -duty 0.3574
set_power_activity -input_ports [get_ports {b_flat[118]}] -activity 0.4096 -duty 0.3564
set_power_activity -input_ports [get_ports {b_flat[119]}] -activity 0.4096 -duty 0.3564
set_power_activity -input_ports [get_ports {b_flat[120]}] -activity 0.4976 -duty 0.5273
set_power_activity -input_ports [get_ports {b_flat[121]}] -activity 0.4731 -duty 0.4941
set_power_activity -input_ports [get_ports {b_flat[122]}] -activity 0.5357 -duty 0.5869
set_power_activity -input_ports [get_ports {b_flat[123]}] -activity 0.4614 -duty 0.5039
set_power_activity -input_ports [get_ports {b_flat[124]}] -activity 0.4633 -duty 0.4932
set_power_activity -input_ports [get_ports {b_flat[125]}] -activity 0.4614 -duty 0.4873
set_power_activity -input_ports [get_ports {b_flat[126]}] -activity 0.4614 -duty 0.4873
set_power_activity -input_ports [get_ports {b_flat[127]}] -activity 0.4614 -duty 0.4873
set_power_activity -input_ports [get_ports {c_flat[0]}] -activity 0.5073 -duty 0.5195
set_power_activity -input_ports [get_ports {c_flat[1]}] -activity 0.4790 -duty 0.4824
set_power_activity -input_ports [get_ports {c_flat[2]}] -activity 0.5064 -duty 0.5723
set_power_activity -input_ports [get_ports {c_flat[3]}] -activity 0.4692 -duty 0.5342
set_power_activity -input_ports [get_ports {c_flat[4]}] -activity 0.4125 -duty 0.4727
set_power_activity -input_ports [get_ports {c_flat[5]}] -activity 0.3910 -duty 0.4424
set_power_activity -input_ports [get_ports {c_flat[6]}] -activity 0.3910 -duty 0.4414
set_power_activity -input_ports [get_ports {c_flat[7]}] -activity 0.3910 -duty 0.4414
set_power_activity -input_ports [get_ports {c_flat[8]}] -activity 0.4956 -duty 0.4980
set_power_activity -input_ports [get_ports {c_flat[9]}] -activity 0.5093 -duty 0.4980
set_power_activity -input_ports [get_ports {c_flat[10]}] -activity 0.4839 -duty 0.5537
set_power_activity -input_ports [get_ports {c_flat[11]}] -activity 0.4878 -duty 0.5938
set_power_activity -input_ports [get_ports {c_flat[12]}] -activity 0.4565 -duty 0.6074
set_power_activity -input_ports [get_ports {c_flat[13]}] -activity 0.4800 -duty 0.5498
set_power_activity -input_ports [get_ports {c_flat[14]}] -activity 0.4800 -duty 0.5498
set_power_activity -input_ports [get_ports {c_flat[15]}] -activity 0.4800 -duty 0.5498
set_power_activity -input_ports [get_ports {c_flat[16]}] -activity 0.5239 -duty 0.4893
set_power_activity -input_ports [get_ports {c_flat[17]}] -activity 0.4976 -duty 0.5146
set_power_activity -input_ports [get_ports {c_flat[18]}] -activity 0.5152 -duty 0.5078
set_power_activity -input_ports [get_ports {c_flat[19]}] -activity 0.5083 -duty 0.5537
set_power_activity -input_ports [get_ports {c_flat[20]}] -activity 0.3627 -duty 0.2646
set_power_activity -input_ports [get_ports {c_flat[21]}] -activity 0.0078 -duty 0.0039
set_power_activity -input_ports [get_ports {c_flat[22]}] -activity 0.0039 -duty 0.0020
set_power_activity -input_ports [get_ports {c_flat[23]}] -activity 0.0039 -duty 0.0020
set_power_activity -input_ports [get_ports {c_flat[24]}] -activity 0.4946 -duty 0.4834
set_power_activity -input_ports [get_ports {c_flat[25]}] -activity 0.5474 -duty 0.4941
set_power_activity -input_ports [get_ports {c_flat[26]}] -activity 0.4858 -duty 0.5645
set_power_activity -input_ports [get_ports {c_flat[27]}] -activity 0.4624 -duty 0.6221
set_power_activity -input_ports [get_ports {c_flat[28]}] -activity 0.4565 -duty 0.6172
set_power_activity -input_ports [get_ports {c_flat[29]}] -activity 0.4565 -duty 0.5908
set_power_activity -input_ports [get_ports {c_flat[30]}] -activity 0.4291 -duty 0.5703
set_power_activity -input_ports [get_ports {c_flat[31]}] -activity 0.4291 -duty 0.5703
set_power_activity -input_ports [get_ports {c_flat[32]}] -activity 0.4780 -duty 0.4902
set_power_activity -input_ports [get_ports {c_flat[33]}] -activity 0.4839 -duty 0.5010
set_power_activity -input_ports [get_ports {c_flat[34]}] -activity 0.4731 -duty 0.5098
set_power_activity -input_ports [get_ports {c_flat[35]}] -activity 0.4526 -duty 0.6650
set_power_activity -input_ports [get_ports {c_flat[36]}] -activity 0.4194 -duty 0.6406
set_power_activity -input_ports [get_ports {c_flat[37]}] -activity 0.4311 -duty 0.6162
set_power_activity -input_ports [get_ports {c_flat[38]}] -activity 0.4311 -duty 0.6162
set_power_activity -input_ports [get_ports {c_flat[39]}] -activity 0.4311 -duty 0.6162
set_power_activity -input_ports [get_ports {c_flat[40]}] -activity 0.5015 -duty 0.4785
set_power_activity -input_ports [get_ports {c_flat[41]}] -activity 0.5005 -duty 0.5049
set_power_activity -input_ports [get_ports {c_flat[42]}] -activity 0.4985 -duty 0.4473
set_power_activity -input_ports [get_ports {c_flat[43]}] -activity 0.4868 -duty 0.4717
set_power_activity -input_ports [get_ports {c_flat[44]}] -activity 0.4536 -duty 0.4141
set_power_activity -input_ports [get_ports {c_flat[45]}] -activity 0.4282 -duty 0.3955
set_power_activity -input_ports [get_ports {c_flat[46]}] -activity 0.4282 -duty 0.3955
set_power_activity -input_ports [get_ports {c_flat[47]}] -activity 0.4282 -duty 0.3955
set_power_activity -input_ports [get_ports {c_flat[48]}] -activity 0.4848 -duty 0.4922
set_power_activity -input_ports [get_ports {c_flat[49]}] -activity 0.5054 -duty 0.4844
set_power_activity -input_ports [get_ports {c_flat[50]}] -activity 0.5024 -duty 0.5195
set_power_activity -input_ports [get_ports {c_flat[51]}] -activity 0.4888 -duty 0.5244
set_power_activity -input_ports [get_ports {c_flat[52]}] -activity 0.5024 -duty 0.5078
set_power_activity -input_ports [get_ports {c_flat[53]}] -activity 0.4633 -duty 0.4658
set_power_activity -input_ports [get_ports {c_flat[54]}] -activity 0.4614 -duty 0.4648
set_power_activity -input_ports [get_ports {c_flat[55]}] -activity 0.4614 -duty 0.4648
set_power_activity -input_ports [get_ports {c_flat[56]}] -activity 0.4741 -duty 0.4736
set_power_activity -input_ports [get_ports {c_flat[57]}] -activity 0.5122 -duty 0.4824
set_power_activity -input_ports [get_ports {c_flat[58]}] -activity 0.5064 -duty 0.5264
set_power_activity -input_ports [get_ports {c_flat[59]}] -activity 0.4721 -duty 0.5615
set_power_activity -input_ports [get_ports {c_flat[60]}] -activity 0.4233 -duty 0.4951
set_power_activity -input_ports [get_ports {c_flat[61]}] -activity 0.4057 -duty 0.4619
set_power_activity -input_ports [get_ports {c_flat[62]}] -activity 0.3822 -duty 0.4277
set_power_activity -input_ports [get_ports {c_flat[63]}] -activity 0.3822 -duty 0.4277
set_power_activity -input_ports [get_ports {c_flat[64]}] -activity 0.4917 -duty 0.5039
set_power_activity -input_ports [get_ports {c_flat[65]}] -activity 0.5122 -duty 0.4688
set_power_activity -input_ports [get_ports {c_flat[66]}] -activity 0.4956 -duty 0.5127
set_power_activity -input_ports [get_ports {c_flat[67]}] -activity 0.4770 -duty 0.4873
set_power_activity -input_ports [get_ports {c_flat[68]}] -activity 0.4653 -duty 0.4902
set_power_activity -input_ports [get_ports {c_flat[69]}] -activity 0.4555 -duty 0.4434
set_power_activity -input_ports [get_ports {c_flat[70]}] -activity 0.4536 -duty 0.4424
set_power_activity -input_ports [get_ports {c_flat[71]}] -activity 0.4536 -duty 0.4424
set_power_activity -input_ports [get_ports {c_flat[72]}] -activity 0.5073 -duty 0.5244
set_power_activity -input_ports [get_ports {c_flat[73]}] -activity 0.5005 -duty 0.4844
set_power_activity -input_ports [get_ports {c_flat[74]}] -activity 0.4995 -duty 0.5283
set_power_activity -input_ports [get_ports {c_flat[75]}] -activity 0.4223 -duty 0.5967
set_power_activity -input_ports [get_ports {c_flat[76]}] -activity 0.4233 -duty 0.5869
set_power_activity -input_ports [get_ports {c_flat[77]}] -activity 0.4057 -duty 0.5332
set_power_activity -input_ports [get_ports {c_flat[78]}] -activity 0.4057 -duty 0.5322
set_power_activity -input_ports [get_ports {c_flat[79]}] -activity 0.4057 -duty 0.5322
set_power_activity -input_ports [get_ports {c_flat[80]}] -activity 0.5064 -duty 0.5117
set_power_activity -input_ports [get_ports {c_flat[81]}] -activity 0.5288 -duty 0.4805
set_power_activity -input_ports [get_ports {c_flat[82]}] -activity 0.5161 -duty 0.5078
set_power_activity -input_ports [get_ports {c_flat[83]}] -activity 0.4878 -duty 0.5283
set_power_activity -input_ports [get_ports {c_flat[84]}] -activity 0.4585 -duty 0.4219
set_power_activity -input_ports [get_ports {c_flat[85]}] -activity 0.4448 -duty 0.3984
set_power_activity -input_ports [get_ports {c_flat[86]}] -activity 0.4448 -duty 0.3984
set_power_activity -input_ports [get_ports {c_flat[87]}] -activity 0.4448 -duty 0.3984
set_power_activity -input_ports [get_ports {c_flat[88]}] -activity 0.5034 -duty 0.5068
set_power_activity -input_ports [get_ports {c_flat[89]}] -activity 0.5239 -duty 0.4736
set_power_activity -input_ports [get_ports {c_flat[90]}] -activity 0.4936 -duty 0.4580
set_power_activity -input_ports [get_ports {c_flat[91]}] -activity 0.4702 -duty 0.5332
set_power_activity -input_ports [get_ports {c_flat[92]}] -activity 0.5132 -duty 0.5537
set_power_activity -input_ports [get_ports {c_flat[93]}] -activity 0.5249 -duty 0.5381
set_power_activity -input_ports [get_ports {c_flat[94]}] -activity 0.5034 -duty 0.5186
set_power_activity -input_ports [get_ports {c_flat[95]}] -activity 0.5034 -duty 0.5186
set_power_activity -input_ports [get_ports {c_flat[96]}] -activity 0.5132 -duty 0.4795
set_power_activity -input_ports [get_ports {c_flat[97]}] -activity 0.4976 -duty 0.4922
set_power_activity -input_ports [get_ports {c_flat[98]}] -activity 0.5073 -duty 0.5312
set_power_activity -input_ports [get_ports {c_flat[99]}] -activity 0.4663 -duty 0.5859
set_power_activity -input_ports [get_ports {c_flat[100]}] -activity 0.4585 -duty 0.5928
set_power_activity -input_ports [get_ports {c_flat[101]}] -activity 0.4448 -duty 0.5693
set_power_activity -input_ports [get_ports {c_flat[102]}] -activity 0.4409 -duty 0.5625
set_power_activity -input_ports [get_ports {c_flat[103]}] -activity 0.4409 -duty 0.5625
set_power_activity -input_ports [get_ports {c_flat[104]}] -activity 0.4976 -duty 0.5107
set_power_activity -input_ports [get_ports {c_flat[105]}] -activity 0.4770 -duty 0.4824
set_power_activity -input_ports [get_ports {c_flat[106]}] -activity 0.4829 -duty 0.5088
set_power_activity -input_ports [get_ports {c_flat[107]}] -activity 0.3656 -duty 0.7246
set_power_activity -input_ports [get_ports {c_flat[108]}] -activity 0.0254 -duty 0.9844
set_power_activity -input_ports [get_ports {c_flat[109]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {c_flat[110]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {c_flat[111]}] -activity 0.0000 -duty 1.0000
set_power_activity -input_ports [get_ports {c_flat[112]}] -activity 0.4819 -duty 0.5010
set_power_activity -input_ports [get_ports {c_flat[113]}] -activity 0.5024 -duty 0.4824
set_power_activity -input_ports [get_ports {c_flat[114]}] -activity 0.4976 -duty 0.4766
set_power_activity -input_ports [get_ports {c_flat[115]}] -activity 0.4956 -duty 0.4658
set_power_activity -input_ports [get_ports {c_flat[116]}] -activity 0.4604 -duty 0.4170
set_power_activity -input_ports [get_ports {c_flat[117]}] -activity 0.4643 -duty 0.4170
set_power_activity -input_ports [get_ports {c_flat[118]}] -activity 0.4448 -duty 0.4062
set_power_activity -input_ports [get_ports {c_flat[119]}] -activity 0.4448 -duty 0.4062
set_power_activity -input_ports [get_ports {c_flat[120]}] -activity 0.4809 -duty 0.5381
set_power_activity -input_ports [get_ports {c_flat[121]}] -activity 0.4976 -duty 0.5176
set_power_activity -input_ports [get_ports {c_flat[122]}] -activity 0.4956 -duty 0.4941
set_power_activity -input_ports [get_ports {c_flat[123]}] -activity 0.4956 -duty 0.6025
set_power_activity -input_ports [get_ports {c_flat[124]}] -activity 0.4252 -duty 0.5791
set_power_activity -input_ports [get_ports {c_flat[125]}] -activity 0.4272 -duty 0.5693
set_power_activity -input_ports [get_ports {c_flat[126]}] -activity 0.4291 -duty 0.5654
set_power_activity -input_ports [get_ports {c_flat[127]}] -activity 0.4291 -duty 0.5654
set_power_activity -input_ports [get_ports valid_in] -activity 0 -duty 1
set_power_activity -input_ports [get_ports clear] -activity 0 -duty 0
set_power_activity -input_ports [get_ports rst_n] -activity 0 -duty 1
puts "RES wns [sta::worst_slack -max]"
puts "RES tns [sta::total_negative_slack -max]"
report_checks -path_delay max -to [all_registers -data_pins] -fields {slew cap} -digits 3
report_design_area
report_power
exit
