`timescale 1ns/1ps

module tb_elm_ip_reference;
    localparam integer INPUTS = 2;
    localparam integer HIDDEN = 8;
    localparam integer OUTPUTS = 1;
    localparam integer DATA_WIDTH = 16;
    localparam integer FRAC_BITS = 8;

    localparam [15:0] BASE_OUTPUT = 16'h4000;

    `include "expected_sample0.vh"

    reg clk;
    reg rst_n;
    reg bus_we;
    reg [15:0] bus_addr;
    reg [31:0] bus_wdata;
    wire [31:0] bus_rdata;
    wire busy;
    wire done;

    integer cycles;
    reg signed [31:0] output_q;

    elm_ip #(
        .INPUTS(INPUTS),
        .HIDDEN(HIDDEN),
        .OUTPUTS(OUTPUTS),
        .DATA_WIDTH(DATA_WIDTH),
        .FRAC_BITS(FRAC_BITS),
        .ACC_WIDTH(48),
        .ACTIVATION(1)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .bus_we(bus_we),
        .bus_addr(bus_addr),
        .bus_wdata(bus_wdata),
        .bus_rdata(bus_rdata),
        .busy(busy),
        .done(done)
    );

    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    task bus_write;
        input [15:0] addr;
        input signed [31:0] data;
        begin
            @(negedge clk);
            bus_addr = addr;
            bus_wdata = data;
            bus_we = 1'b1;
            @(negedge clk);
            bus_we = 1'b0;
            bus_addr = 16'h0000;
            bus_wdata = 32'h0000_0000;
        end
    endtask

    task bus_read;
        input [15:0] addr;
        output [31:0] data;
        begin
            @(negedge clk);
            bus_addr = addr;
            bus_we = 1'b0;
            #1;
            data = bus_rdata;
        end
    endtask

    initial begin
        $dumpfile("tb_elm_ip_reference.vcd");
        $dumpvars(0, tb_elm_ip_reference);

        rst_n = 1'b0;
        bus_we = 1'b0;
        bus_addr = 16'h0000;
        bus_wdata = 32'h0000_0000;
        cycles = 0;

        repeat (4) @(negedge clk);
        rst_n = 1'b1;

        // Escritas geradas pelo modelo Python de referencia.
        `include "register_writes_sample0.vh"

        while (!done && cycles < 200) begin
            cycles = cycles + 1;
            @(negedge clk);
        end

        if (!done) begin
            $display("FAIL: timeout aguardando done");
            $finish;
        end

        bus_read(BASE_OUTPUT, output_q);
        $display("ELM reference output Q8.8 = %0d", output_q);

        if (output_q !== EXPECTED_OUTPUT_0) begin
            $display("FAIL: esperado %0d, obtido %0d", EXPECTED_OUTPUT_0, output_q);
            $finish;
        end

        $display("PASS: modelo Python quantizado validado contra RTL");
        $finish;
    end
endmodule
