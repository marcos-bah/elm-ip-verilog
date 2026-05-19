`timescale 1ns/1ps

module tb_elm_ip;
    localparam integer INPUTS = 2;
    localparam integer HIDDEN = 3;
    localparam integer OUTPUTS = 1;
    localparam integer DATA_WIDTH = 16;
    localparam integer FRAC_BITS = 8;

    localparam [15:0] ADDR_CONTROL = 16'h0000;
    localparam [15:0] ADDR_STATUS  = 16'h0001;
    localparam [15:0] BASE_INPUT   = 16'h0100;
    localparam [15:0] BASE_WIN     = 16'h1000;
    localparam [15:0] BASE_HBIAS   = 16'h2000;
    localparam [15:0] BASE_BETA    = 16'h3000;
    localparam [15:0] BASE_OUTPUT  = 16'h4000;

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
        $dumpfile("tb_elm_ip.vcd");
        $dumpvars(0, tb_elm_ip);

        rst_n = 1'b0;
        bus_we = 1'b0;
        bus_addr = 16'h0000;
        bus_wdata = 32'h0000_0000;
        cycles = 0;

        repeat (4) @(negedge clk);
        rst_n = 1'b1;

        // Entradas Q8.8: x = [1.0, 2.0]
        bus_write(BASE_INPUT + 0, 32'sd256);
        bus_write(BASE_INPUT + 1, 32'sd512);

        // Pesos da camada oculta, ordem [h0_i0, h0_i1, h1_i0, h1_i1, ...]
        // h0 = relu(1*x0 + 0*x1 + 0) = 1.0
        // h1 = relu(0*x0 + 1*x1 + 0) = 2.0
        // h2 = relu(-1*x0 + 1*x1 + 0.5) = 1.5
        bus_write(BASE_WIN + 0,  32'sd256);
        bus_write(BASE_WIN + 1,  32'sd0);
        bus_write(BASE_WIN + 2,  32'sd0);
        bus_write(BASE_WIN + 3,  32'sd256);
        bus_write(BASE_WIN + 4, -32'sd256);
        bus_write(BASE_WIN + 5,  32'sd256);

        bus_write(BASE_HBIAS + 0, 32'sd0);
        bus_write(BASE_HBIAS + 1, 32'sd0);
        bus_write(BASE_HBIAS + 2, 32'sd128);

        // Saida: 0.5*h0 - 0.25*h1 + 1.0*h2 = 1.5
        bus_write(BASE_BETA + 0,  32'sd128);
        bus_write(BASE_BETA + 1, -32'sd64);
        bus_write(BASE_BETA + 2,  32'sd256);

        bus_write(ADDR_CONTROL, 32'h0000_0001);

        while (!done && cycles < 100) begin
            cycles = cycles + 1;
            @(negedge clk);
        end

        if (!done) begin
            $display("FAIL: timeout aguardando done");
            $finish;
        end

        bus_read(BASE_OUTPUT, output_q);
        $display("ELM output Q8.8 = %0d", output_q);

        if (output_q !== 32'sd384) begin
            $display("FAIL: esperado 384 (1.5 em Q8.8), obtido %0d", output_q);
            $finish;
        end

        $display("PASS: inferencia ELM validada");
        $finish;
    end
endmodule
