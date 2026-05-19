`timescale 1ns/1ps

module elm_ip #(
    parameter integer INPUTS = 2,
    parameter integer HIDDEN = 3,
    parameter integer OUTPUTS = 1,
    parameter integer DATA_WIDTH = 16,
    parameter integer FRAC_BITS = 8,
    parameter integer ACC_WIDTH = 48,
    parameter integer ACTIVATION = 1
) (
    input wire clk,
    input wire rst_n,

    input wire bus_we,
    input wire [15:0] bus_addr,
    input wire [31:0] bus_wdata,
    output reg [31:0] bus_rdata,

    output reg busy,
    output reg done
);

    localparam [15:0] ADDR_CONTROL = 16'h0000;
    localparam [15:0] ADDR_STATUS  = 16'h0001;
    localparam [15:0] BASE_INPUT   = 16'h0100;
    localparam [15:0] BASE_WIN     = 16'h1000;
    localparam [15:0] BASE_HBIAS   = 16'h2000;
    localparam [15:0] BASE_BETA    = 16'h3000;
    localparam [15:0] BASE_OUTPUT  = 16'h4000;

    localparam integer WIN_SIZE = INPUTS * HIDDEN;
    localparam integer BETA_SIZE = HIDDEN * OUTPUTS;

    localparam [2:0] ST_IDLE    = 3'd0;
    localparam [2:0] ST_H_INIT  = 3'd1;
    localparam [2:0] ST_H_MAC   = 3'd2;
    localparam [2:0] ST_H_ACT   = 3'd3;
    localparam [2:0] ST_O_INIT  = 3'd4;
    localparam [2:0] ST_O_MAC   = 3'd5;
    localparam [2:0] ST_O_STORE = 3'd6;
    localparam [2:0] ST_DONE    = 3'd7;

    reg [2:0] state;
    reg [15:0] input_idx;
    reg [15:0] hidden_idx;
    reg [15:0] output_idx;
    reg signed [ACC_WIDTH-1:0] acc;

    reg signed [DATA_WIDTH-1:0] input_mem [0:INPUTS-1];
    reg signed [DATA_WIDTH-1:0] input_weight_mem [0:WIN_SIZE-1];
    reg signed [DATA_WIDTH-1:0] hidden_bias_mem [0:HIDDEN-1];
    reg signed [DATA_WIDTH-1:0] hidden_mem [0:HIDDEN-1];
    reg signed [DATA_WIDTH-1:0] output_weight_mem [0:BETA_SIZE-1];
    reg signed [DATA_WIDTH-1:0] output_mem [0:OUTPUTS-1];

    wire start_cmd;
    assign start_cmd = bus_we && (bus_addr == ADDR_CONTROL) && bus_wdata[0];

    function signed [ACC_WIDTH-1:0] to_acc;
        input signed [DATA_WIDTH-1:0] value;
        begin
            to_acc = value;
        end
    endfunction

    function signed [ACC_WIDTH-1:0] fxp_mul;
        input signed [DATA_WIDTH-1:0] a;
        input signed [DATA_WIDTH-1:0] b;
        reg signed [(2*DATA_WIDTH)-1:0] product;
        begin
            product = a * b;
            fxp_mul = product >>> FRAC_BITS;
        end
    endfunction

    function signed [DATA_WIDTH-1:0] saturate_acc;
        input signed [ACC_WIDTH-1:0] value;
        reg signed [ACC_WIDTH-1:0] max_value;
        reg signed [ACC_WIDTH-1:0] min_value;
        begin
            max_value = ({{(ACC_WIDTH-1){1'b0}}, 1'b1} <<< (DATA_WIDTH - 1)) - 1;
            min_value = -({{(ACC_WIDTH-1){1'b0}}, 1'b1} <<< (DATA_WIDTH - 1));

            if (value > max_value) begin
                saturate_acc = {1'b0, {(DATA_WIDTH-1){1'b1}}};
            end else if (value < min_value) begin
                saturate_acc = {1'b1, {(DATA_WIDTH-1){1'b0}}};
            end else begin
                saturate_acc = value[DATA_WIDTH-1:0];
            end
        end
    endfunction

    function signed [DATA_WIDTH-1:0] activate_hidden;
        input signed [ACC_WIDTH-1:0] value;
        reg signed [ACC_WIDTH-1:0] hard_sigmoid;
        reg signed [ACC_WIDTH-1:0] one_q;
        reg signed [ACC_WIDTH-1:0] half_q;
        begin
            one_q = {{(ACC_WIDTH-1){1'b0}}, 1'b1} <<< FRAC_BITS;
            half_q = {{(ACC_WIDTH-1){1'b0}}, 1'b1} <<< (FRAC_BITS - 1);
            case (ACTIVATION)
                0: activate_hidden = saturate_acc(value);
                1: begin
                    if (value < 0) begin
                        activate_hidden = {DATA_WIDTH{1'b0}};
                    end else begin
                        activate_hidden = saturate_acc(value);
                    end
                end
                2: begin
                    hard_sigmoid = (value >>> 2) + half_q;
                    if (hard_sigmoid < 0) begin
                        activate_hidden = {DATA_WIDTH{1'b0}};
                    end else if (hard_sigmoid > one_q) begin
                        activate_hidden = one_q[DATA_WIDTH-1:0];
                    end else begin
                        activate_hidden = saturate_acc(hard_sigmoid);
                    end
                end
                default: activate_hidden = saturate_acc(value);
            endcase
        end
    endfunction

    always @* begin
        bus_rdata = 32'h0000_0000;

        if (bus_addr == ADDR_STATUS) begin
            bus_rdata = {30'b0, done, busy};
        end else if ((bus_addr >= BASE_INPUT) && (bus_addr < BASE_INPUT + INPUTS)) begin
            bus_rdata = {{(32-DATA_WIDTH){input_mem[bus_addr-BASE_INPUT][DATA_WIDTH-1]}},
                         input_mem[bus_addr-BASE_INPUT]};
        end else if ((bus_addr >= BASE_WIN) && (bus_addr < BASE_WIN + WIN_SIZE)) begin
            bus_rdata = {{(32-DATA_WIDTH){input_weight_mem[bus_addr-BASE_WIN][DATA_WIDTH-1]}},
                         input_weight_mem[bus_addr-BASE_WIN]};
        end else if ((bus_addr >= BASE_HBIAS) && (bus_addr < BASE_HBIAS + HIDDEN)) begin
            bus_rdata = {{(32-DATA_WIDTH){hidden_bias_mem[bus_addr-BASE_HBIAS][DATA_WIDTH-1]}},
                         hidden_bias_mem[bus_addr-BASE_HBIAS]};
        end else if ((bus_addr >= BASE_BETA) && (bus_addr < BASE_BETA + BETA_SIZE)) begin
            bus_rdata = {{(32-DATA_WIDTH){output_weight_mem[bus_addr-BASE_BETA][DATA_WIDTH-1]}},
                         output_weight_mem[bus_addr-BASE_BETA]};
        end else if ((bus_addr >= BASE_OUTPUT) && (bus_addr < BASE_OUTPUT + OUTPUTS)) begin
            bus_rdata = {{(32-DATA_WIDTH){output_mem[bus_addr-BASE_OUTPUT][DATA_WIDTH-1]}},
                         output_mem[bus_addr-BASE_OUTPUT]};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            input_idx <= 16'd0;
            hidden_idx <= 16'd0;
            output_idx <= 16'd0;
            acc <= {ACC_WIDTH{1'b0}};
        end else begin
            if (bus_we && !busy && !start_cmd) begin
                if ((bus_addr >= BASE_INPUT) && (bus_addr < BASE_INPUT + INPUTS)) begin
                    input_mem[bus_addr-BASE_INPUT] <= bus_wdata[DATA_WIDTH-1:0];
                end else if ((bus_addr >= BASE_WIN) && (bus_addr < BASE_WIN + WIN_SIZE)) begin
                    input_weight_mem[bus_addr-BASE_WIN] <= bus_wdata[DATA_WIDTH-1:0];
                end else if ((bus_addr >= BASE_HBIAS) && (bus_addr < BASE_HBIAS + HIDDEN)) begin
                    hidden_bias_mem[bus_addr-BASE_HBIAS] <= bus_wdata[DATA_WIDTH-1:0];
                end else if ((bus_addr >= BASE_BETA) && (bus_addr < BASE_BETA + BETA_SIZE)) begin
                    output_weight_mem[bus_addr-BASE_BETA] <= bus_wdata[DATA_WIDTH-1:0];
                end
            end

            case (state)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (start_cmd) begin
                        busy <= 1'b1;
                        done <= 1'b0;
                        hidden_idx <= 16'd0;
                        input_idx <= 16'd0;
                        output_idx <= 16'd0;
                        state <= ST_H_INIT;
                    end
                end

                ST_H_INIT: begin
                    acc <= to_acc(hidden_bias_mem[hidden_idx]);
                    input_idx <= 16'd0;
                    state <= ST_H_MAC;
                end

                ST_H_MAC: begin
                    acc <= acc + fxp_mul(input_mem[input_idx],
                                         input_weight_mem[(hidden_idx * INPUTS) + input_idx]);
                    if (input_idx == INPUTS - 1) begin
                        state <= ST_H_ACT;
                    end else begin
                        input_idx <= input_idx + 16'd1;
                    end
                end

                ST_H_ACT: begin
                    hidden_mem[hidden_idx] <= activate_hidden(acc);
                    if (hidden_idx == HIDDEN - 1) begin
                        hidden_idx <= 16'd0;
                        output_idx <= 16'd0;
                        state <= ST_O_INIT;
                    end else begin
                        hidden_idx <= hidden_idx + 16'd1;
                        state <= ST_H_INIT;
                    end
                end

                ST_O_INIT: begin
                    acc <= {ACC_WIDTH{1'b0}};
                    hidden_idx <= 16'd0;
                    state <= ST_O_MAC;
                end

                ST_O_MAC: begin
                    acc <= acc + fxp_mul(hidden_mem[hidden_idx],
                                         output_weight_mem[(output_idx * HIDDEN) + hidden_idx]);
                    if (hidden_idx == HIDDEN - 1) begin
                        state <= ST_O_STORE;
                    end else begin
                        hidden_idx <= hidden_idx + 16'd1;
                    end
                end

                ST_O_STORE: begin
                    output_mem[output_idx] <= saturate_acc(acc);
                    if (output_idx == OUTPUTS - 1) begin
                        state <= ST_DONE;
                    end else begin
                        output_idx <= output_idx + 16'd1;
                        state <= ST_O_INIT;
                    end
                end

                ST_DONE: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    if (start_cmd) begin
                        busy <= 1'b1;
                        done <= 1'b0;
                        hidden_idx <= 16'd0;
                        input_idx <= 16'd0;
                        output_idx <= 16'd0;
                        state <= ST_H_INIT;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                    busy <= 1'b0;
                    done <= 1'b0;
                end
            endcase
        end
    end

endmodule
