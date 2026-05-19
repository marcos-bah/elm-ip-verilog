RTL_DIR := rtl
TB_DIR := tb
BUILD_DIR := build
LOG_DIR := logs

IVERILOG := iverilog
VVP := vvp
PYTHON := python3
IVFLAGS := -Wall -g2012

ELM_RTL := $(RTL_DIR)/elm_ip.v
ELM_TB := $(TB_DIR)/tb_elm_ip.v
ELM_OUT := $(BUILD_DIR)/tb_elm_ip.vvp
REF_TB := $(TB_DIR)/tb_elm_ip_reference.v
REF_OUT := $(BUILD_DIR)/tb_elm_ip_reference.vvp
REF_DIR := $(BUILD_DIR)/elm_reference/xor_q8_8

.PHONY: help test test_reference train_demo clean

help:
	@echo "Comandos:"
	@echo "  make test   - compila e executa o testbench da IP ELM"
	@echo "  make test_reference - valida parametros gerados pelo Python contra o RTL"
	@echo "  make train_demo - treina uma ELM XOR e exporta parametros Q8.8"
	@echo "  make clean  - remove artefatos de simulacao"

$(BUILD_DIR) $(LOG_DIR):
	@mkdir -p $@

test: $(BUILD_DIR) $(LOG_DIR)
	$(IVERILOG) $(IVFLAGS) -o $(ELM_OUT) $(ELM_TB) $(ELM_RTL)
	$(VVP) $(ELM_OUT) | tee $(LOG_DIR)/tb_elm_ip.log

test_reference: train_demo $(LOG_DIR)
	$(IVERILOG) $(IVFLAGS) -I $(REF_DIR) -o $(REF_OUT) $(REF_TB) $(ELM_RTL)
	$(VVP) $(REF_OUT) | tee $(LOG_DIR)/tb_elm_ip_reference.log

train_demo: $(BUILD_DIR)
	$(PYTHON) scripts/elm_reference.py \
		--dataset examples/xor.csv \
		--label-column label \
		--task classification \
		--hidden 8 \
		--activation relu \
		--seed 11 \
		--ridge 1e-6 \
		--data-width 16 \
		--frac-bits 8 \
		--output-dir $(REF_DIR) \
		--print-summary

clean:
	rm -rf $(BUILD_DIR) $(LOG_DIR) *.vcd
