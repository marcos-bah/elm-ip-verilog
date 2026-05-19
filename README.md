# ELM IP em Verilog

Projeto de mestrado para uma IP-core de Extreme Learning Machine (ELM) em Verilog, com foco em simulacao via Icarus Verilog, validacao funcional e futura sintese/analise em FPGA.

## Direcao do Projeto

O nucleo inicial acelera a fase de inferencia de uma ELM de uma camada oculta:

1. Os pesos de entrada, biases e pesos de saida sao treinados em software.
2. O software grava os parametros na IP por um barramento simples de registradores.
3. A IP executa os MACs em ponto fixo, aplica a ativacao na camada oculta e disponibiliza as saidas.

A base `rv-pipeline` foi clonada em `third_party/rv-pipeline` apenas como referencia arquitetural do trabalho anterior: organizacao RTL/testbench, estilo de simulacao, pipeline, forwarding, FPU, memoria e fluxo PPA. O codigo antigo nao e integrado ao codigo novo.

## Estrutura

```text
.
├── docs/
│   ├── dissertation_project_plan.md
│   └── ip_requirements.md
├── rtl/
│   └── elm_ip.v
├── tb/
│   └── tb_elm_ip.v
├── third_party/
│   └── rv-pipeline/
└── Makefile
```

## Uso

Instale as dependencias Python:

```bash
python3 -m pip install -r requirements.txt
```

No Ubuntu/Debian, se `pip` nao estiver instalado:

```bash
sudo apt-get install python3-pip
```

```bash
make test
make train_demo
make test_reference
```

O teste `make test` compila a IP com Icarus Verilog, executa um caso ELM pequeno e verifica a saida esperada em Q8.8.

O fluxo `make train_demo` treina uma ELM para o XOR em Python puro, quantiza os parametros e gera os arquivos de carga em `build/elm_reference/xor_q8_8/`. O alvo `make test_reference` usa esses arquivos gerados para validar o modelo quantizado contra o RTL.

## Proximos Marcos

- Gerador Python/Octave para converter pesos treinados em software para memoria da IP.
- Testes com datasets pequenos de classificacao ou deteccao de falhas.
- Variante paralela da arquitetura para comparar latencia, area e potencia.
- Versao com interface compativel com periferiamento em SoC/RISC-V.
- Estudo de mitigacao de falhas, com TMR aplicado seletivamente aos registradores de controle e acumuladores criticos.
