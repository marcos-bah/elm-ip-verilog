# RTL

Esta pasta contem os modulos Verilog sintetizaveis da IP ELM.

## Modulos

- `elm_ip.v`: nucleo inicial de inferencia ELM com interface de registradores, memorias internas, datapath MAC em ponto fixo e FSM de controle.

## Convencoes

- Identificadores, modulos, parametros e sinais devem ficar em ingles.
- Comentarios no codigo devem ser em portugues e usados apenas quando ajudarem a entender uma decisao de arquitetura.
- A primeira implementacao prioriza clareza, parametrizacao e validacao. Otimizacoes de paralelismo devem entrar como variantes documentadas.
- O RTL deve permanecer independente da base `rv-pipeline`; ela e referencia, nao dependencia.
