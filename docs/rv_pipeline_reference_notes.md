# Notas Sobre a Base `rv-pipeline`

O repositorio `third_party/rv-pipeline` foi clonado apenas como referencia. A IP ELM deste projeto permanece independente.

## Pontos Aproveitados Como Base

- Organizacao de projeto com `rtl/`, `tb/`, `Makefile`, memorias, sintese e relatorios.
- Fluxo incremental: modulo pequeno, testbench dedicado, integracao posterior e analise PPA.
- Separacao entre datapath e controle por sinais explicitos.
- Uso de Icarus Verilog para validacao funcional rapida.
- Documentacao de arquitetura e validacao como material de apoio ao texto da dissertacao.
- Cenarios de PPA com diferentes restricoes de frequencia.

## Diferencas do Projeto ELM

- O foco nao e executar instrucoes RISC-V, mas acelerar inferencia ELM como IP-core.
- A interface inicial e um barramento simples de registradores, nao o datapath do processador.
- A primeira versao usa ponto fixo, enquanto o RISC-V anterior inclui FPU RV32F.
- A integracao com processador ou SoC fica como etapa futura, provavelmente por memoria mapeada.

## Justificativa Tecnica

Manter a IP separada reduz risco no inicio do mestrado: a validacao numerica da ELM, a quantizacao e a analise PPA podem evoluir sem depender da estabilidade do processador. Depois que a IP estiver madura, o trabalho pode discutir integracao como extensao natural, sem transformar a dissertacao em depuracao de uma CPU completa.
