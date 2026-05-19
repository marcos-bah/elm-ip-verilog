# Requisitos da IP ELM

## Requisitos Funcionais

| ID | Requisito | Verificacao Inicial |
| --- | --- | --- |
| RF-01 | A IP deve permitir configuracao de entradas, pesos de entrada, biases ocultos e pesos de saida. | Testbench escreve e le valores pelo barramento. |
| RF-02 | A IP deve iniciar uma inferencia por escrita em `CONTROL.start`. | Testbench gera pulso de start. |
| RF-03 | A IP deve indicar processamento ativo por `STATUS.busy`. | Testbench observa transicao de estado. |
| RF-04 | A IP deve indicar fim de inferencia por `STATUS.done` e sinal `done`. | Testbench aguarda `done`. |
| RF-05 | A IP deve calcular a camada oculta por MAC em ponto fixo. | Caso numerico manual. |
| RF-06 | A IP deve aplicar funcao de ativacao parametrizavel na camada oculta. | Testes para linear, ReLU e hard-sigmoid. |
| RF-07 | A IP deve calcular a camada de saida por MAC em ponto fixo. | Caso numerico manual e modelo de referencia. |
| RF-08 | A IP deve disponibilizar as saidas em registradores de leitura. | Testbench le `BASE_OUTPUT`. |

## Requisitos Nao Funcionais

| ID | Requisito | Criterio |
| --- | --- | --- |
| RNF-01 | O RTL deve ser sintetizavel e compativel com fluxo FPGA. | Sem atrasos temporais no RTL e com memoria/controle explicitos. |
| RNF-02 | A simulacao deve rodar em Icarus Verilog. | `make test` deve passar. |
| RNF-03 | A arquitetura deve ser parametrizavel. | `INPUTS`, `HIDDEN`, `OUTPUTS`, `DATA_WIDTH`, `FRAC_BITS`. |
| RNF-04 | A documentacao deve manter rastreabilidade entre requisito e teste. | Matriz requisito versus teste. |
| RNF-05 | A IP deve suportar analise PPA por variantes. | Criar configuracoes sequencial, parcialmente paralela e TMR. |

## Mapa de Registradores

Os enderecos sao indices de palavra, nao bytes.

| Endereco | Nome | Acesso | Descricao |
| --- | --- | --- | --- |
| `0x0000` | `CONTROL` | W | bit 0: `start`. |
| `0x0001` | `STATUS` | R | bit 0: `busy`, bit 1: `done`. |
| `0x0100 + i` | `INPUT[i]` | R/W | Entrada `i` em ponto fixo. |
| `0x1000 + h*INPUTS+i` | `WIN[h][i]` | R/W | Peso da entrada `i` para neuronio oculto `h`. |
| `0x2000 + h` | `HBIAS[h]` | R/W | Bias do neuronio oculto `h`. |
| `0x3000 + o*HIDDEN+h` | `BETA[o][h]` | R/W | Peso do neuronio oculto `h` para saida `o`. |
| `0x4000 + o` | `OUTPUT[o]` | R | Saida `o` em ponto fixo. |

## Formato Numerico

A implementacao inicial usa Q8.8 com `DATA_WIDTH=16` e `FRAC_BITS=8`.

- `1.0` e representado por `256`.
- `0.5` e representado por `128`.
- `-1.0` e representado por `-256`.
- Produtos sao deslocados por `FRAC_BITS` antes de acumulacao.
- A saida e saturada para a largura `DATA_WIDTH`.

## Latencia Esperada

Para a arquitetura sequencial de 1 MAC:

```text
latencia ~= HIDDEN * (INPUTS + 2) + OUTPUTS * (HIDDEN + 2) + overhead de start/done
```

Essa formula vira uma metrica de comparacao quando forem criadas versoes paralelas.

## Plano de Verificacao

| Teste | Objetivo |
| --- | --- |
| `tb_elm_ip` | Validar um caso pequeno calculado manualmente. |
| Teste de saturacao | Confirmar limites positivo e negativo. |
| Teste multi-output | Confirmar enderecamento de `BETA` e `OUTPUT`. |
| Teste de ativacao | Comparar linear, ReLU e hard-sigmoid. |
| Teste gerado por software | Comparar RTL contra modelo Python/Octave para pesos reais. |
