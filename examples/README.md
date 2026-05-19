# Examples

Esta pasta guarda datasets pequenos e versionados para exercitar o fluxo de referencia da IP ELM.

## Arquivos

- `xor.csv`: problema XOR binario, usado como demonstracao minima porque exige uma transformacao nao linear na camada oculta.

## Uso

Na raiz do projeto:

```bash
make train_demo
```

O comando treina uma ELM pequena, quantiza os parametros em Q8.8 e gera arquivos em `build/elm_reference/xor_q8_8/`.
