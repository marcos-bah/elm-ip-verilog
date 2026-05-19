# Testbenches

Esta pasta contem os testes de simulacao da IP ELM.

## Testes

- `tb_elm_ip.v`: valida um caso pequeno em Q8.8 calculado manualmente. A entrada `[1.0, 2.0]` produz saida esperada `1.5`, representada por `384`.
- `tb_elm_ip_reference.v`: carrega os parametros gerados por `scripts/elm_reference.py` e compara a saida RTL contra o modelo quantizado.

## Como Rodar

Na raiz do projeto:

```bash
make test
make test_reference
```

O teste gera um VCD local e registra a saida em `logs/tb_elm_ip.log`; esses arquivos sao artefatos de simulacao e ficam fora do Git.

## Convencoes

- Os nomes de sinais, tarefas e instancias devem ficar em ingles.
- Comentarios explicativos podem ficar em portugues.
- Cada bug encontrado no RTL deve virar um caso de teste ou uma checagem explicita.
