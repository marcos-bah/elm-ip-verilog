# Plano Tecnico da Dissertacao

## Titulo Proposto

Implementacao em Verilog de uma IP-core em FPGA para Extreme Learning Machine.

## Problema

Sistemas embarcados com restricoes de tempo real precisam executar tarefas de classificacao, diagnostico ou deteccao de falhas com baixa latencia e consumo previsivel. A Extreme Learning Machine (ELM) e adequada ao hardware reconfiguravel porque concentra o treinamento pesado no calculo dos pesos de saida e deixa a inferencia como uma sequencia altamente paralelizavel de multiplicacoes, acumulacoes e funcoes de ativacao.

## Hipotese de Trabalho

Uma IP ELM em ponto fixo, parametrizavel e validada em simulacao RTL, pode reduzir latencia de inferencia em relacao a uma execucao puramente em software, mantendo uso de recursos compativel com FPGA de baixo ou medio porte.

## Escopo Inicial

- Implementar a inferencia ELM em Verilog sintetizavel.
- Usar ponto fixo como representacao principal.
- Treinar pesos em software e carregar os parametros na IP.
- Simular com Icarus Verilog e validar numericamente contra modelo de referencia.
- Preparar o caminho para sintese, PPA e prototipacao em FPGA.
- Manter o projeto `rv-pipeline` como referencia de organizacao, verificacao e analise PPA, sem integrar o codigo antigo.

## Arquitetura da IP

A IP e organizada em quatro blocos:

1. Interface de registradores: recebe entradas, pesos, biases, comando `start` e expoe `busy`, `done` e saidas.
2. Memorias internas: armazenam vetor de entrada, pesos da camada oculta, biases, ativacoes ocultas e pesos de saida.
3. Datapath MAC: executa multiplicacao e acumulacao em ponto fixo.
4. Controle FSM: percorre camada oculta, aplica ativacao e calcula a camada de saida.

A primeira versao usa um unico MAC compartilhado para reduzir area e simplificar validacao. Depois, a dissertacao pode comparar esta arquitetura sequencial com versoes parcialmente paralelas.

## Relacao com a Base RISC-V Pipeline

O projeto anterior serve como base conceitual nos seguintes pontos:

- Organizacao de RTL, testbenches e Makefile.
- Disciplina de sinais de controle e registradores de estagio.
- Uso de Icarus Verilog para validacao funcional.
- Analise PPA por cenarios de frequencia.
- Documentacao de forwarding/FPU como exemplo de evolucao incremental de arquitetura.

A IP ELM deve permanecer independente. Uma integracao futura pode ocorrer por memoria mapeada ou barramento simples, mas isso nao faz parte do nucleo inicial.

## Etapas

1. Revisao bibliografica: ELM, ELM em FPGA, ponto fixo, PPA e tecnicas de tolerancia a falhas.
2. Modelo de referencia em software: treinamento, quantizacao e exportacao de parametros.
3. IP minima funcional: inferencia com 1 MAC, ReLU ou hard-sigmoid, interface de registradores.
4. Validacao RTL: casos pequenos calculados manualmente e casos gerados pelo modelo de referencia.
5. Exploracao arquitetural: variar numero de neuronios, largura de palavra e grau de paralelismo.
6. Sintese e PPA: area, frequencia, potencia e latencia por configuracao.
7. Robustez: analisar registradores criticos e aplicar TMR seletivo como variante experimental.
8. Prototipacao FPGA: carregar parametros e observar inferencias reais, quando a placa alvo estiver definida.
9. Escrita final: consolidar metodologia, resultados e limitacoes.

## Entregaveis Tecnicos

- RTL sintetizavel da IP ELM.
- Testbench funcional em Icarus Verilog.
- Modelo de referencia e scripts de geracao de pesos.
- Documento de requisitos e mapa de registradores.
- Relatorios de simulacao, sintese e PPA.
- Comparacao entre arquiteturas sequencial e paralela.
- Capitulo de verificacao com matriz requisito versus teste.

## Metricas

- Latencia em ciclos por inferencia.
- Throughput em inferencias por segundo.
- Uso de LUTs, FFs, BRAMs e DSPs, conforme FPGA alvo.
- Frequencia maxima.
- Potencia estimada.
- Erro numerico causado por quantizacao.
- Cobertura de requisitos por teste.

## Perguntas de Pesquisa

- Qual largura de ponto fixo oferece o melhor compromisso entre erro, area e desempenho para a ELM escolhida?
- Em quais pontos o paralelismo da camada oculta compensa o aumento de recursos?
- Quais registradores ou blocos da IP sao mais sensiveis a falhas e merecem TMR seletivo?
- A IP atinge latencia previsivel o bastante para aplicacoes embarcadas de tempo real?
