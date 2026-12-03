# Reconstrução de Perfis Geofísicos utilizando Machine Learning

![Python](https://img.shields.io/badge/Python-3.13-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-yellow)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Status](https://img.shields.io/badge/Status-Concluído-green)

##
Autor: João Victor Salústio

## Sobre o projeto

Este projeto foi desenvolvido no contexto acadêmico da Universidade Federal do Rio Grande do Norte (UFRN), com o objetivo de aplicar técnicas de Machine Learning e Deep Learning à reconstrução de perfis geofísicos de poços.

O trabalho concentra-se na reconstrução do perfil sônico compressional (DTC), utilizando informações provenientes de outros perfis geofísicos, modelos de regressão, redes neurais convolucionais e técnicas de agrupamento.

A metodologia contempla desde a análise exploratória dos dados até a reconstrução de lacunas reais em poços, considerando diferentes cenários de disponibilidade dos atributos auxiliares.

## Download da base de dados

Devido ao tamanho do arquivo, a base de dados original não está incluída neste repositório. Para obtê-la, siga os passos abaixo:

1. Acesse o [repositório oficial da competição FORCE 2020](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/tree/master/lithology_competition/data).
2. Baixe o arquivo [train.zip](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/blob/master/lithology_competition/data/train.zip).
3. Descompacte o arquivo baixado.
4. Coloque o arquivo `train.csv` na pasta `dados/` do projeto.
5. Certifique-se de que o caminho do arquivo seja `dados/train.csv`.

Após a instalação das dependências e a inclusão da base de dados, os notebooks poderão ser executados em ordem numérica, do 01 ao 05.

## Objetivos

- Investigar a relação entre os atributos geofísicos e o perfil DTC.
- Desenvolver modelos capazes de reconstruir medições ausentes.
- Comparar métodos convencionais de interpolação e regressão com técnicas de Deep Learning.
- Avaliar a utilização de Autoencoders e Denoising Autoencoders na reconstrução de perfis.
- Investigar a influência do PCA e do K-Means na seleção de modelos.
- Avaliar a robustez dos algoritmos diante da ausência de atributos auxiliares.
- Reconstruir lacunas naturais em perfis geofísicos de poços reais.

## Base de dados

Foi utilizada a base de perfis geofísicos disponibilizada na competição FORCE 2020 Machine Learning.

O conjunto original utilizado apresenta:

| Característica | Quantidade |
|---|---:|
| Amostras | 1.170.511 |
| Poços | 98 |
| Atributos originais | 29 |
| Medições originalmente disponíveis de DTC | 1.089.648 |
| Medições originalmente ausentes de DTC | 80.863 |
| Percentual original de ausência de DTC | 6,91% |

### Atributos utilizados

| Atributo | Descrição |
|---|---|
| GR | Perfil de raios gama |
| RDEP | Resistividade profunda |
| RMED | Resistividade média |
| RHOB | Densidade volumétrica |
| NPHI | Porosidade neutrônica |
| CALI | Diâmetro do poço |
| DEPTH_MD | Profundidade medida |
| DTC | Tempo de trânsito da onda compressional — variável-alvo |

A profundidade normalizada também foi investigada como variável auxiliar dos modelos.

## Metodologia

O projeto foi organizado em cinco notebooks, responsáveis pelas diferentes etapas do fluxo experimental.

### 01 — Análise exploratória

- Investigação das características da base.
- Análise estatística dos atributos.
- Identificação de valores ausentes e extremos.
- Análise das correlações de Pearson e Spearman.
- Investigação da relação entre os atributos geofísicos e o DTC.
- Seleção das variáveis utilizadas na reconstrução.

### 02 — Pré-processamento

- Controle de qualidade dos dados.
- Organização das amostras por poço e profundidade.
- Segmentação das sequências geofísicas.
- Transformação logarítmica dos perfis de resistividade.
- Normalização dos atributos e da variável-alvo.
- Criação de máscaras de disponibilidade.
- Separação dos conjuntos por poços.
- Construção de janelas para os modelos convolucionais.

A separação por poços foi realizada para reduzir o risco de vazamento de informações entre treinamento, validação e teste.

| Conjunto | Poços | Amostras |
|---|---:|---:|
| Treinamento | 65 | 766.782 |
| Validação | 14 | 177.392 |
| Teste | 15 | 172.589 |
| Aplicação real | 4 | 53.748 |

Os modelos convolucionais utilizam janelas de 128 amostras, com deslocamento de 64 amostras.

### 03 — Modelos convencionais

Foram implementados e avaliados:

- Interpolação Linear;
- Regressão Linear;
- Random Forest.

Os modelos foram submetidos a diferentes configurações de entrada, considerando atributos auxiliares, máscaras de disponibilidade e profundidade.

Foram simulados cenários com 10%, 30%, 50% e 100% de ocultação do DTC em segmentos dos poços.

#### Comparação dos modelos convencionais

![Comparação dos modelos convencionais](imagens/comparacao_modelos_convencionais.png)

#### Importância dos atributos

![Importância dos atributos](imagens/importancia_random_forest.png)

#### Exemplo de reconstrução

![Reconstrução convencional](imagens/reconstrucao_modelos_convencionais.png)

### 04 — Autoencoders

Foram desenvolvidas redes neurais convolucionais unidimensionais para reconstrução do perfil DTC:

- Autoencoder convencional (AE);
- Denoising Autoencoder (DAE).

A arquitetura utiliza camadas convolucionais Conv1D, operações de redução e expansão da resolução e uma representação latente das sequências geofísicas.

O Denoising Autoencoder recebe entradas artificialmente corrompidas durante o treinamento, permitindo aprender a reconstruir informações ausentes.

Foram avaliadas diferentes configurações da função de perda e a inclusão da profundidade como informação auxiliar.

#### Seleção da configuração DAE

| Configuração | RMSE na validação |
|---|---:|
| DAE com função de perda original | 13,5671 |
| DAE com perda direcionada ao DTC | 13,1930 |
| DAE com perda direcionada ao DTC e profundidade | 9,7678 |

A configuração com função de perda direcionada às medições ocultadas de DTC e inclusão da profundidade apresentou o melhor desempenho na validação.

#### Curvas de treinamento

![Curvas de treinamento](imagens/curvas_treinamento_autoencoders.png)

#### Comparação das configurações

![Validação dos autoencoders](imagens/validacao_configuracoes_dae.png)

#### Reconstrução utilizando Autoencoders

![Reconstrução autoencoders](imagens/reconstrucao_autoencoders.png)

### 05 — Clustering e resultados

A etapa final investiga técnicas de aprendizado não supervisionado e estratégias híbridas de reconstrução.

Foram utilizadas:

- Análise de Componentes Principais (PCA);
- K-Means;
- Método do cotovelo;
- Coeficiente de Silhouette;
- Índice Davies-Bouldin;
- Índice Calinski-Harabasz;
- Validação cruzada agrupada por poços.

Foram investigadas quatro representações dos dados:

1. Sem máscaras.
2. Com máscaras.
3. Sem máscaras e com PCA.
4. Com máscaras e com PCA.

Para cada representação, foram avaliados valores de K entre 2 e 20, totalizando 76 configurações.

#### Redução de dimensionalidade

| Configuração | Dimensão original | Componentes PCA | Variância preservada |
|---|---:|---:|---:|
| Sem máscaras | 6 | 5 | 97,47% |
| Com máscaras | 12 | 7 | 95,82% |

#### Investigação do número de clusters

![Investigação de K](imagens/investigacao_k_clusters.png)

![Investigação do RMSE](imagens/investigacao_k_rmse.png)

Os resultados indicaram que K = 2 foi a escolha mais adequada entre as configurações investigadas, considerando a qualidade dos agrupamentos e o desempenho na reconstrução.

A aplicação do PCA proporcionou redução de dimensionalidade, mas não apresentou melhoria relevante no RMSE da reconstrução.

#### Caracterização dos clusters

![Caracterização dos clusters](imagens/caracterizacao_clusters.png)

Também foram investigadas estratégias híbridas para selecionar entre Random Forest e Denoising Autoencoder de acordo com os clusters e os padrões de disponibilidade dos atributos.

## Resultados experimentais

### Métricas de avaliação

Os modelos foram avaliados utilizando:

- MAE — Mean Absolute Error;
- RMSE — Root Mean Squared Error;
- R² — Coeficiente de determinação;
- Cobertura das reconstruções.

### Comparação final

Resultados no conjunto comum de teste para o cenário de ocultação completa do DTC:

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 6,3596 | 9,0754 | 0,9002 |
| Denoising Autoencoder | 7,4473 | 12,1614 | 0,8209 |
| Híbrido por disponibilidade | 7,4707 | 12,2046 | 0,8196 |
| Regressão Linear | 8,9799 | 12,5640 | 0,8088 |
| Autoencoder convencional | 24,5313 | 28,1154 | 0,0426 |

![Comparação final](imagens/comparacao_final_modelos.png)

O Random Forest apresentou o melhor desempenho global nesse cenário de teste.

O Denoising Autoencoder apresentou resultados competitivos em diferentes cenários de ocultação e em determinados poços, demonstrando a capacidade das redes convolucionais de explorar informações sequenciais.

A estratégia híbrida selecionada na validação não apresentou ganho de generalização sobre o Random Forest isolado no teste.

### Testes de robustez

Foram simuladas condições de ausência dos atributos geofísicos auxiliares, considerando padrões observados nas lacunas naturais.

![Disponibilidade simulada e real](imagens/disponibilidade_simulada_real.png)

![Teste de estresse](imagens/estresse_aplicacao_real.png)

Os resultados demonstraram maior robustez do Random Forest diante das condições de degradação investigadas.

### Avaliação do contexto de DTC

Foi investigada a influência das medições conhecidas de DTC na reconstrução das lacunas.

![Avaliação do contexto](imagens/avaliacao_contexto_dtc.png)

A utilização do contexto conhecido proporcionou uma redução moderada do erro do Denoising Autoencoder nos experimentos com lacunas artificiais.

## Reconstrução de perfis reais

A metodologia foi aplicada a quatro poços reservados para reconstrução das lacunas naturais.

| Poço | Medições ausentes reconstruídas |
|---|---:|
| 25/9-1 | 11.569 |
| 31/5-4 S | 9.547 |
| 35/8-6 S | 12.166 |
| 35/9-2 | 8.866 |
| **Total** | **42.148** |

Todas as lacunas naturais consideradas receberam estimativas, preservando as medições originalmente disponíveis.

A cobertura de 100% representa a proporção de lacunas preenchidas e não significa precisão de 100%, pois os valores reais das medições ausentes são desconhecidos.

### Poço 25/9-1

![Reconstrução 25/9-1](imagens/reconstrucao_real_25_9-1.png)

### Poço 31/5-4 S

![Reconstrução 31/5-4 S](imagens/reconstrucao_real_31_5-4_S.png)

### Poço 35/8-6 S

![Reconstrução 35/8-6 S](imagens/reconstrucao_real_35_8-6_S.png)

### Poço 35/9-2

![Reconstrução 35/9-2](imagens/reconstrucao_real_35_9-2.png)

## Estrutura do repositório

    reconstrucao-perfis-geofisicos/
    ├── dados/
    │   ├── train.csv
    │   └── processados/
    ├── notebooks/
    │   ├── 01_analise_exploratoria (1).ipynb
    │   ├── 02_pre_processamento.ipynb
    │   ├── 03_modelos_convencionais.ipynb
    │   ├── 04_autoencoders.ipynb
    │   └── 05_clustering_resultados.ipynb
    ├── modelos/
    ├── resultados/
    ├── imagens/
    ├── .gitignore
    ├── .gitattributes
    ├── requirements.txt
    └── README.md

| Diretório | Finalidade |
|---|---|
| dados | Base original e dados processados |
| notebooks | Implementação das cinco etapas |
| modelos | Modelos treinados, normalizadores e configurações |
| resultados | Métricas, previsões e tabelas experimentais |
| imagens | Visualizações dos experimentos |

## Tecnologias utilizadas

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow e Keras
- PyArrow
- Joblib
- Jupyter Notebook
- Git e Git LFS

## Instalação e execução

### 1. Clonar o repositório

Na página do repositório, copie o endereço HTTPS disponível no botão Code.

Execute `git clone` seguido do endereço copiado e entre na pasta criada.

### 2. Recuperar a base de dados

Instale o Git LFS, disponível em https://git-lfs.com/.

No terminal, execute:

    git lfs install
    git lfs pull

O arquivo train.csv deverá estar localizado em dados/train.csv.

Caso a base não esteja disponível no repositório, obtenha-a na fonte original indicada na seção de referências.

### 3. Criar o ambiente virtual

    python -m venv .venv

No Windows:

    .venv\Scripts\activate

No Linux ou macOS:

    source .venv/bin/activate

### 4. Instalar as dependências

    python -m pip install -r requirements.txt

Recomenda-se utilizar Python 3.13, conforme o ambiente original dos experimentos.

### 5. Executar os notebooks

Abra o projeto no VS Code ou execute:

    jupyter notebook

Selecione o ambiente virtual criado como kernel.

Para reproduzir integralmente os experimentos, execute os notebooks na ordem:

| Ordem | Notebook |
|---|---|
| 01 | Análise exploratória |
| 02 | Pré-processamento |
| 03 | Modelos convencionais |
| 04 | Autoencoders |
| 05 | Clustering e resultados |

Os modelos treinados e os resultados exportados também permitem consultar os experimentos sem realizar novamente todos os treinamentos.

A reprodução numérica pode apresentar pequenas diferenças dependendo das versões das bibliotecas, do sistema operacional e do hardware.

## Principais arquivos de resultados

| Arquivo | Descrição |
|---|---|
| resultados/metricas_modelos_convencionais.csv | Métricas dos modelos convencionais |
| resultados/validacao_configuracoes_dae.csv | Seleção das configurações DAE |
| resultados/comparacao_rf_dae.csv | Comparação entre Random Forest e DAE |
| resultados/investigacao_k_metricas.csv | Métricas internas do clustering |
| resultados/investigacao_k_rmse.csv | Investigação de K pelo RMSE |
| resultados/metricas_finais.csv | Comparação final dos modelos |
| resultados/metricas_finais_por_poco.csv | Avaliação individual dos poços |
| resultados/estresse_validacao.csv | Testes de robustez na validação |
| resultados/estresse_aplicacao.csv | Testes de robustez na aplicação |
| resultados/perfis_reconstruidos.csv | Perfis geofísicos reconstruídos |
| resultados/perfis_reconstruidos.parquet | Versão em Parquet dos perfis reconstruídos |

## Limitações

- Os resultados dependem da qualidade e da disponibilidade dos perfis auxiliares.
- A generalização dos modelos pode variar entre diferentes poços.
- Os clusters encontrados não correspondem necessariamente a classes litológicas.
- A seleção das configurações foi realizada sobre os conjuntos de treinamento e validação definidos no projeto.
- A investigação complementar de clustering possui caráter experimental.
- Não é possível calcular diretamente o erro das reconstruções nas lacunas naturais sem possuir os valores originais de referência.

## Conclusão

O projeto demonstra a aplicabilidade de técnicas de Machine Learning e Deep Learning à reconstrução de perfis geofísicos ausentes.

O Random Forest apresentou o melhor desempenho global e maior robustez nas condições experimentais investigadas. O Denoising Autoencoder mostrou capacidade de aproveitar informações sequenciais e o contexto dos perfis.

A investigação de PCA e K-Means permitiu avaliar diferentes representações dos dados e estratégias de seleção de modelos, sem apresentar ganhos consistentes de generalização sobre o melhor modelo convencional.

A reconstrução das lacunas naturais demonstrou a viabilidade computacional da metodologia para estimar informações geofísicas ausentes, respeitando as limitações da avaliação experimental.

## Referências

- SCHUSTER, Gerard T. *Machine Learning Methods in Geoscience*. Versão de 29 de março de 2022.
- FORCE 2020 Machine Learning Competition.
- [Repositório original da base de dados](https://github.com/equinor/force-ml-2020-wells).

Lithofacies data was provided by the FORCE Machine Learning competition with well logs and seismic 2020.

Os dados originais permanecem sujeitos às condições de licença e atribuição estabelecidas por seus fornecedores.

## Contexto acadêmico

Universidade Federal do Rio Grande do Norte — UFRN

Projeto acadêmico de Machine Learning aplicado a dados geológicos e geofísicos.

2026.
