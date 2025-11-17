# Sistema de Irrigação Controlada por Lógica Nebulosa

Sistema completo de simulação de irrigação agrícola utilizando lógica fuzzy (nebulosa) para controle inteligente baseado em umidade do solo e temperatura do ar.

## 📋 Descrição

Este projeto implementa um simulador de irrigação que:

- **Modela o clima** com temperatura senoidal diária e eventos de chuva estocástica
- **Simula o solo** usando bucket model para balanço hídrico
- **Emula sensores virtuais** com ruído realista
- **Controla a irrigação** através de lógica fuzzy Mamdani
- **Analisa o desempenho** com métricas e visualizações detalhadas

## 🎯 Objetivo

Demonstrar como um sistema de controle nebuloso pode manter a umidade do solo em uma faixa alvo ideal (40-70% da capacidade) através de decisões inteligentes de irrigação, considerando tanto a umidade medida quanto as condições de temperatura.

## 🚀 Instalação

### Pré-requisitos

- Python 3.8 ou superior
- pip (gerenciador de pacotes Python)

### Instalando as dependências

```bash
pip install -r requirements.txt
```

As principais bibliotecas utilizadas:
- `numpy`: Cálculos numéricos e arrays
- `pandas`: Organização e análise de dados
- `matplotlib`: Visualizações e gráficos (incluindo projeção 3D)
- `scikit-fuzzy`: Implementação da lógica fuzzy Mamdani

## 📖 Como Usar

### Execução Básica

Para executar a simulação com os parâmetros padrão:

```bash
python fuzzy_irrigation_system.py
```

Isso irá:
1. Simular 60 dias de operação (1440 horas)
2. Gerar visualizações dos conjuntos fuzzy
3. Gerar superfície de controle 3D
4. Gerar gráficos dos resultados temporais
5. Imprimir relatório de desempenho no console
6. Salvar 3 arquivos PNG e 1 arquivo CSV

### Uso Customizado

Você pode importar o módulo e customizar os parâmetros:

```python
from fuzzy_irrigation_system import SimulationParameters, run_simulation, analyze_performance, plot_results

# Configurar parâmetros customizados
params = SimulationParameters(
    n_days=30,              # Simular 30 dias
    T_mean=26.0,            # Temperatura média de 26°C
    T_amp=12.0,             # Amplitude de 12°C
    p_rain=0.06,            # 6% de chance de chuva por hora
    S_max=200.0,            # 200 mm de capacidade do solo
    S_init_fraction=0.5,    # Começar com 50% de umidade
    moisture_target_min=35.0,  # Faixa alvo: 35-65%
    moisture_target_max=65.0,
)

# Executar simulação
df = run_simulation(params)

# Analisar e visualizar
metrics = analyze_performance(df, params)
plot_results(df, params, metrics)
```

## 🧮 Arquitetura do Sistema

### 1. Modelo de Clima (`ClimateModel`)

**Temperatura:**
- Variação diária senoidal: `T(t) = T_mean + T_amp * sin(2π * (hora - φ) / 24) + ruído`
- Ruído gaussiano com σ = 0.5°C

**Chuva:**
- Modelo estocástico simples
- Probabilidade configurável por hora (padrão: 5%)
- Intensidade uniforme entre 1-10 mm

### 2. Modelo de Solo (`SoilModel`)

**Bucket Model:**
```
S(t+1) = S(t) + P(t) + I(t) - ET(t) - D(t)
```

Onde:
- `S`: Armazenamento de água no solo (mm)
- `P`: Precipitação (mm/h)
- `I`: Irrigação (mm/h)
- `ET`: Evapotranspiração (mm/h)
- `D`: Drenagem (mm/h)

**Evapotranspiração:**
```
ET(t) = max(0, T(t) - T_base) * k_ET
```

### 3. Sensores Virtuais (`VirtualSensors`)

**Sensor de Temperatura:**
- Ruído: N(0, 0.3°C)
- Quantização: 1 casa decimal

**Sensor de Umidade:**
- Ruído: N(0, 1.0%)
- Saturação: [0, 100]%
- Quantização: 1 casa decimal

### 4. Controlador Fuzzy (`FuzzyController`)

**Tipo:** Mamdani

**Entradas:**
1. **Umidade do solo** (0-100%):
   - `VeryDry` (Muito Seco): Trapezoidal [0, 0, 15, 30]
   - `Dry` (Seco): Triangular [20, 35, 50]
   - `Ideal` (Ideal): Triangular [40, 55, 70]
   - `Wet` (Úmido): Triangular [60, 75, 90]
   - `VeryWet` (Muito Úmido): Trapezoidal [80, 90, 100, 100]

2. **Temperatura do ar** (10-45°C):
   - `Low` (Baixa): Trapezoidal [10, 10, 16, 20]
   - `Medium` (Média): Triangular [18, 24, 30]
   - `High` (Alta): Trapezoidal [28, 34, 45, 45]

**Saída:**
- **Duração de irrigação** (0-30 minutos):
  - `None` (Nenhuma): Trapezoidal [0, 0, 0.5, 2]
  - `VeryShort` (Muito Curta): Triangular [1, 4, 8]
  - `Short` (Curta): Triangular [6, 10, 15]
  - `Medium` (Média): Triangular [12, 17, 22]
  - `Long` (Longa): Trapezoidal [20, 25, 30, 30]

**Base de Regras Completa (15 regras):**

*Umidade Muito Seca (VeryDry < 30%):*
```
R1:  SE umidade é VeryDry E temperatura é High   → irrigação é Long
R2:  SE umidade é VeryDry E temperatura é Medium → irrigação é Medium
R3:  SE umidade é VeryDry E temperatura é Low    → irrigação é Short
```

*Umidade Seca (Dry 30-50%):*
```
R4:  SE umidade é Dry E temperatura é High   → irrigação é Medium
R5:  SE umidade é Dry E temperatura é Medium → irrigação é Short
R6:  SE umidade é Dry E temperatura é Low    → irrigação é VeryShort
```

*Umidade Ideal (Ideal 40-70%):*
```
R7:  SE umidade é Ideal E temperatura é High   → irrigação é None
R8:  SE umidade é Ideal E temperatura é Medium → irrigação é None
R9:  SE umidade é Ideal E temperatura é Low    → irrigação é None
```

*Umidade Alta (Wet 60-90%):*
```
R10: SE umidade é Wet E temperatura é High   → irrigação é None
R11: SE umidade é Wet E temperatura é Medium → irrigação é None
R12: SE umidade é Wet E temperatura é Low    → irrigação é None
```

*Umidade Muito Alta (VeryWet > 80%):*
```
R13: SE umidade é VeryWet E temperatura é High   → irrigação é None
R14: SE umidade é VeryWet E temperatura é Medium → irrigação é None
R15: SE umidade é VeryWet E temperatura é Low    → irrigação é None
```

**Nota:** A regra R15 é simplificada para `SE umidade é VeryWet → irrigação é None` (independente da temperatura)

**Operadores e Inferência:**
- **Fuzzificação**: Converte valores crisp em graus de pertinência
- **Operador AND**: Mínimo (t-norma)
- **Implicação**: Truncamento (método Mamdani)
- **Agregação**: Máximo (união/t-conorma)
- **Defuzzificação**: Centroide (centro de gravidade da área)

## 📊 Métricas de Desempenho

O sistema calcula automaticamente:

### Métricas de Controle
- **Tempo na faixa alvo**: % de tempo com umidade entre 40-70%
- **Estatísticas de umidade**: média, desvio padrão, mínimo, máximo

### Métricas de Irrigação
- **Total aplicado**: mm de água total
- **Média por dia**: mm/dia
- **Número de eventos**: contagem de irrigações
- **Horas totais**: tempo acumulado de irrigação

### Balanço Hídrico
- Entrada total (chuva + irrigação)
- Saída total (ET + drenagem)
- Variação no armazenamento
- Verificação de consistência

## 📈 Visualizações

O sistema gera automaticamente **3 arquivos de imagens** com múltiplos gráficos:

### 1. Funções de Pertinência (`fuzzy_membership_functions.png`)
Visualiza todos os conjuntos fuzzy do sistema:
   - **Umidade do Solo**: 5 conjuntos (VeryDry, Dry, Ideal, Wet, VeryWet)
   - **Temperatura**: 3 conjuntos (Low, Medium, High)
   - **Duração de Irrigação**: 5 conjuntos (None, VeryShort, Short, Medium, Long)

### 2. Superfície de Controle (`fuzzy_control_surface.png`)
Mostra o comportamento do controlador fuzzy:
   - **Superfície 3D**: Relação entre umidade, temperatura e duração de irrigação
   - **Mapa de Contorno**: Vista superior com isolinhas e faixa alvo destacada
   - Permite visualizar como o sistema decide a irrigação para qualquer combinação de entradas

### 3. Resultados da Simulação (`irrigation_simulation_results.png`)
Gráficos temporais com 4 subplots:
   - **Umidade do Solo**: Real vs. medida, faixa alvo destacada, % de tempo na faixa
   - **Temperatura do Ar**: Real vs. medida, variação diária visível
   - **Comando de Irrigação**: Duração em minutos por hora, total de água aplicada
   - **Balanço Hídrico**: Chuva, irrigação, ET e armazenamento de água no solo

## 🔧 Parâmetros Configuráveis

### Tempo
- `n_days`: Número de dias de simulação
- `dt_hours`: Passo de tempo (1 hora)

### Clima
- `T_mean`: Temperatura média (°C)
- `T_amp`: Amplitude de temperatura (°C)
- `T_phi`: Fase do ciclo diário (horas)
- `p_rain`: Probabilidade de chuva por hora
- `rain_min_mm`, `rain_max_mm`: Faixa de intensidade

### Solo
- `S_max`: Capacidade máxima de água (mm)
- `S_init_fraction`: Fração inicial de umidade
- `T_base_ET`: Temperatura base para ET (°C)
- `k_ET`: Coeficiente de evapotranspiração

### Sensores
- `T_sensor_noise_std`: Desvio padrão do ruído de temperatura
- `moisture_sensor_noise_std`: Desvio padrão do ruído de umidade

### Controlador
- `application_rate_mm_per_min`: Taxa de aplicação (mm/min)
- `moisture_target_min`, `moisture_target_max`: Faixa alvo

## 📁 Estrutura de Arquivos

```
Fuzzy Irrigation System/
│
├── fuzzy_irrigation_system.py           # Código principal
├── requirements.txt                     # Dependências
├── README.md                            # Esta documentação
│
├── fuzzy_membership_functions.png       # Funções de pertinência (gerado)
├── fuzzy_control_surface.png            # Superfície 3D e contorno (gerado)
├── irrigation_simulation_results.png    # Resultados temporais (gerado)
└── simulation_results.csv               # Dados CSV (gerado)
```

## 🎓 Conceitos Implementados

### Lógica Fuzzy (Nebulosa)
- **Fuzzificação**: Conversão de valores crisp em graus de pertinência usando funções triangulares/trapezoidais
- **Base de regras linguísticas**: 15 regras SE-ENTÃO que capturam conhecimento especializado
- **Inferência Mamdani**: Método clássico com truncamento e agregação por máximo
- **Defuzzificação por centroide**: Centro de gravidade da área agregada para valor crisp final
- **Visualização 3D**: Superfície de controle mostrando comportamento não-linear do sistema

### Modelagem de Sistemas
- Sistemas dinâmicos em tempo discreto
- Balanço de massa (água)
- Processos estocásticos (chuva)
- Modelos fenomenológicos (ET)

### Simulação e Análise
- Loop de simulação temporal
- Integração de subsistemas
- Análise de desempenho quantitativa
- Visualização de dados multivariados

## 💡 Exemplos de Uso

### Análise de Sensibilidade

Teste diferentes configurações de solo:

```python
# Solo arenoso (baixa capacidade)
params_arenoso = SimulationParameters(S_max=80.0, k_ET=0.015)

# Solo argiloso (alta capacidade)
params_argiloso = SimulationParameters(S_max=250.0, k_ET=0.010)
```

### Cenários Climáticos

```python
# Clima quente e seco
params_quente = SimulationParameters(T_mean=30.0, T_amp=12.0, p_rain=0.02)

# Clima ameno e úmido
params_umido = SimulationParameters(T_mean=20.0, T_amp=6.0, p_rain=0.10)
```

### Ajuste do Controlador

Modifique a agressividade da irrigação alterando a taxa de aplicação:

```python
# Irrigação mais conservadora
params_conservador = SimulationParameters(application_rate_mm_per_min=0.08)

# Irrigação mais agressiva
params_agressivo = SimulationParameters(application_rate_mm_per_min=0.25)
```

## 📝 Resultados Esperados

Com os parâmetros padrão, o sistema deve:

- Manter a umidade na faixa alvo >70% do tempo
- Aplicar ~3-5 mm/dia de irrigação em média
- Responder rapidamente a quedas de umidade
- Evitar irrigação excessiva quando chove
- Adaptar-se às variações de temperatura

## 🔬 Validação

O balanço hídrico é validado automaticamente:

```
Entrada - Saída - ΔArmazenamento ≈ 0
```

Um erro significativo (>1 mm) indica problema na implementação.

## 🐛 Troubleshooting

### Erro: "No module named 'skfuzzy'"
```bash
pip install scikit-fuzzy
```

### Gráficos não aparecem
- Verifique se está usando ambiente gráfico
- Em ambientes remotos, salve apenas PNG sem `.show()`

### Simulação muito lenta
- Reduza `n_days`
- Aumente `dt_hours` (não recomendado)