import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from dataclasses import dataclass
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


@dataclass
class SimulationParameters:
    """
    Parâmetros configuráveis da simulação.
    
    IMPORTANTE: Todos os parâmetros devem ser definidos explicitamente ao criar
    a instância na função main(). Não há valores padrão.
    """
    
    # ===== PARÂMETROS DE TEMPO =====
    n_days: int                             # Número de dias de simulação
    dt_hours: float                         # Passo de tempo em horas
    
    # ===== PARÂMETROS DE CLIMA - TEMPERATURA =====
    T_mean: float                           # Temperatura média diária (°C)
    T_amp: float                            # Amplitude da variação de temperatura (°C)
    T_phi: float                            # Fase em horas (controla hora do pico)
    T_noise_std: float                      # Desvio padrão do ruído de temperatura (°C)
    
    # ===== PARÂMETROS DE CLIMA - CHUVA =====
    p_rain: float                           # Probabilidade de chuva por hora (0-1)
    rain_min_mm: float                      # Precipitação mínima quando chove (mm)
    rain_max_mm: float                      # Precipitação máxima quando chove (mm)
    
    # ===== PARÂMETROS DO SOLO =====
    S_max: float                            # Capacidade máxima de água no solo (mm)
    S_init_fraction: float                  # Fração inicial de umidade (0-1)
    T_base_ET: float                        # Temperatura base para evapotranspiração (°C)
    k_ET: float                             # Coeficiente de evapotranspiração
    
    # ===== PARÂMETROS DOS SENSORES =====
    T_sensor_noise_std: float               # Desvio padrão do ruído do sensor de temperatura (°C)
    moisture_sensor_noise_std: float        # Desvio padrão do ruído do sensor de umidade (%)
    
    # ===== PARÂMETROS DO CONTROLADOR =====
    application_rate_mm_per_min: float      # Taxa de aplicação de água pela irrigação (mm/min)
    
    # ===== FAIXA ALVO DE UMIDADE (PARA ANÁLISE) =====
    moisture_target_min: float              # Limite inferior da faixa alvo de umidade (%)
    moisture_target_max: float              # Limite superior da faixa alvo de umidade (%)


class ClimateModel:
    """Modelo de clima com temperatura senoidal e chuva estocástica"""
    
    def __init__(self, params: SimulationParameters):
        self.params = params
        
    def generate_temperature(self, t: int, hour_of_day: int) -> float:
        """
        Gera temperatura do ar com variação diária senoidal + ruído
        
        Args:
            t: passo de tempo (horas)
            hour_of_day: hora do dia (0-23)
            
        Returns:
            Temperatura em °C
        """
        p = self.params
        
        # Temperatura base senoidal
        T_base = p.T_mean + p.T_amp * np.sin(2 * np.pi * (hour_of_day - p.T_phi) / 24)
        
        # Adiciona ruído
        noise = np.random.normal(0, p.T_noise_std)
        
        return T_base + noise
    
    def generate_rainfall(self, t: int) -> float:
        """
        Gera chuva estocástica simples
        
        Args:
            t: passo de tempo (horas)
            
        Returns:
            Precipitação em mm/h
        """
        p = self.params
        
        # Evento de chuva com probabilidade p_rain
        if np.random.random() < p.p_rain:
            return np.random.uniform(p.rain_min_mm, p.rain_max_mm)
        else:
            return 0.0


class SoilModel:
    """Modelo de solo tipo bucket model para balanço hídrico"""
    
    def __init__(self, params: SimulationParameters):
        self.params = params
        self.S = params.S_max * params.S_init_fraction  # Estado inicial
        
    def calculate_ET(self, T_real: float) -> float:
        """
        Calcula evapotranspiração baseada na temperatura
        
        Args:
            T_real: Temperatura real em °C
            
        Returns:
            ET em mm/h
        """
        p = self.params
        return max(0.0, T_real - p.T_base_ET) * p.k_ET
    
    def update(self, P: float, I: float, ET: float) -> Tuple[float, float]:
        """
        Atualiza o estado do solo (balanço hídrico)
        
        Args:
            P: Precipitação (mm/h)
            I: Irrigação (mm/h)
            ET: Evapotranspiração (mm/h)
            
        Returns:
            Tuple (novo_S, drenagem)
        """
        p = self.params
        
        # Balanço preliminar
        S_temp = self.S + P + I - ET
        
        # Calcula drenagem se exceder capacidade
        drainage = 0.0
        if S_temp > p.S_max:
            drainage = S_temp - p.S_max
            S_temp = p.S_max
        
        # Garante não-negatividade
        S_temp = max(0.0, S_temp)
        
        # Atualiza estado
        self.S = S_temp
        
        return self.S, drainage
    
    def get_moisture_percentage(self) -> float:
        """
        Retorna umidade relativa do solo em %
        
        Returns:
            Umidade em % da capacidade
        """
        return 100.0 * self.S / self.params.S_max


class VirtualSensors:
    """Sensores virtuais com ruído e quantização"""
    
    def __init__(self, params: SimulationParameters):
        self.params = params
        
    def measure_temperature(self, T_real: float) -> float:
        """
        Sensor de temperatura com ruído
        
        Args:
            T_real: Temperatura real em °C
            
        Returns:
            Medição com ruído e quantização
        """
        noise = np.random.normal(0, self.params.T_sensor_noise_std)
        T_measured = T_real + noise
        return round(T_measured, 1)
    
    def measure_moisture(self, moisture_real: float) -> float:
        """
        Sensor de umidade do solo com ruído
        
        Args:
            moisture_real: Umidade real em %
            
        Returns:
            Medição com ruído, quantização e saturação
        """
        noise = np.random.normal(0, self.params.moisture_sensor_noise_std)
        moisture_measured = moisture_real + noise
        
        # Saturação [0, 100]
        moisture_measured = np.clip(moisture_measured, 0.0, 100.0)
        
        return round(moisture_measured, 1)


class FuzzyController:
    """Controlador nebuloso Mamdani para irrigação"""
    
    def __init__(self, params: SimulationParameters):
        self.params = params
        self._build_fuzzy_system()
        
    def _build_fuzzy_system(self):
        """Constrói o sistema fuzzy completo"""
        
        # ===== UNIVERSOS DE DISCURSO =====
        self.moisture = ctrl.Antecedent(np.arange(0, 101, 1), 'moisture')
        self.temperature = ctrl.Antecedent(np.arange(10, 46, 1), 'temperature')
        self.irrigation_duration = ctrl.Consequent(np.arange(0, 31, 1), 'irrigation_duration')
        
        # ===== CONJUNTOS FUZZY - UMIDADE =====
        # Ajustados para serem mais sensíveis à faixa alvo (40-70%)
        self.moisture['VeryDry'] = fuzz.trapmf(self.moisture.universe, [0, 0, 15, 30])
        self.moisture['Dry'] = fuzz.trimf(self.moisture.universe, [20, 35, 50])
        self.moisture['Ideal'] = fuzz.trimf(self.moisture.universe, [40, 55, 70])
        self.moisture['Wet'] = fuzz.trimf(self.moisture.universe, [60, 75, 90])
        self.moisture['VeryWet'] = fuzz.trapmf(self.moisture.universe, [80, 90, 100, 100])
        
        # ===== CONJUNTOS FUZZY - TEMPERATURA =====
        self.temperature['Low'] = fuzz.trapmf(self.temperature.universe, [10, 10, 16, 20])
        self.temperature['Medium'] = fuzz.trimf(self.temperature.universe, [18, 24, 30])
        self.temperature['High'] = fuzz.trapmf(self.temperature.universe, [28, 34, 45, 45])
        
        # ===== CONJUNTOS FUZZY - DURAÇÃO DE IRRIGAÇÃO =====
        self.irrigation_duration['None'] = fuzz.trapmf(self.irrigation_duration.universe, [0, 0, 0.5, 2])
        self.irrigation_duration['VeryShort'] = fuzz.trimf(self.irrigation_duration.universe, [1, 4, 8])
        self.irrigation_duration['Short'] = fuzz.trimf(self.irrigation_duration.universe, [6, 10, 15])
        self.irrigation_duration['Medium'] = fuzz.trimf(self.irrigation_duration.universe, [12, 17, 22])
        self.irrigation_duration['Long'] = fuzz.trapmf(self.irrigation_duration.universe, [20, 25, 30, 30])
        
        # ===== BASE DE REGRAS =====
        # Regras mais granulares para manter umidade na faixa alvo (40-70%)
        rules = []
        
        # Umidade muito seca (< 30%) - IRRIGAR BASTANTE
        rules.append(ctrl.Rule(self.moisture['VeryDry'] & self.temperature['High'], 
                              self.irrigation_duration['Long']))
        rules.append(ctrl.Rule(self.moisture['VeryDry'] & self.temperature['Medium'], 
                              self.irrigation_duration['Medium']))
        rules.append(ctrl.Rule(self.moisture['VeryDry'] & self.temperature['Low'], 
                              self.irrigation_duration['Short']))
        
        # Umidade seca (30-50%) - IRRIGAR MODERADAMENTE
        rules.append(ctrl.Rule(self.moisture['Dry'] & self.temperature['High'], 
                              self.irrigation_duration['Medium']))
        rules.append(ctrl.Rule(self.moisture['Dry'] & self.temperature['Medium'], 
                              self.irrigation_duration['Short']))
        rules.append(ctrl.Rule(self.moisture['Dry'] & self.temperature['Low'], 
                              self.irrigation_duration['VeryShort']))
        
        # Umidade ideal (40-70%) - NÃO IRRIGAR (manter)
        rules.append(ctrl.Rule(self.moisture['Ideal'] & self.temperature['High'], 
                              self.irrigation_duration['None']))
        rules.append(ctrl.Rule(self.moisture['Ideal'] & self.temperature['Medium'], 
                              self.irrigation_duration['None']))
        rules.append(ctrl.Rule(self.moisture['Ideal'] & self.temperature['Low'], 
                              self.irrigation_duration['None']))
        
        # Umidade alta (60-90%) - NÃO IRRIGAR
        rules.append(ctrl.Rule(self.moisture['Wet'] & self.temperature['High'], 
                              self.irrigation_duration['None']))
        rules.append(ctrl.Rule(self.moisture['Wet'] & self.temperature['Medium'], 
                              self.irrigation_duration['None']))
        rules.append(ctrl.Rule(self.moisture['Wet'] & self.temperature['Low'], 
                              self.irrigation_duration['None']))
        
        # Umidade muito alta (> 80%) - DEFINITIVAMENTE NÃO IRRIGAR
        rules.append(ctrl.Rule(self.moisture['VeryWet'], self.irrigation_duration['None']))
        
        # ===== SISTEMA DE CONTROLE =====
        self.control_system = ctrl.ControlSystem(rules)
        self.controller = ctrl.ControlSystemSimulation(self.control_system)
        
    def compute(self, moisture_sensor: float, T_sensor: float) -> float:
        """
        Computa a duração de irrigação usando lógica fuzzy
        
        Args:
            moisture_sensor: Umidade medida em %
            T_sensor: Temperatura medida em °C
            
        Returns:
            Duração de irrigação em minutos
        """
        # Define entradas
        self.controller.input['moisture'] = moisture_sensor
        self.controller.input['temperature'] = T_sensor
        
        # Computa saída
        self.controller.compute()
        
        return self.controller.output['irrigation_duration']
    
    def duration_to_water_mm(self, duration_minutes: float) -> float:
        """
        Converte duração de irrigação para água aplicada
        
        Args:
            duration_minutes: Duração em minutos
            
        Returns:
            Água aplicada em mm
        """
        return duration_minutes * self.params.application_rate_mm_per_min


def run_simulation(params: SimulationParameters) -> pd.DataFrame:
    """
    Executa a simulação completa do sistema de irrigação
    
    Args:
        params: Parâmetros da simulação
        
    Returns:
        DataFrame com todos os resultados da simulação
    """
    
    # Inicialização
    n_steps = int(params.n_days * 24)
    
    # Modelos
    climate = ClimateModel(params)
    soil = SoilModel(params)
    sensors = VirtualSensors(params)
    controller = FuzzyController(params)
    
    # Arrays para armazenar resultados
    results = {
        'time_h': np.zeros(n_steps),
        'day': np.zeros(n_steps, dtype=int),
        'hour': np.zeros(n_steps, dtype=int),
        'T_real': np.zeros(n_steps),
        'P_real': np.zeros(n_steps),
        'ET': np.zeros(n_steps),
        'S': np.zeros(n_steps),
        'moisture_real': np.zeros(n_steps),
        'drainage': np.zeros(n_steps),
        'T_sensor': np.zeros(n_steps),
        'moisture_sensor': np.zeros(n_steps),
        'irrigation_duration': np.zeros(n_steps),
        'irrigation_mm': np.zeros(n_steps),
    }
    
    # Loop principal de simulação
    for t in range(n_steps):
        # Índices de tempo
        day_index = t // 24
        hour_of_day = t % 24
        
        results['time_h'][t] = t
        results['day'][t] = day_index
        results['hour'][t] = hour_of_day
        
        # ===== CLIMA =====
        T_real = climate.generate_temperature(t, hour_of_day)
        P_real = climate.generate_rainfall(t)
        
        results['T_real'][t] = T_real
        results['P_real'][t] = P_real
        
        # ===== EVAPOTRANSPIRAÇÃO =====
        ET = soil.calculate_ET(T_real)
        results['ET'][t] = ET
        
        # ===== IRRIGAÇÃO DO PASSO ANTERIOR =====
        # CRÍTICO: A irrigação calculada em t-1 afeta o solo em t
        # Isso evita que a irrigação cause efeito instantâneo
        I = results['irrigation_mm'][t-1] if t > 0 else 0.0
        
        # ===== ATUALIZAÇÃO DO SOLO =====
        S, drainage = soil.update(P_real, I, ET)
        moisture_real = soil.get_moisture_percentage()
        
        results['S'][t] = S
        results['moisture_real'][t] = moisture_real
        results['drainage'][t] = drainage
        
        # ===== MEDIÇÕES DOS SENSORES =====
        T_sensor = sensors.measure_temperature(T_real)
        moisture_sensor = sensors.measure_moisture(moisture_real)
        
        results['T_sensor'][t] = T_sensor
        results['moisture_sensor'][t] = moisture_sensor
        
        # ===== CONTROLADOR FUZZY =====
        # Calcula irrigação baseada no estado ATUAL (será aplicada no próximo passo)
        irrigation_duration = controller.compute(moisture_sensor, T_sensor)
        irrigation_mm = controller.duration_to_water_mm(irrigation_duration)
        
        results['irrigation_duration'][t] = irrigation_duration
        results['irrigation_mm'][t] = irrigation_mm
    
    # Converte para DataFrame
    df = pd.DataFrame(results)
    
    return df


def analyze_performance(df: pd.DataFrame, params: SimulationParameters) -> Dict:
    """
    Analisa o desempenho do sistema de irrigação
    
    Args:
        df: DataFrame com resultados da simulação
        params: Parâmetros da simulação
        
    Returns:
        Dicionário com métricas de desempenho
    """
    
    # Faixa alvo
    in_target = ((df['moisture_real'] >= params.moisture_target_min) & 
                 (df['moisture_real'] <= params.moisture_target_max))
    
    pct_in_target = 100 * in_target.sum() / len(df)
    
    # Estatísticas de umidade
    moisture_stats = {
        'mean': df['moisture_real'].mean(),
        'std': df['moisture_real'].std(),
        'min': df['moisture_real'].min(),
        'max': df['moisture_real'].max(),
    }
    
    # Estatísticas de temperatura
    temp_stats = {
        'mean': df['T_real'].mean(),
        'std': df['T_real'].std(),
        'min': df['T_real'].min(),
        'max': df['T_real'].max(),
    }
    
    # Estatísticas de irrigação
    irrigation_stats = {
        'total_mm': df['irrigation_mm'].sum(),
        'mean_mm_per_day': df['irrigation_mm'].sum() / params.n_days,
        'total_duration_hours': df['irrigation_duration'].sum() / 60,
        'events': (df['irrigation_duration'] > 0).sum(),
    }
    
    # Estatísticas de chuva
    rain_stats = {
        'total_mm': df['P_real'].sum(),
        'events': (df['P_real'] > 0).sum(),
    }
    
    # Estatísticas de ET
    et_stats = {
        'total_mm': df['ET'].sum(),
        'mean_mm_per_day': df['ET'].sum() / params.n_days,
    }
    
    # Balanço hídrico total
    water_balance = {
        'input_rain_mm': df['P_real'].sum(),
        'input_irrigation_mm': df['irrigation_mm'].sum(),
        'output_ET_mm': df['ET'].sum(),
        'drainage_mm': df['drainage'].sum(),
        'storage_change_mm': df['S'].iloc[-1] - df['S'].iloc[0],
    }
    
    metrics = {
        'pct_in_target': pct_in_target,
        'moisture_stats': moisture_stats,
        'temp_stats': temp_stats,
        'irrigation_stats': irrigation_stats,
        'rain_stats': rain_stats,
        'et_stats': et_stats,
        'water_balance': water_balance,
    }
    
    return metrics


def print_report(metrics: Dict, params: SimulationParameters):
    """
    Imprime relatório de desempenho no console
    
    Args:
        metrics: Métricas calculadas
        params: Parâmetros da simulação
    """
    
    print("=" * 70)
    print("RELATÓRIO DE DESEMPENHO - SISTEMA DE IRRIGAÇÃO FUZZY")
    print("=" * 70)
    print(f"\nPeríodo de simulação: {params.n_days} dias ({params.n_days * 24} horas)")
    print(f"Faixa alvo de umidade: {params.moisture_target_min:.1f}% - {params.moisture_target_max:.1f}%")
    
    print("\n" + "-" * 70)
    print("DESEMPENHO DO CONTROLE")
    print("-" * 70)
    print(f"Tempo na faixa alvo: {metrics['pct_in_target']:.1f}%")
    
    print("\n" + "-" * 70)
    print("ESTATÍSTICAS DE UMIDADE DO SOLO")
    print("-" * 70)
    ms = metrics['moisture_stats']
    print(f"Média: {ms['mean']:.1f}%")
    print(f"Desvio padrão: {ms['std']:.1f}%")
    print(f"Mínima: {ms['min']:.1f}%")
    print(f"Máxima: {ms['max']:.1f}%")
    
    print("\n" + "-" * 70)
    print("ESTATÍSTICAS DE TEMPERATURA")
    print("-" * 70)
    ts = metrics['temp_stats']
    print(f"Média: {ts['mean']:.1f}°C")
    print(f"Mínima: {ts['min']:.1f}°C")
    print(f"Máxima: {ts['max']:.1f}°C")
    
    print("\n" + "-" * 70)
    print("ESTATÍSTICAS DE IRRIGAÇÃO")
    print("-" * 70)
    irr = metrics['irrigation_stats']
    print(f"Total aplicado: {irr['total_mm']:.1f} mm")
    print(f"Média por dia: {irr['mean_mm_per_day']:.1f} mm/dia")
    print(f"Total de horas de irrigação: {irr['total_duration_hours']:.1f} h")
    print(f"Número de eventos: {irr['events']}")
    
    print("\n" + "-" * 70)
    print("ESTATÍSTICAS DE CHUVA")
    print("-" * 70)
    rain = metrics['rain_stats']
    print(f"Total: {rain['total_mm']:.1f} mm")
    print(f"Número de eventos: {rain['events']}")
    
    print("\n" + "-" * 70)
    print("ESTATÍSTICAS DE EVAPOTRANSPIRAÇÃO")
    print("-" * 70)
    et = metrics['et_stats']
    print(f"Total: {et['total_mm']:.1f} mm")
    print(f"Média por dia: {et['mean_mm_per_day']:.1f} mm/dia")
    
    print("\n" + "-" * 70)
    print("BALANÇO HÍDRICO")
    print("-" * 70)
    wb = metrics['water_balance']
    print(f"Entrada - Chuva: {wb['input_rain_mm']:.1f} mm")
    print(f"Entrada - Irrigação: {wb['input_irrigation_mm']:.1f} mm")
    print(f"Saída - ET: {wb['output_ET_mm']:.1f} mm")
    print(f"Saída - Drenagem: {wb['drainage_mm']:.1f} mm")
    print(f"Variação no armazenamento: {wb['storage_change_mm']:.1f} mm")
    
    input_total = wb['input_rain_mm'] + wb['input_irrigation_mm']
    output_total = wb['output_ET_mm'] + wb['drainage_mm']
    balance_error = input_total - output_total - wb['storage_change_mm']
    print(f"\nErro de balanço: {balance_error:.2f} mm (deve ser ~0)")
    
    print("\n" + "=" * 70)


def plot_fuzzy_sets(controller: FuzzyController):
    """
    Gera visualizações dos conjuntos fuzzy e suas funções de pertinência
    
    Args:
        controller: Controlador fuzzy configurado
    """
    
    # Desabilitar visualização automática individual
    plt.ioff()
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle('Funções de Pertinência - Sistema Fuzzy Mamdani', 
                 fontsize=16, fontweight='bold')
    
    # ===== GRÁFICO 1: UMIDADE DO SOLO =====
    ax1 = axes[0]
    for label in controller.moisture.terms:
        mf = controller.moisture[label].mf
        ax1.plot(controller.moisture.universe, mf, linewidth=2, label=label)
    ax1.set_xlabel('Umidade do Solo (%)', fontweight='bold')
    ax1.set_ylabel('Grau de Pertinência', fontweight='bold')
    ax1.set_title('Conjuntos Fuzzy - Umidade do Solo')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([-0.05, 1.05])
    
    # ===== GRÁFICO 2: TEMPERATURA =====
    ax2 = axes[1]
    for label in controller.temperature.terms:
        mf = controller.temperature[label].mf
        ax2.plot(controller.temperature.universe, mf, linewidth=2, label=label)
    ax2.set_xlabel('Temperatura (°C)', fontweight='bold')
    ax2.set_ylabel('Grau de Pertinência', fontweight='bold')
    ax2.set_title('Conjuntos Fuzzy - Temperatura')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([-0.05, 1.05])
    
    # ===== GRÁFICO 3: DURAÇÃO DE IRRIGAÇÃO =====
    ax3 = axes[2]
    for label in controller.irrigation_duration.terms:
        mf = controller.irrigation_duration[label].mf
        ax3.plot(controller.irrigation_duration.universe, mf, linewidth=2, label=label)
    ax3.set_xlabel('Duração de Irrigação (minutos)', fontweight='bold')
    ax3.set_ylabel('Grau de Pertinência', fontweight='bold')
    ax3.set_title('Conjuntos Fuzzy - Duração de Irrigação (Saída)')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([-0.05, 1.05])
    
    plt.tight_layout()
    plt.savefig('fuzzy_membership_functions.png', dpi=300, bbox_inches='tight')
    print("\n✓ Funções de pertinência salvas em 'fuzzy_membership_functions.png'")
    plt.close(fig)
    
    # Reabilitar visualização
    plt.ion()


def plot_fuzzy_surface(controller: FuzzyController, params: SimulationParameters):
    """
    Gera superfície 3D de controle mostrando a relação entre entradas e saída
    
    Args:
        controller: Controlador fuzzy configurado
        params: Parâmetros da simulação
    """
    
    # Criar grade de valores
    moisture_range = np.arange(0, 101, 5)
    temp_range = np.arange(15, 41, 2)
    
    # Matriz para armazenar saídas
    output = np.zeros((len(temp_range), len(moisture_range)))
    
    print("\n⏳ Calculando superfície de controle fuzzy...")
    
    # Calcular saída para cada combinação
    for i, temp in enumerate(temp_range):
        for j, moisture in enumerate(moisture_range):
            try:
                controller.controller.input['moisture'] = moisture
                controller.controller.input['temperature'] = temp
                controller.controller.compute()
                output[i, j] = controller.controller.output['irrigation_duration']
            except:
                output[i, j] = 0.0
    
    # Criar gráfico 3D
    fig = plt.figure(figsize=(14, 10))
    
    # Subplot 1: Superfície 3D
    ax1 = fig.add_subplot(121, projection='3d')
    
    X, Y = np.meshgrid(moisture_range, temp_range)
    surf = ax1.plot_surface(X, Y, output, cmap='viridis', 
                            edgecolor='none', alpha=0.9)
    
    ax1.set_xlabel('Umidade do Solo (%)', fontweight='bold', labelpad=10)
    ax1.set_ylabel('Temperatura (°C)', fontweight='bold', labelpad=10)
    ax1.set_zlabel('Duração Irrigação (min)', fontweight='bold', labelpad=10)
    ax1.set_title('Superfície de Controle Fuzzy 3D', fontweight='bold', pad=20)
    
    fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=5)
    
    # Subplot 2: Mapa de contorno
    ax2 = fig.add_subplot(122)
    
    contour = ax2.contourf(X, Y, output, levels=20, cmap='viridis')
    contour_lines = ax2.contour(X, Y, output, levels=10, colors='white', 
                                linewidths=0.5, alpha=0.4)
    ax2.clabel(contour_lines, inline=True, fontsize=8)
    
    # Adicionar faixa alvo
    ax2.axvline(x=params.moisture_target_min, color='red', linestyle='--', 
                linewidth=2, alpha=0.7, label=f'Faixa Alvo: {params.moisture_target_min}-{params.moisture_target_max}%')
    ax2.axvline(x=params.moisture_target_max, color='red', linestyle='--', 
                linewidth=2, alpha=0.7)
    
    ax2.set_xlabel('Umidade do Solo (%)', fontweight='bold')
    ax2.set_ylabel('Temperatura (°C)', fontweight='bold')
    ax2.set_title('Mapa de Contorno - Duração de Irrigação', fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    fig.colorbar(contour, ax=ax2, label='Duração (minutos)')
    
    plt.tight_layout()
    plt.savefig('fuzzy_control_surface.png', dpi=300, bbox_inches='tight')
    print("✓ Superfície de controle salva em 'fuzzy_control_surface.png'")
    plt.close(fig)


def plot_results(df: pd.DataFrame, params: SimulationParameters, metrics: Dict):
    """
    Gera visualizações dos resultados da simulação
    
    Args:
        df: DataFrame com resultados
        params: Parâmetros da simulação
        metrics: Métricas calculadas
    """
    
    # Conversão de tempo para dias
    time_days = df['time_h'] / 24
    
    # Criar figura com subplots
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    fig.suptitle('Sistema de Irrigação Controlada por Lógica Fuzzy', 
                 fontsize=16, fontweight='bold')
    
    # ===== GRÁFICO 1: UMIDADE DO SOLO =====
    ax1 = axes[0]
    ax1.plot(time_days, df['moisture_real'], 'b-', linewidth=1.5, label='Umidade Real')
    ax1.plot(time_days, df['moisture_sensor'], 'b:', linewidth=1, alpha=0.6, label='Medida pelo Sensor')
    
    # Faixa alvo
    ax1.axhline(y=params.moisture_target_min, color='g', linestyle='--', linewidth=1, alpha=0.7)
    ax1.axhline(y=params.moisture_target_max, color='g', linestyle='--', linewidth=1, alpha=0.7)
    ax1.fill_between(time_days, params.moisture_target_min, params.moisture_target_max, 
                     color='green', alpha=0.1, label='Faixa Alvo')
    
    ax1.set_ylabel('Umidade do Solo (%)', fontweight='bold')
    ax1.set_title(f'Umidade do Solo - Tempo na faixa alvo: {metrics["pct_in_target"]:.1f}%')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, params.n_days])
    ax1.set_ylim([0, 100])
    
    # ===== GRÁFICO 2: TEMPERATURA =====
    ax2 = axes[1]
    ax2.plot(time_days, df['T_real'], 'r-', linewidth=1.5, label='Temperatura Real')
    ax2.plot(time_days, df['T_sensor'], 'r:', linewidth=1, alpha=0.6, label='Medida pelo Sensor')
    
    ax2.set_ylabel('Temperatura (°C)', fontweight='bold')
    ax2.set_title('Temperatura do Ar')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, params.n_days])
    
    # ===== GRÁFICO 3: IRRIGAÇÃO =====
    ax3 = axes[2]
    
    # Usar bar plot para irrigação
    ax3.bar(time_days, df['irrigation_duration'], width=1/24, color='dodgerblue', 
            alpha=0.7, label='Duração de Irrigação')
    
    ax3.set_ylabel('Duração (minutos)', fontweight='bold')
    ax3.set_title(f'Comando de Irrigação - Total: {metrics["irrigation_stats"]["total_mm"]:.1f} mm')
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_xlim([0, params.n_days])
    
    # ===== GRÁFICO 4: BALANÇO HÍDRICO =====
    ax4 = axes[3]
    
    # Criar eixo secundário para S
    ax4_twin = ax4.twinx()
    
    # Plotar componentes do balanço
    ax4.bar(time_days, df['P_real'], width=1/24, color='steelblue', 
            alpha=0.6, label='Chuva')
    ax4.bar(time_days, df['irrigation_mm'], width=1/24, color='dodgerblue', 
            alpha=0.8, label='Irrigação', bottom=df['P_real'])
    ax4.plot(time_days, df['ET'], 'r-', linewidth=1.5, alpha=0.7, label='ET')
    
    # Plotar armazenamento no eixo secundário
    ax4_twin.plot(time_days, df['S'], 'g-', linewidth=2, label='Armazenamento (S)')
    
    ax4.set_xlabel('Tempo (dias)', fontweight='bold')
    ax4.set_ylabel('Fluxos (mm/h)', fontweight='bold')
    ax4_twin.set_ylabel('Armazenamento (mm)', fontweight='bold', color='g')
    ax4_twin.tick_params(axis='y', labelcolor='g')
    ax4.set_title('Balanço Hídrico')
    
    # Legendas
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim([0, params.n_days])
    
    plt.tight_layout()
    plt.savefig('irrigation_simulation_results.png', dpi=300, bbox_inches='tight')
    print("\n✓ Gráficos salvos em 'irrigation_simulation_results.png'")
    plt.close(fig)


def main():
    """Função principal - exemplo de uso do sistema"""
    
    print("\n" + "=" * 70)
    print("SISTEMA DE SIMULAÇÃO DE IRRIGAÇÃO FUZZY")
    print("=" * 70)
    
    # Configurar parâmetros (todos em um único lugar)
    params = SimulationParameters(
        # ===== PARÂMETROS DE TEMPO =====
        n_days=60,                          # Número de dias de simulação
        dt_hours=1.0,                       # Passo de tempo (horas)
        
        # ===== PARÂMETROS DE CLIMA - TEMPERATURA =====
        T_mean=24.0,                        # Temperatura média (°C)
        T_amp=8.0,                          # Amplitude de variação diária (°C)
        T_phi=8.0,                          # Fase (hora do pico de temperatura)
        T_noise_std=0.5,                    # Ruído do sensor de temperatura (°C)
        
        # ===== PARÂMETROS DE CLIMA - CHUVA =====
        p_rain=0.01,                        # Probabilidade de chuva por hora
        rain_min_mm=1.0,                    # Chuva mínima quando chove (mm)
        rain_max_mm=5.0,                   # Chuva máxima quando chove (mm)
        
        # ===== PARÂMETROS DO SOLO =====
        S_max=150.0,                        # Capacidade máxima de água no solo (mm)
        S_init_fraction=0.40,               # Fração inicial de umidade (0-1)
        T_base_ET=5.0,                      # Temperatura base para ET (°C)
        k_ET=0.020,                         # Coeficiente de evapotranspiração
        
        # ===== PARÂMETROS DOS SENSORES =====
        T_sensor_noise_std=0.3,             # Ruído do sensor de temperatura (°C)
        moisture_sensor_noise_std=1.0,      # Ruído do sensor de umidade (%)
        
        # ===== PARÂMETROS DO CONTROLADOR =====
        application_rate_mm_per_min=0.15,   # Taxa de aplicação de água (mm/min)
        
        # ===== FAIXA ALVO DE UMIDADE (PARA ANÁLISE) =====
        moisture_target_min=40.0,           # Umidade mínima desejada (%)
        moisture_target_max=70.0,           # Umidade máxima desejada (%)
    )
    
    print(f"\n{'='*70}")
    print("PARÂMETROS DA SIMULAÇÃO (valores sendo utilizados)")
    print(f"{'='*70}")
    print(f"\n📅 TEMPO:")
    print(f"  • Período: {params.n_days} dias")
    print(f"  • Passo de tempo: {params.dt_hours} hora(s)")
    
    print(f"\n🌡️  CLIMA:")
    print(f"  • Temperatura média: {params.T_mean}°C")
    print(f"  • Amplitude térmica: ±{params.T_amp}°C")
    print(f"  • Probabilidade de chuva: {params.p_rain*100:.1f}% por hora")
    print(f"  • Chuva: {params.rain_min_mm}-{params.rain_max_mm} mm quando chove")
    
    print(f"\n🌱 SOLO:")
    print(f"  • Capacidade máxima: {params.S_max} mm")
    print(f"  • Umidade inicial: {params.S_init_fraction*100:.1f}%")
    print(f"  • Coeficiente ET: {params.k_ET}")
    
    print(f"\n💧 IRRIGAÇÃO:")
    print(f"  • Taxa de aplicação: {params.application_rate_mm_per_min} mm/min")
    print(f"  • Duração máxima: 30 min/hora")
    print(f"  • Aplicação máxima: {params.application_rate_mm_per_min * 30:.1f} mm/hora")
    
    print(f"\n🎯 FAIXA ALVO:")
    print(f"  • Umidade desejada: {params.moisture_target_min}% - {params.moisture_target_max}%")
    
    print(f"\n📊 SENSORES:")
    print(f"  • Ruído temp.: ±{params.T_sensor_noise_std}°C")
    print(f"  • Ruído umidade: ±{params.moisture_sensor_noise_std}%")
    print(f"{'='*70}")
    
    # Executar simulação
    print("\n⏳ Executando simulação...")
    np.random.seed(42)  # Para reprodutibilidade
    df = run_simulation(params)
    print("✓ Simulação concluída!")
    
    # Analisar desempenho
    print("\n⏳ Analisando desempenho...")
    metrics = analyze_performance(df, params)
    
    # Imprimir relatório
    print_report(metrics, params)
    
    # Gerar visualizações dos conjuntos fuzzy
    print("\n⏳ Gerando visualizações dos conjuntos fuzzy...")
    fuzzy_controller = FuzzyController(params)
    plot_fuzzy_sets(fuzzy_controller)
    
    # Gerar superfície de controle
    print("\n⏳ Gerando superfície de controle fuzzy...")
    plot_fuzzy_surface(fuzzy_controller, params)
    
    # Gerar visualizações dos resultados da simulação
    print("\n⏳ Gerando visualizações dos resultados...")
    plot_results(df, params, metrics)
    
    # Salvar dados em CSV
    csv_filename = 'simulation_results.csv'
    df.to_csv(csv_filename, index=False)
    print(f"\n✓ Dados salvos em '{csv_filename}'")
    
    print("\n" + "=" * 70)
    print("SIMULAÇÃO COMPLETA!")
    print("=" * 70)


if __name__ == "__main__":
    main()
