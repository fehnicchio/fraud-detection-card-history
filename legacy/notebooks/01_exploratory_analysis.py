# notebooks/01_exploratory_analysis.py
"""
Análise Exploratória do Dataset Credit Card Fraud.
Rode com: python notebooks/01_exploratory_analysis.py
Gera gráficos em: results/eda/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Configurações visuais
plt.style.use('seaborn-v0_8-darkgrid')
COLORS = {
    'normal':  '#2196F3',
    'fraud':   '#F44336',
    'primary': '#1e3a5f',
    'accent':  '#CC785C',
}

Path("results/eda").mkdir(parents=True, exist_ok=True)


def load_data():
    """Carrega dados brutos e processados."""
    df_raw     = pd.read_csv("data/raw/creditcard.csv")
    df_windows = pd.read_csv("data/processed/windows.csv")
    return df_raw, df_windows


def plot_class_distribution(df):
    """Gráfico 1: Distribuição de classes (Normal vs Fraude)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Pizza
    counts = df['Class'].value_counts()
    axes[0].pie(
        counts.values,
        labels=['Normal', 'Fraude'],
        colors=[COLORS['normal'], COLORS['fraud']],
        autopct='%1.3f%%',
        startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    axes[0].set_title('Distribuição de Classes', fontsize=14, fontweight='bold')

    # Barras
    bars = axes[1].bar(
        ['Normal', 'Fraude'],
        counts.values,
        color=[COLORS['normal'], COLORS['fraud']],
        edgecolor='white',
        linewidth=1.5
    )
    axes[1].set_title('Contagem por Classe', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Número de Transações')

    for bar, val in zip(bars, counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 500,
            f'{val:,}',
            ha='center', fontweight='bold'
        )

    plt.tight_layout()
    plt.savefig('results/eda/01_class_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("✅ Gráfico 1: Distribuição de classes")


def plot_transaction_volume_over_time(df_raw, df_windows):
    """Gráfico 2: Volume de transações ao longo do tempo."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    # 2a: Volume total por janela
    hours = df_windows['window_start'] / 3600
    axes[0].fill_between(hours, df_windows['tx_count'],
    alpha=0.7, color=COLORS['primary'])
    axes[0].set_title('Volume de Transações por Janela (1h)', fontweight='bold')
    axes[0].set_ylabel('Transações (normalizado)')
    axes[0].set_xlabel('Hora')

    # 2b: Fraudes ao longo do tempo
    axes[1].bar(hours, df_windows['fraud_count'],
    color=COLORS['fraud'], alpha=0.8, width=0.4)
    axes[1].set_title('Número de Fraudes por Janela', fontweight='bold')
    axes[1].set_ylabel('Fraudes')
    axes[1].set_xlabel('Hora')

    # 2c: Taxa de fraude
    axes[2].plot(hours, df_windows['fraud_rate'] * 100,
    color=COLORS['fraud'], linewidth=2, marker='o', markersize=4)
    axes[2].fill_between(hours, df_windows['fraud_rate'] * 100,
    alpha=0.3, color=COLORS['fraud'])
    axes[2].set_title('Taxa de Fraude por Janela (%)', fontweight='bold')
    axes[2].set_ylabel('Taxa de Fraude (%)')
    axes[2].set_xlabel('Hora')

    plt.tight_layout()
    plt.savefig('results/eda/02_volume_over_time.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("✅ Gráfico 2: Volume ao longo do tempo")


def plot_amount_distribution(df):
    """Gráfico 3: Distribuição dos valores das transações."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    normal = df[df['Class'] == 0]['Amount']
    fraud  = df[df['Class'] == 1]['Amount']

    # Histograma
    axes[0].hist(normal, bins=50, alpha=0.6, color=COLORS['normal'],
    label='Normal', density=True)
    axes[0].hist(fraud,  bins=50, alpha=0.6, color=COLORS['fraud'],
    label='Fraude', density=True)
    axes[0].set_title('Distribuição de Valores', fontweight='bold')
    axes[0].set_xlabel('Valor (R$)')
    axes[0].set_ylabel('Densidade')
    axes[0].legend()
    axes[0].set_xlim(0, 500)

    # Boxplot
    axes[1].boxplot(
        [normal[normal < 500], fraud[fraud < 500]],
        tick_labels=['Normal', 'Fraude'],
        patch_artist=True,
        boxprops=dict(facecolor=COLORS['normal'], alpha=0.6),
    )
    axes[1].set_title('Boxplot de Valores (até R$500)', fontweight='bold')
    axes[1].set_ylabel('Valor (R$)')

    plt.tight_layout()
    plt.savefig('results/eda/03_amount_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("✅ Gráfico 3: Distribuição de valores")


def plot_hourly_patterns(df):
    """Gráfico 4: Padrões por hora do dia."""
    df = df.copy()
    df['hour'] = (df['Time'] // 3600) % 24

    hourly = df.groupby('hour').agg(
        total=('Class', 'count'),
        frauds=('Class', 'sum'),
        fraud_rate=('Class', 'mean'),
        avg_amount=('Amount', 'mean')
    ).reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Volume por hora
    axes[0, 0].bar(hourly['hour'], hourly['total'],
    color=COLORS['primary'], alpha=0.8)
    axes[0, 0].set_title('Volume por Hora', fontweight='bold')
    axes[0, 0].set_xlabel('Hora do Dia')
    axes[0, 0].set_ylabel('Transações')

    # Fraudes por hora
    axes[0, 1].bar(hourly['hour'], hourly['frauds'],
    color=COLORS['fraud'], alpha=0.8)
    axes[0, 1].set_title('Fraudes por Hora', fontweight='bold')
    axes[0, 1].set_xlabel('Hora do Dia')
    axes[0, 1].set_ylabel('Fraudes')

    # Taxa de fraude por hora
    axes[1, 0].plot(hourly['hour'], hourly['fraud_rate'] * 100,
    color=COLORS['fraud'], marker='o', linewidth=2)
    axes[1, 0].set_title('Taxa de Fraude por Hora (%)', fontweight='bold')
    axes[1, 0].set_xlabel('Hora do Dia')
    axes[1, 0].set_ylabel('Taxa (%)')

    # Valor médio por hora
    axes[1, 1].plot(hourly['hour'], hourly['avg_amount'],
    color=COLORS['accent'], marker='s', linewidth=2)
    axes[1, 1].set_title('Valor Médio por Hora', fontweight='bold')
    axes[1, 1].set_xlabel('Hora do Dia')
    axes[1, 1].set_ylabel('Valor Médio (R$)')

    plt.suptitle('Padrões Temporais — Credit Card Fraud', fontsize=16,
    fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/eda/04_hourly_patterns.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("✅ Gráfico 4: Padrões por hora")


def plot_feature_importance(df):
    """Gráfico 5: Correlação das features PCA com fraude."""
    v_cols = [f'V{i}' for i in range(1, 29)]

    correlations = df[v_cols + ['Class']].corr()['Class'][:-1].abs()
    correlations = correlations.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 10))
    bars = ax.barh(correlations.index, correlations.values,
    color=[COLORS['fraud'] if v > 0.2 else COLORS['primary']
        for v in correlations.values], alpha=0.8)

    ax.set_title('Correlação das Features V com Fraude\n(vermelho = alta correlação)',
    fontweight='bold', fontsize=13)
    ax.set_xlabel('Correlação Absoluta com Class')
    ax.axvline(x=0.2, color='orange', linestyle='--', alpha=0.7,
    label='Threshold 0.2')
    ax.legend()

    plt.tight_layout()
    plt.savefig('results/eda/05_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("✅ Gráfico 5: Importância das features")


def plot_fraud_amount_vs_normal(df):
    """Gráfico 6: Valor médio — fraude vs normal."""
    stats = df.groupby('Class')['Amount'].agg(['mean', 'median', 'std'])
    stats.index = ['Normal', 'Fraude']

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    metrics = ['mean', 'median', 'std']
    titles  = ['Média', 'Mediana', 'Desvio Padrão']
    colors  = [[COLORS['normal'], COLORS['fraud']]] * 3

    for ax, metric, title, clrs in zip(axes, metrics, titles, colors):
        bars = ax.bar(stats.index, stats[metric],
        color=clrs, alpha=0.8, edgecolor='white')
        ax.set_title(f'{title} do Valor', fontweight='bold')
        ax.set_ylabel('Valor (R$)')
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.5,
                    f'R${bar.get_height():.2f}',
                    ha='center', fontsize=10, fontweight='bold')

    plt.suptitle('Estatísticas de Valor: Normal vs Fraude', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/eda/06_fraud_vs_normal_amount.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("✅ Gráfico 6: Valor fraude vs normal")


def print_summary(df_raw, df_windows):
    """Imprime resumo estatístico."""
    print("\n" + "="*60)
    print("  📊 RESUMO DA ANÁLISE EXPLORATÓRIA")
    print("="*60)

    print("\n📌 Dataset Bruto:")
    print(f"  Total de transações : {len(df_raw):>10,}")
    print(f"  Transações normais  : {(df_raw['Class']==0).sum():>10,}")
    print(f"  Fraudes             : {(df_raw['Class']==1).sum():>10,}")
    print(f"  Taxa de fraude      : {df_raw['Class'].mean()*100:>9.3f}%")
    print(f"  Período coberto     : {df_raw['Time'].max()/3600:.1f} horas")

    print("\n📌 Valores das Transações:")
    normal = df_raw[df_raw['Class']==0]['Amount']
    fraud  = df_raw[df_raw['Class']==1]['Amount']
    print(f"  Normal — Média : R$ {normal.mean():>8.2f}")
    print(f"  Normal — Máx   : R$ {normal.max():>8.2f}")
    print(f"  Fraude — Média : R$ {fraud.mean():>8.2f}")
    print(f"  Fraude — Máx   : R$ {fraud.max():>8.2f}")

    print("\n📌 Janelas Temporais:")
    print(f"  Total de janelas    : {len(df_windows):>10,}")
    print(f"  Janelas com fraude  : {df_windows['is_anomaly'].sum():>10,}")
    print(f"  Tx média/janela     : {df_raw['Class'].count()/len(df_windows):>10.0f}")

    # Horas com mais fraude
    df_raw2 = df_raw.copy()
    df_raw2['hour'] = (df_raw2['Time'] // 3600) % 24
    top_fraud_hours = df_raw2[df_raw2['Class']==1].groupby('hour').size()
    print(f"\n📌 Horas com mais fraudes:")
    for h, c in top_fraud_hours.nlargest(3).items():
        print(f"  Hora {int(h):02d}h: {c} fraudes")

    print("\n📌 Features mais correlacionadas com fraude:")
    v_cols = [f'V{i}' for i in range(1, 29)]
    corrs  = df_raw[v_cols + ['Class']].corr()['Class'][:-1].abs()
    for feat, corr in corrs.nlargest(5).items():
        print(f"  {feat}: {corr:.4f}")

    print("\n" + "="*60)
    print("  Gráficos salvos em: results/eda/")
    print("="*60 + "\n")


def main():
    logger.info("Iniciando análise exploratória...")

    df_raw, df_windows = load_data()

    plot_class_distribution(df_raw)
    plot_transaction_volume_over_time(df_raw, df_windows)
    plot_amount_distribution(df_raw)
    plot_hourly_patterns(df_raw)
    plot_feature_importance(df_raw)
    plot_fraud_amount_vs_normal(df_raw)

    print_summary(df_raw, df_windows)

    logger.info("✅ Análise exploratória completa!")


if __name__ == "__main__":
    main()