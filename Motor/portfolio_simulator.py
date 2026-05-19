#!/usr/bin/env python3
# -*- coding: utf-8 --
"""
PORTFOLIO SIMULATOR & ACCUMULATOR - GRADO INSTITUCIONAL
======================================================
Módulos: MGC (Micro Oro), MCL (Micro Crudo), MNQ (Micro Nasdaq)
Lógica: Consolidación cronológica con cortafuegos global de pérdida diaria (DLL).
Métricas: High-Water Mark y Max Portfolio Trailing Drawdown institucional.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================================
# CONFIGURACIÓN DE PARÁMETROS DEL PORTFOLIO (OPTIMIZABLES)
# =========================================================================
INITIAL_BALANCE = 50000.0   # Balance inicial de la cuenta de fondeo
GLOBAL_DAILY_LOSS_LIMIT = -750.0  # Cortafuegos global diario (DLL) en USD

# Rutas estimadas a las carpetas de salida de cada optimizador individual
PATH_MGC = Path("./orb_optimization_results_MGC/oos_trades_single_config.csv")
PATH_MCL = Path("./orb_optimization_results_MCL/oos_trades_single_config.csv")
PATH_MNQ = Path("./orb_optimization_results_MNQ/oos_trades_single_config.csv")
OUTPUT_DIR = Path("./portfolio_results")

def load_and_prepare_csv(path: Path, asset_name: str) -> pd.DataFrame:
    """Carga el CSV Out-of-Sample individual y estandariza su estructura."""
    if not path.exists():
        raise FileNotFoundError(f"No se encuentra el archivo OOS para {asset_name} en: {path.resolve()}")
    
    df = pd.read_csv(path)
    df["asset"] = asset_name
    
    # Asegurar parseo correcto de tiempos para la intercalación síncrona
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["exit_time"] = pd.to_datetime(df["exit_time"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    
    return df

def main():
    print("=" * 80)
    print("INICIALIZANDO SIMULADOR DE PORTFOLIO MAESTRO (EVENT-DRIVEN)")
    print("=" * 80)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # -------------------------------------------------------------------------
    # 1. INGESTA E INTERCALACIÓN TEMPORAL (MERGE SÍNCRONO)
    # -------------------------------------------------------------------------
    print("\n[1/4] Cargando y fusionando archivos históricos Out-of-Sample...")
    try:
        df_mgc = load_and_prepare_csv(PATH_MGC, "MGC")
        df_mcl = load_and_prepare_csv(PATH_MCL, "MCL")
        df_mnq = load_and_prepare_csv(PATH_MNQ, "MNQ")
    except FileNotFoundError as e:
        print(f"❌ Error de inicialización: {e}")
        print("Asegúrate de que las rutas a los CSVs generados por los optimizadores individuales son correctas.")
        return

    # Concatenación vertical y ordenación cronológica estricta por momento de ejecución
    portfolio_events = pd.concat([df_mgc, df_mcl, df_mnq], ignore_index=True)
    portfolio_events = portfolio_events.sort_values(by="entry_time").reset_index(drop=True)
    
    print(f"  Eventos totales cargados para el portfolio: {len(portfolio_events):,}")
    print(f"  Línea temporal consolidada: {portfolio_events['entry_time'].min()} → {portfolio_events['entry_time'].max()}")

    # -------------------------------------------------------------------------
    # 2. BUCLE DIARIO Y SIMULACIÓN DEL CORTAFUEGOS GLOBAL (DLL)
    # -------------------------------------------------------------------------
    print("\n[2/4] Ejecutando simulación secuencial con protección DLL...")
    
    # Agrupamos las operaciones por fecha para resetear el cortafuegos cada nuevo día de trading
    grouped_by_day = portfolio_events.groupby("date")
    
    processed_trades = []
    current_balance = INITIAL_BALANCE
    high_water_mark = INITIAL_BALANCE
    max_drawdown_usd = 0.0
    max_drawdown_pct = 0.0
    
    # Historial para las curvas de equidad
    equity_curve_time = []
    equity_curve_values = []
    
    for current_date, day_df in grouped_by_day:
        # Ordenar las operaciones internas del día por hora exacta de entrada
        day_trades = day_df.sort_values(by="entry_time")
        
        # Estado diario del cortafuegos
        trading_allowed_today = True
        accumulated_daily_pnl = 0.0
        
        for idx, trade in day_trades.iterrows():
            trade_dict = trade.to_dict()
            
            # Comprobación de estado del cortafuegos global
            if not trading_allowed_today:
                trade_dict["portfolio_status"] = "REJECTED_BY_DLL"
                trade_dict["portfolio_pnl_net"] = 0.0
                trade_dict["portfolio_balance"] = current_balance
                processed_trades.append(trade_dict)
                continue
            
            # Operación aprobada: se asimila el impacto financiero
            net_pnl = float(trade["pnl_net_usd"])
            trade_dict["portfolio_status"] = "ACCEPTED"
            trade_dict["portfolio_pnl_net"] = net_pnl
            
            current_balance += net_pnl
            accumulated_daily_pnl += net_pnl
            trade_dict["portfolio_balance"] = current_balance
            
            # --- CÁLCULO INSTITUTIONAL HIGH-WATER MARK & DRAWDOWN ---
            if current_balance > high_water_mark:
                high_water_mark = current_balance
                
            dd_usd = high_water_mark - current_balance
            dd_pct = (dd_usd / high_water_mark) * 100.0
            
            if dd_usd > max_drawdown_usd:
                max_drawdown_usd = dd_usd
            if dd_pct > max_drawdown_pct:
                max_drawdown_pct = dd_pct
                
            # Registro temporal para gráficos
            equity_curve_time.append(trade["entry_time"])
            equity_curve_values.append(current_balance)
            
            processed_trades.append(trade_dict)
            
            # Evaluar si la última operación cerró violando el DLL global diario
            if accumulated_daily_pnl <= GLOBAL_DAILY_LOSS_LIMIT:
                trading_allowed_today = False

    df_results = pd.DataFrame(processed_trades)

    # -------------------------------------------------------------------------
    # 3. CÓMPUTO DE MÉTRICAS AVANZADAS DEL PORTFOLIO CONSOLIDADO
    # -------------------------------------------------------------------------
    print("\n[3/4] Calculando métricas de rendimiento del Portfolio Maestro...")
    
    accepted_trades = df_results[df_results["portfolio_status"] == "ACCEPTED"]
    rejected_count = len(df_results[df_results["portfolio_status"] == "REJECTED_BY_DLL"])
    
    total_trades = len(accepted_trades)
    
    if total_trades == 0:
        print("  ⚠️ El portfolio no ejecutó ninguna operación bajo estos parámetros de riesgo.")
        return
        
    wins = accepted_trades[accepted_trades["portfolio_pnl_net"] > 0]
    losses = accepted_trades[accepted_trades["portfolio_pnl_net"] <= 0]
    
    win_rate = (len(wins) / total_trades) * 100.0 if total_trades > 0 else 0.0
    total_net_pnl = accepted_trades["portfolio_pnl_net"].sum()
    
    gross_profit = wins["portfolio_pnl_net"].sum()
    gross_loss = abs(losses["portfolio_pnl_net"].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 999.0
    expectancy = total_net_pnl / total_trades if total_trades > 0 else 0.0
    
    # Calcular días ganadores vs días perdedores
    daily_pnl_summary = accepted_trades.groupby("date")["portfolio_pnl_net"].sum()
    winning_days = len(daily_pnl_summary[daily_pnl_summary > 0])
    losing_days = len(daily_pnl_summary[daily_pnl_summary <= 0])
    
    # -------------------------------------------------------------------------
    # EXPORTACIÓN DE REPORTES Y RESULTADOS
    # -------------------------------------------------------------------------
    df_results.to_csv(OUTPUT_DIR / "portfolio_simulated_trades.csv", index=False)
    
    print("\n" + "=" * 80)
    print("REPORTE CONSOLIDADO DE LA ESTRATEGIA MAESTRA")
    print("=" * 80)
    print(f"  Balance Inicial Simulated:  ${INITIAL_BALANCE:,.2f}")
    print(f"  Balance Final Portfolio:    ${current_balance:,.2f}")
    print(f"  Retorno Neto Total (OOS):   ${total_net_pnl:,.2f}")
    print(f"  Max Trailing Drawdown ($):  ${max_drawdown_usd:,.2f}")
    print(f"  Max Trailing Drawdown (%):  {max_drawdown_pct:.2f}%")
    print("-" * 80)
    print(f"  Operaciones Totales Evaluadas: {len(df_results)}")
    print(f"  Operaciones Ejecutadas (OOS):  {total_trades}")
    print(f"  Operaciones Bloqueadas por DLL: {rejected_count}")
    print(f"  Win Rate de la Estrategia:     {win_rate:.2f}%")
    print(f"  Profit Factor Consolidado:     {profit_factor:.2f}")
    print(f"  Esperanza Matemática Promedio: ${expectancy:,.2f} por trade")
    print("-" * 80)
    print(f"  Días de Trading Ganadores:     {winning_days}")
    print(f"  Días de Trading Perdedores:    {losing_days}")
    print(f"  Días salvados por DLL Cortafuegos: {df_results.groupby('date')['portfolio_status'].apply(lambda x: 'REJECTED_BY_DLL' in x.values).sum()}")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 4. GENERADOR DE GRÁFICOS DE EQUIDAD COMPARATIVOS
    # -------------------------------------------------------------------------
    print("\n[4/4] Generando curvas de equidad comparativas...")
    
    plt.figure(figsize=(12, 6))
    
    # Curva agregada del Portfolio Maestro
    plt.plot(equity_curve_time, equity_curve_values, label="Portfolio Maestro Consolidado", color="black", linewidth=2.5)
    
    # Curvas individuales acumuladas para comparar descorrelación visual
    for asset in ["MGC", "MCL", "MNQ"]:
        asset_trades = accepted_trades[accepted_trades["asset"] == asset].copy()
        if not asset_trades.empty:
            asset_trades["cum_pnl"] = INITIAL_BALANCE + asset_trades["portfolio_pnl_net"].cumsum()
            plt.plot(asset_trades["entry_time"], asset_trades["cum_pnl"], label=f"Solo {asset} (OOS)", alpha=0.6, linestyle="--")
            
    plt.title("Curva de Equidad Consolidada vs. Estrategias Individuales (Out-of-Sample)")
    plt.xlabel("Línea Temporal de Ejecución")
    plt.ylabel("Balance de la Cuenta ($)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper left")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "portfolio_equity_curve.png", dpi=300)
    plt.close()
    
    print(f"✅ Proceso terminado con éxito. Archivos maestros en: {OUTPUT_DIR.resolve()}\n")

if __name__ == "__main__":
    main()