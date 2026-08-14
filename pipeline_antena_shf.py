"""
pipeline_antena_shf.py
======================
Pipeline completo: simulação paramétrica HFSS -> ML multi-output ->
inverse design (evolução diferencial) -> validação HFSS dos candidatos.

Estrutura
---------
  PARTE 1  -- Utilitários e conexão HFSS
  PARTE 2  -- Simulação paramétrica (grade er x a x b x d)
  PARTE 3  -- Comparação de modelos ML (benchmark, single-output)
  PARTE 4  -- ML multi-output + inverse design
  PARTE 5  -- Validação HFSS dos candidatos

Autor   : Marcos Gabriel Santos (UFPA -- Programa de Pos-Graduacao em
          Engenharia Eletrica, Doutorado em Telecomunicacoes)
Licenca : MIT (ver LICENSE)

Requisitos
----------
As Partes 2 e 5 (simulacao/validacao no HFSS) exigem uma licenca local do
ANSYS Electronics Desktop e o pacote `pyaedt`. As Partes 3 e 4 (benchmark
de modelos, treinamento multi-output e inverse design) rodam com apenas
numpy/pandas/scikit-learn/scipy e podem ser reproduzidas por qualquer
pessoa a partir dos datasets ja incluidos em `data/`, sem HFSS instalado.
"""

# =============================================================================
# IMPORTACOES
# =============================================================================
import os
import time
import logging
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.metrics import mean_absolute_error
from sklearn.inspection import permutation_importance

from scipy.optimize import differential_evolution

# =============================================================================
# CAMINHOS GLOBAIS
# =============================================================================
# O arquivo .aedt (projeto HFSS) contem uma licenca/geometria proprietaria e
# NAO e distribuido neste repositorio. Para rodar as Partes 2/5, aponte
# PROJECT_PATH para a sua propria copia local do projeto (a geometria de
# referencia esta descrita na Tabela 1 do artigo). Pode tambem ser definido
# via variavel de ambiente HFSS_PROJECT_PATH.
PROJECT_PATH = os.environ.get(
    'HFSS_PROJECT_PATH',
    os.path.join('.', 'hfss_project', 'RDRA_SHF.aedt')
)

# Diretorio base para logs, CSVs intermediarios e figuras geradas em runtime.
# Por padrao usa ./outputs (relativo ao diretorio de execucao); pode ser
# sobrescrito com a variavel de ambiente PIPELINE_BASE_DIR.
BASE_DIR      = os.environ.get('PIPELINE_BASE_DIR', os.path.join('.', 'outputs'))
LOG_PATH      = os.path.join(BASE_DIR, 'simulacao.log')
CSV_S11_SIM   = os.path.join(BASE_DIR, 's11_temp.csv')
CSV_Z11_SIM   = os.path.join(BASE_DIR, 'z11_temp.csv')
CSV_S11_VAL   = os.path.join(BASE_DIR, 's11_validacao.csv')
CSV_Z11_VAL   = os.path.join(BASE_DIR, 'z11_validacao.csv')

# Datasets versionados do artigo (ja incluidos em data/); os caminhos abaixo
# sao usados como default e podem ser sobrescritos por linha de comando.
DATASET_PATH    = os.path.join('.', 'data', 'dataset_treinamento.csv')
CANDIDATOS_PATH  = os.path.join('.', 'data', 'candidatos_inverse_design.csv')
VALIDACAO_PATH   = os.path.join('.', 'data', 'validacao_inverse_design.csv')
CONTROLE_PATH    = os.path.join(BASE_DIR, 'controle_simuladas.csv')

os.makedirs(BASE_DIR, exist_ok=True)

# =============================================================================
# PARTE 1 — UTILITÁRIOS E CONEXÃO HFSS
# =============================================================================

def configurar_log(log_path: str) -> logging.Logger:
    """Configura logger com saída em arquivo e console."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger()


def conectar_hfss(project_path: str, max_tentativas: int = 3):
    """
    Conecta ao HFSS com retry. Retorna objeto Hfss ou lança RuntimeError.

    Nota: importado aqui para evitar dependência global de pyaedt em
    máquinas sem AEDT instalado (partes 3 e 4 são puro Python/sklearn).
    """
    from pyaedt import Hfss
    for tentativa in range(1, max_tentativas + 1):
        try:
            log.info(f"Conectando ao HFSS (tentativa {tentativa})...")
            hfss = Hfss(
                projectname=project_path,
                non_graphical=False,
                new_desktop_session=True,
                close_on_exit=False
            )
            log.info(f"Conectado: {hfss.project_name} | {hfss.design_name}")
            return hfss
        except Exception as e:
            log.warning(f"Tentativa {tentativa} falhou: {e}")
            time.sleep(5)
    raise RuntimeError("Não foi possível conectar ao HFSS após 3 tentativas.")


def _deletar_reports(oModule, nomes: list[str]) -> None:
    """Deleta relatórios ignorando erros se não existirem."""
    for nome in nomes:
        try:
            oModule.DeleteReports([nome])
        except Exception:
            pass


def _vswr_from_s11_db(s11_db: float) -> float:
    """Converte S11 em dB para VSWR. Evita divisão por zero."""
    s11_lin = 10 ** (s11_db / 20.0)
    s11_lin = min(abs(s11_lin), 0.9999)
    return (1 + s11_lin) / (1 - s11_lin)


def selecionar_estrategia(n: int):
    """
    Define dinamicamente, de acordo com o tamanho do dataset (n):
      - estratégia de validação cruzada (LOO ou KFold)
      - arquitetura do MLP
      - hiperparâmetros do Random Forest
      - hiperparâmetros do Gradient Boosting

    Faixas
    ------
      n < 20        → LOO       | MLP=(32,16)          | RF/GB leves
      20 <= n < 60   → LOO       | MLP=(64,64,32)        | RF/GB médios
      60 <= n < 100  → KFold-5   | MLP=(64,64,32)        | RF/GB padrão
      n >= 100       → KFold-10  | MLP=(128,64,64,32)    | RF/GB robustos

    Retorna
    -------
    kf            : instância de LeaveOneOut() ou KFold(...)
    hidden_layers : tupla de arquitetura do MLP
    rf_params     : dict com n_estimators, max_depth, min_samples_leaf
    gb_params     : dict com n_estimators, max_depth, learning_rate, subsample
    """
    if n < 20:
        kf            = LeaveOneOut()
        hidden_layers = (32, 16)
        rf_params     = dict(n_estimators=100, max_depth=4, min_samples_leaf=3)
        gb_params     = dict(n_estimators=100, max_depth=2,
                              learning_rate=0.03, subsample=0.8)
        log.info(f"n={n} → LOO | MLP=(32,16) | RF leve | GB leve [dataset muito pequeno]")

    elif n < 60:
        kf            = LeaveOneOut()
        hidden_layers = (64, 64, 32)
        rf_params     = dict(n_estimators=150, max_depth=6, min_samples_leaf=2)
        gb_params     = dict(n_estimators=150, max_depth=3,
                              learning_rate=0.05, subsample=0.8)
        log.info(f"n={n} → LOO | MLP=(64,64,32) | RF médio | GB médio")

    elif n < 100:
        kf            = KFold(n_splits=5, shuffle=True, random_state=42)
        hidden_layers = (64, 64, 32)
        rf_params     = dict(n_estimators=200, max_depth=8, min_samples_leaf=2)
        gb_params     = dict(n_estimators=200, max_depth=3,
                              learning_rate=0.05, subsample=0.8)
        log.info(f"n={n} → KFold-5 | MLP=(64,64,32) | RF padrão | GB padrão")

    else:
        kf            = KFold(n_splits=10, shuffle=True, random_state=42)
        hidden_layers = (128, 64, 64, 32)
        rf_params     = dict(n_estimators=300, max_depth=10, min_samples_leaf=2)
        gb_params     = dict(n_estimators=300, max_depth=4,
                              learning_rate=0.05, subsample=0.8)
        log.info(f"n={n} → KFold-10 | MLP=(128,64,64,32) | RF robusto | GB robusto")

    return kf, hidden_layers, rf_params, gb_params


# =============================================================================
# PARTE 2 — SIMULAÇÃO PARAMÉTRICA
# =============================================================================

def configurar_hfss_simulacao(hfss, freq_ghz: float = 13.5):
    """Apaga setups anteriores e cria Setup1 + Sweep_dataset."""
    for s in hfss.setup_names:
        hfss.delete_setup(s)

    setup = hfss.create_setup("Setup1")
    setup.props["Frequency"]         = f"{freq_ghz}GHz"
    setup.props["MaxDeltaS"]         = 0.02
    setup.props["MaximumPasses"]     = 12
    setup.props["MinimumPasses"]     = 2
    setup.props["PercentRefinement"] = 30
    setup.update()

    for sw in hfss.get_sweeps("Setup1"):
        try:
            hfss.delete_sweep("Setup1", sw)
        except Exception:
            pass

    hfss.create_linear_count_sweep(
        setup="Setup1",
        units="GHz",
        start_frequency=11,
        stop_frequency=16,
        num_of_freq_points=201,
        name="Sweep_dataset",
        sweep_type="Interpolating",
        save_fields=False
    )

    sweep_nome = hfss.get_sweeps("Setup1")[0]
    log.info(f"Setup e Sweep configurados: {sweep_nome}")
    return sweep_nome


def exportar_s11_simulacao(oModule, sweep_nome: str,
                            csv_path: str, max_tentativas: int = 3) -> None:
    """Cria relatório S11 e exporta CSV. Lança RuntimeError após retries."""
    for tentativa in range(1, max_tentativas + 1):
        try:
            _deletar_reports(oModule, ["S11_data"])
            time.sleep(2)
            oModule.CreateReport(
                "S11_data", "Modal Solution Data", "Rectangular Plot",
                f"Setup1 : {sweep_nome}",
                ["Domain:=", "Sweep"],
                ["Freq:=", ["All"]],
                ["X Component:=", "Freq", "Y Component:=", ["dB(S(1,1))"]],
                []
            )
            oModule.ExportToFile("S11_data", csv_path, False)
            if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
                return
            raise FileNotFoundError("CSV S11 não gerado ou vazio.")
        except Exception as e:
            log.warning(f"Exportação S11 tentativa {tentativa} falhou: {e}")
            time.sleep(3)
    raise RuntimeError("Falha na exportação S11 após 3 tentativas.")


def exportar_z11_simulacao(oModule, sweep_nome: str,
                            csv_path: str, max_tentativas: int = 3) -> None:
    """Cria relatório Z11 (Re + Im) e exporta CSV."""
    for tentativa in range(1, max_tentativas + 1):
        try:
            _deletar_reports(oModule, ["Z11_data"])
            time.sleep(2)
            oModule.CreateReport(
                "Z11_data", "Modal Solution Data", "Rectangular Plot",
                f"Setup1 : {sweep_nome}",
                ["Domain:=", "Sweep"],
                ["Freq:=", ["All"]],
                ["X Component:=", "Freq",
                 "Y Component:=", ["re(Z(1,1))", "im(Z(1,1))"]],
                []
            )
            oModule.ExportToFile("Z11_data", csv_path, False)
            if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
                return
            raise FileNotFoundError("CSV Z11 não gerado ou vazio.")
        except Exception as e:
            log.warning(f"Exportação Z11 tentativa {tentativa} falhou: {e}")
            time.sleep(3)
    raise RuntimeError("Falha na exportação Z11 após 3 tentativas.")


def processar_s11(csv_path: str,
                  s11_threshold_db: float = -15.0
                  ) -> tuple[float | None, float | None, float | None, str]:
    """
    Analisa CSV de S11 e extrai f_res, s11_min e BW da ressonância principal.

    Critérios de rejeição (retornam None, None, None, motivo):
      CSV_INVALIDO      — menos de 10 pontos
      MULTIPLAS (n)     — zero ou mais de uma região abaixo do threshold
      LIMITE_SWEEP      — f_res fora de [11.2, 15.8] GHz
      S11_FRACO         — s11_min > -20 dB
      BW_ZERO           — largura de banda nula
      NAO_MONOTONICA    — curva com subidas bruscas antes do mínimo

    Parâmetros
    ----------
    s11_threshold_db : limiar para detecção de ressonância (default -15 dB).
    """
    df = pd.read_csv(csv_path, skiprows=1, header=None,
                     names=['freq_ghz', 's11_db'])

    if len(df) < 10:
        return None, None, None, "CSV_INVALIDO"

    abaixo  = df['s11_db'] <= s11_threshold_db
    regioes = []
    dentro  = False
    inicio  = 0

    for j in range(len(df)):
        if abaixo.iloc[j] and not dentro:
            inicio = j
            dentro = True
        elif not abaixo.iloc[j] and dentro:
            fim     = j - 1
            idx_min = df['s11_db'].iloc[inicio:fim + 1].idxmin()
            regioes.append({
                'f_res'  : df['freq_ghz'].iloc[idx_min],
                's11_min': df['s11_db'].iloc[idx_min],
                'bw'     : round(df['freq_ghz'].iloc[fim] -
                                 df['freq_ghz'].iloc[inicio], 4)
            })
            dentro = False

    # Última região ainda aberta ao fim do sweep
    if dentro:
        fim     = len(df) - 1
        idx_min = df['s11_db'].iloc[inicio:fim + 1].idxmin()
        regioes.append({
            'f_res'  : df['freq_ghz'].iloc[idx_min],
            's11_min': df['s11_db'].iloc[idx_min],
            'bw'     : round(df['freq_ghz'].iloc[fim] -
                             df['freq_ghz'].iloc[inicio], 4)
        })

    if len(regioes) != 1:
        return None, None, None, f"MULTIPLAS ({len(regioes)})"

    r       = regioes[0]
    f_res   = r['f_res']
    s11_res = r['s11_min']
    bw      = r['bw']

    if not (11.2 <= f_res <= 15.8):
        return None, None, None, "LIMITE_SWEEP"
    if s11_res > -20:
        return None, None, None, "S11_FRACO"
    if bw <= 0:
        return None, None, None, "BW_ZERO"

    idx_min_global = df['s11_db'].idxmin()
    trecho = df['s11_db'].iloc[:idx_min_global].values
    if len(trecho) > 1:
        subidas = np.diff(trecho)
        if len(subidas[subidas > 1.0]) > 0:
            return None, None, None, "NAO_MONOTONICA"

    return round(f_res, 4), round(s11_res, 4), round(bw, 4), "OK"


def processar_z11_vswr(f_res: float,
                        csv_z11: str, csv_s11: str
                        ) -> tuple[float, float, float]:
    """
    Extrai Re(Z11), Im(Z11) e VSWR na frequência f_res.
    Retorna (nan, nan, nan) em caso de falha.
    """
    try:
        df_z = pd.read_csv(csv_z11, skiprows=1, header=None,
                           names=['freq_ghz', 're_z11', 'im_z11'])
        idx_z  = (df_z['freq_ghz'] - f_res).abs().idxmin()
        re_z11 = round(float(df_z['re_z11'].iloc[idx_z]), 4)
        im_z11 = round(float(df_z['im_z11'].iloc[idx_z]), 4)

        df_s = pd.read_csv(csv_s11, skiprows=1, header=None,
                           names=['freq_ghz', 's11_db'])
        idx_s  = (df_s['freq_ghz'] - f_res).abs().idxmin()
        s11_db = df_s['s11_db'].iloc[idx_s]
        vswr   = round(_vswr_from_s11_db(s11_db), 4)

        return re_z11, im_z11, vswr

    except Exception as e:
        log.warning(f"Erro ao processar Z11/VSWR: {e}")
        return np.nan, np.nan, np.nan


def carregar_progresso(dataset_path: str,
                        controle_path: str
                        ) -> tuple[list, set, pd.DataFrame]:
    """
    Carrega dataset de aceitos e controle de simuladas.

    Retorna
    -------
    resultados   : lista de dicts dos pontos aceitos
    ja_simuladas : conjunto de tuplas (er, a, b, d) já processadas
    df_controle  : DataFrame de controle (todas as combinações tentadas)
    """
    if os.path.exists(dataset_path):
        df_aceitos = pd.read_csv(dataset_path)
        resultados = df_aceitos.to_dict('records')
    else:
        resultados = []

    colunas_controle = ['er', 'a_mm', 'b_mm', 'd_mm', 'qualidade', 'timestamp']

    if os.path.exists(controle_path):
        df_controle  = pd.read_csv(controle_path)
        ja_simuladas = {
            (r['er'], r['a_mm'], r['b_mm'], r['d_mm'])
            for r in df_controle.to_dict('records')
        }
    else:
        # Primeira execução: reconstrói controle a partir dos aceitos
        ja_simuladas = {
            (r['er'], r['a_mm'], r['b_mm'], r['d_mm'])
            for r in resultados
        }
        df_controle = pd.DataFrame(columns=colunas_controle)

    log.info(f"Aceitos carregados   : {len(resultados)}")
    log.info(f"Já simuladas (total) : {len(ja_simuladas)}")
    return resultados, ja_simuladas, df_controle


def salvar_progresso(resultados: list, df_controle: pd.DataFrame,
                      dataset_path: str, controle_path: str) -> None:
    pd.DataFrame(resultados).to_csv(dataset_path, index=False)
    df_controle.to_csv(controle_path, index=False)


def run_simulacao_parametrica() -> None:
    """Executa a simulação paramétrica completa no HFSS."""
    log.info("=" * 60)
    log.info("INÍCIO DA SIMULAÇÃO PARAMÉTRICA")
    log.info(f"Data/hora: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    log.info("=" * 60)

    hfss       = conectar_hfss(PROJECT_PATH)
    sweep_nome = configurar_hfss_simulacao(hfss)
    oModule    = hfss.odesign.GetModule("ReportSetup")

    # Grade paramétrica
    er_vals = [9.0, 9.2, 9.4, 9.6, 9.8, 10.0, 10.2]
    a_vals  = [9.2, 9.6, 10.0, 10.4, 10.8]
    b_vals  = [8.2, 8.4, 8.6, 8.8, 9.0, 9.2, 9.4, 9.6, 9.8]
    d_vals  = [6.4, 6.6, 6.8, 7.0, 7.2, 7.4, 7.6, 7.8, 8.0]

    combinacoes = [
        (er, a, b, d)
        for er in er_vals
        for a  in a_vals
        for b  in b_vals
        for d  in d_vals
    ]
    log.info(f"Total de combinações: {len(combinacoes)}")

    resultados, ja_simuladas, df_controle = carregar_progresso(
        DATASET_PATH, CONTROLE_PATH
    )

    aceitos    = 0
    rejeitados = 0
    erros      = 0
    rejeicoes: dict[str, int] = {}

    for i, (er, a, b, d) in enumerate(combinacoes):

        if (er, a, b, d) in ja_simuladas:
            log.info(f"[{i+1}/{len(combinacoes)}] Pulando er={er} a={a} b={b} d={d}")
            continue

        log.info(f"\n[{i+1}/{len(combinacoes)}] er={er}  a={a}mm  b={b}mm  d={d}mm")
        qualidade = "ERRO"

        try:
            hfss.materials['rutile'].permittivity = er
            hfss["a"] = f"{a}mm"
            hfss["b"] = f"{b}mm"
            hfss["d"] = f"{d}mm"

            hfss.analyze_setup("Setup1")

            exportar_s11_simulacao(oModule, sweep_nome, CSV_S11_SIM)
            exportar_z11_simulacao(oModule, sweep_nome, CSV_Z11_SIM)

            f_res, s11_res, bw, qualidade = processar_s11(CSV_S11_SIM)

            if qualidade == "OK":
                re_z11, im_z11, vswr = processar_z11_vswr(
                    f_res, CSV_Z11_SIM, CSV_S11_SIM
                )
                resultados.append({
                    'er'         : er,
                    'a_mm'       : a,
                    'b_mm'       : b,
                    'd_mm'       : d,
                    'f_res_ghz'  : f_res,
                    's11_min_db' : s11_res,
                    'bw_ghz'     : bw,
                    're_z11_ohm' : re_z11,
                    'im_z11_ohm' : im_z11,
                    'vswr'       : vswr
                })
                aceitos += 1
                log.info(
                    f"  [OK] f_res={f_res} GHz | S11={s11_res} dB | "
                    f"BW={bw} GHz | Re(Z)={re_z11} Ω | "
                    f"Im(Z)={im_z11} Ω | VSWR={vswr}"
                )
            else:
                rejeitados += 1
                rejeicoes[qualidade] = rejeicoes.get(qualidade, 0) + 1
                log.info(f"  [REJEITADO] {qualidade}")

        except Exception as e:
            qualidade = "ERRO"
            erros    += 1
            log.error(f"  ERRO: {e}")

        nova_linha = pd.DataFrame([{
            'er'       : er,
            'a_mm'     : a,
            'b_mm'     : b,
            'd_mm'     : d,
            'qualidade': qualidade,
            'timestamp': datetime.now().strftime('%H:%M:%S')
        }])
        df_controle  = pd.concat([df_controle, nova_linha], ignore_index=True)
        ja_simuladas.add((er, a, b, d))
        salvar_progresso(resultados, df_controle, DATASET_PATH, CONTROLE_PATH)

    log.info("\n" + "=" * 60)
    log.info("SIMULAÇÃO CONCLUÍDA")
    log.info("=" * 60)
    log.info(f"  Aceitos      : {aceitos}")
    log.info(f"  Rejeitados   : {rejeitados}")
    log.info(f"  Erros        : {erros}")
    log.info(f"  Total dataset: {len(resultados)}")
    log.info("\nMotivos de rejeição:")
    for motivo, count in sorted(rejeicoes.items(), key=lambda x: -x[1]):
        log.info(f"  {motivo:35s}: {count}")

    hfss.release_desktop(close_projects=False, close_desktop=False)
    log.info("HFSS liberado. Fim.")


# =============================================================================
# PARTE 3 — BENCHMARK DE MODELOS (single-output: f_res)
# =============================================================================

def run_benchmark_modelos(dataset_path: str = DATASET_PATH) -> str:
    """
    Compara MLP, Random Forest e Gradient Boost no target f_res_ghz.

    A estratégia de validação cruzada (LOO/KFold-5/KFold-10) e os
    hiperparâmetros de cada modelo são escolhidos automaticamente
    em função do tamanho do dataset (ver selecionar_estrategia()).

    Retorna o nome do melhor modelo.

    Uso: serve para justificar a escolha do modelo na Parte 4.
    SVR foi removido do benchmark — desempenho inferior a RF/MLP
    nesta faixa de features.
    """
    df = pd.read_csv(dataset_path)
    print(f"\nTotal de pontos: {len(df)}")
    print("\nEstatísticas:")
    print(df[['er', 'f_res_ghz', 's11_min_db', 'bw_ghz']].describe().round(3))
    print("\nDistribuição por er:")
    print(df.groupby('er')['f_res_ghz'].count())

    X = df[['er', 'a_mm', 'b_mm', 'd_mm']].values
    y = df['f_res_ghz'].values

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_sc     = scaler_X.fit_transform(X)
    y_sc     = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    kf, hidden_layers, rf_params, gb_params = selecionar_estrategia(len(df))

    modelos = {
        'MLP': MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            max_iter=5000,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            random_state=42
        ),
        'Random Forest': RandomForestRegressor(
            **rf_params,
            random_state=42
        ),
        'Gradient Boost': GradientBoostingRegressor(
            **gb_params,
            random_state=42
        ),
    }

    print(f"\nComparação de modelos ({kf.__class__.__name__}):")
    print("-" * 50)

    resultados_cv: dict[str, tuple[float, np.ndarray]] = {}
    for nome, modelo in modelos.items():
        y_pred = np.zeros_like(y)
        for train_idx, test_idx in kf.split(X_sc):
            modelo.fit(X_sc[train_idx], y_sc[train_idx])
            pred = modelo.predict(X_sc[test_idx])
            y_pred[test_idx] = scaler_y.inverse_transform(
                pred.reshape(-1, 1)).ravel()
        mae = mean_absolute_error(y, y_pred)
        resultados_cv[nome] = (mae, y_pred.copy())
        print(f"  {nome:20s} | MAE = {mae:.4f} GHz ({mae * 1000:.0f} MHz)")

    melhor_nome, (melhor_mae, melhor_pred) = min(
        resultados_cv.items(), key=lambda kv: kv[1][0]
    )
    print(f"\nMelhor modelo: {melhor_nome} — MAE = {melhor_mae * 1000:.0f} MHz")

    # Erro por er
    print("\nErro médio absoluto por er:")
    print("-" * 40)
    for er_val in sorted(df['er'].unique()):
        mask   = df['er'].values == er_val
        mae_er = mean_absolute_error(y[mask], melhor_pred[mask])
        print(f"  er = {er_val:4.1f} | MAE = {mae_er:.3f} GHz "
              f"({mae_er * 1000:.0f} MHz) | n={mask.sum()}")

    # Retreina e calcula importância
    melhor_modelo = modelos[melhor_nome]
    melhor_modelo.fit(X_sc, y_sc)
    perm = permutation_importance(
        melhor_modelo, X_sc, y_sc,
        n_repeats=30, random_state=42,
        scoring='neg_mean_absolute_error'
    )
    imp_rel  = perm.importances_mean / perm.importances_mean.sum()
    variaveis = ['εr', 'a', 'b', 'd']

    print(f"\nImportance of Variables (Permutation Importance — {melhor_nome}):")
    print("-" * 40)
    for var, imp in zip(variaveis, imp_rel):
        print(f"  {var:4s} | {imp:.3f}")

    # Gráficos
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    scatter = axes[0].scatter(y, melhor_pred, c=df['er'],
                               cmap='viridis', s=50, alpha=0.8)
    plt.colorbar(scatter, ax=axes[0], label='εr')
    axes[0].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=1.5)
    axes[0].set_xlabel('f_res real (GHz)')
    axes[0].set_ylabel('f_res predicted (GHz)')
    axes[0].set_title(
        f'{melhor_nome} — {kf.__class__.__name__}\n'
        f'MAE = {melhor_mae:.3f} GHz ({melhor_mae * 1000:.0f} MHz)'
    )
    axes[0].grid(True, alpha=0.3)

    cores = ['purple', 'steelblue', 'coral', 'seagreen']
    bars  = axes[1].bar(variaveis, imp_rel, color=cores)
    axes[1].set_ylabel('Relative importance')
    axes[1].set_title(
        f'Importance of Variables\n(Permutation Importance — {melhor_nome})'
    )
    for bar, val in zip(bars, imp_rel):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f'{val:.3f}', ha='center', fontsize=11
        )
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'benchmark_modelos.png'), dpi=150)
    plt.show()

    return melhor_nome


# =============================================================================
# PARTE 4 — ML MULTI-OUTPUT + INVERSE DESIGN
# =============================================================================

# Nomes e unidades dos 5 targets
TARGETS_NOMES  = ['f_res_ghz', 's11_min_db', 're_z11_ohm', 'im_z11_ohm', 'vswr']
TARGETS_UNIDS  = ['GHz',       'dB',          'Ω',          'Ω',          '']

# Pesos do objetivo combinado
W_FREQ  = 0.50
W_S11   = 0.20
W_RE_Z  = 0.15
W_IM_Z  = 0.10
W_VSWR  = 0.05


def construir_modelo_multioutput(hidden_layers: tuple = (64, 64, 32)) -> MLPRegressor:
    """Retorna instância base do MLP para o MultiOutputRegressor."""
    return MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        max_iter=5000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=50,
        random_state=42
    )


def treinar_modelo(dataset_path: str = DATASET_PATH
                   ) -> tuple[MultiOutputRegressor,
                               StandardScaler, StandardScaler,
                               pd.DataFrame]:
    """
    Treina MultiOutputRegressor(MLP) nos 5 targets, imprime acurácia
    via validação cruzada (LOO/KFold-5/KFold-10, conforme o tamanho do
    dataset) e retreina no dataset completo.

    Retorna
    -------
    modelo, scaler_X, scaler_Y, df  (para uso posterior)
    """
    df = pd.read_csv(dataset_path)
    print(f"\nTotal de pontos: {len(df)}")
    print("\nEstatísticas dos targets:")
    print(df[TARGETS_NOMES].describe().round(3))

    X = df[['er', 'a_mm', 'b_mm', 'd_mm']].values
    Y = df[TARGETS_NOMES].values

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_sc     = scaler_X.fit_transform(X)
    Y_sc     = scaler_Y.fit_transform(Y)

    kf, hidden_layers, rf_params, gb_params = selecionar_estrategia(len(df))
    modelo = MultiOutputRegressor(
        construir_modelo_multioutput(hidden_layers), n_jobs=-1
    )

    # Avaliação (LOO ou KFold, conforme o tamanho do dataset)
    print(f"\nValidação cruzada: {kf.__class__.__name__}")
    Y_pred_cv = np.zeros_like(Y)
    for train_idx, test_idx in kf.split(X_sc):
        modelo.fit(X_sc[train_idx], Y_sc[train_idx])
        pred              = modelo.predict(X_sc[test_idx])
        Y_pred_cv[test_idx] = scaler_Y.inverse_transform(pred)

    print(f"\nAcurácia por target ({kf.__class__.__name__}):")
    print("-" * 50)
    for i, (nome, unid) in enumerate(zip(TARGETS_NOMES, TARGETS_UNIDS)):
        mae = mean_absolute_error(Y[:, i], Y_pred_cv[:, i])
        extra = f" ({mae * 1000:.0f} MHz)" if nome == 'f_res_ghz' else ""
        print(f"  {nome:15s} | MAE = {mae:.4f} {unid}{extra}")

    # Retreina completo
    modelo.fit(X_sc, Y_sc)
    print("\nModelo retreinado no dataset completo.")
    return modelo, scaler_X, scaler_Y, df


def predizer(er: float, a: float, b: float, d: float,
             modelo, scaler_X, scaler_Y) -> dict:
    """Prediz os 5 targets para uma geometria (er, a, b, d)."""
    X_p   = scaler_X.transform([[er, a, b, d]])
    Y_inv = scaler_Y.inverse_transform(modelo.predict(X_p))[0]
    return {nome: val for nome, val in zip(TARGETS_NOMES, Y_inv)}


def _construir_funcao_objetivo(df: pd.DataFrame, modelo,
                                scaler_X, scaler_Y,
                                er_alvo: float, f_res_alvo: float):
    """
    Fabrica a função objetivo para differential_evolution dado um er e f_res alvo.
    Encapsula referências de normalização calculadas do dataset.
    """
    Y = df[TARGETS_NOMES].values
    freq_range = Y[:, 0].max() - Y[:, 0].min()
    s11_melhor = Y[:, 1].min()   # mais negativo → melhor
    s11_range  = abs(Y[:, 1].max() - s11_melhor)

    def objetivo(params):
        a, b, d = params
        pred    = predizer(er_alvo, a, b, d, modelo, scaler_X, scaler_Y)

        erro_freq = abs(pred['f_res_ghz'] - f_res_alvo) / freq_range
        # Normaliza S11: 0 = melhor possível, 1 = pior possível no dataset
        erro_s11  = (pred['s11_min_db'] - s11_melhor) / s11_range
        erro_re_z = abs(pred['re_z11_ohm'] - 50.0) / 50.0
        erro_im_z = abs(pred['im_z11_ohm'] - 0.0)  / 20.0
        erro_vswr = abs(pred['vswr']       - 1.0)

        return (W_FREQ * erro_freq  +
                W_S11  * erro_s11   +
                W_RE_Z * erro_re_z  +
                W_IM_Z * erro_im_z  +
                W_VSWR * erro_vswr)

    return objetivo


def inverse_design(er_alvo: float, f_res_alvo: float,
                   df: pd.DataFrame, modelo,
                   scaler_X, scaler_Y,
                   n_sugestoes: int = 5) -> pd.DataFrame:
    """
    Busca geometrias ótimas para (er_alvo, f_res_alvo) via evolução diferencial.

    Retorna DataFrame com as melhores n_sugestoes geometrias distintas,
    ordenadas pelo custo combinado (menor = melhor).
    """
    print(f"\nBuscando geometrias: er={er_alvo} | f_res={f_res_alvo} GHz")
    print(f"  Objetivos: f_res~{f_res_alvo} GHz | S11 mínimo | "
          f"Re(Z11)~50 Ω | Im(Z11)~0 Ω | VSWR~1")
    print("-" * 65)

    bounds  = [
        (df['a_mm'].min(), df['a_mm'].max()),
        (df['b_mm'].min(), df['b_mm'].max()),
        (df['d_mm'].min(), df['d_mm'].max()),
    ]
    objetivo = _construir_funcao_objetivo(
        df, modelo, scaler_X, scaler_Y, er_alvo, f_res_alvo
    )

    candidatos_raw = []
    for seed in range(n_sugestoes * 3):
        res     = differential_evolution(
            objetivo, bounds,
            seed=seed, maxiter=1000, tol=1e-6, polish=True
        )
        a, b, d = res.x
        pred    = predizer(er_alvo, a, b, d, modelo, scaler_X, scaler_Y)
        candidatos_raw.append({
            'er'      : er_alvo,
            'a_mm'    : round(a,                       3),
            'b_mm'    : round(b,                       3),
            'd_mm'    : round(d,                       3),
            'f_pred'  : round(pred['f_res_ghz'],       4),
            's11_pred': round(pred['s11_min_db'],       2),
            're_z11'  : round(pred['re_z11_ohm'],       2),
            'im_z11'  : round(pred['im_z11_ohm'],       2),
            'vswr'    : round(pred['vswr'],             3),
            'erro_mhz': round(abs(pred['f_res_ghz'] - f_res_alvo) * 1000, 1),
            'custo'   : round(res.fun,                  6)
        })

    df_raw = pd.DataFrame(candidatos_raw).sort_values('custo')

    # Remove soluções geometricamente próximas (≤ 0.05 mm em todas as dims)
    aceitos: list[dict] = []
    for _, row in df_raw.iterrows():
        duplicado = any(
            abs(row['a_mm'] - ac['a_mm']) < 0.05 and
            abs(row['b_mm'] - ac['b_mm']) < 0.05 and
            abs(row['d_mm'] - ac['d_mm']) < 0.05
            for ac in aceitos
        )
        if not duplicado:
            aceitos.append(row.to_dict())
        if len(aceitos) == n_sugestoes:
            break

    df_final = pd.DataFrame(aceitos).reset_index(drop=True)
    colunas_exib = ['er', 'a_mm', 'b_mm', 'd_mm',
                    'f_pred', 's11_pred', 're_z11', 'im_z11',
                    'vswr', 'erro_mhz']
    print(df_final[colunas_exib].to_string())
    return df_final


def run_inverse_design(f_res_alvo: float = 13.5,
                        er_alvos: list[float] | None = None,
                        dataset_path: str = DATASET_PATH,
                        n_sugestoes: int = 5) -> None:
    """
    Treina o modelo multi-output e executa inverse design para cada er_alvo.
    Salva candidatos em CANDIDATOS_PATH e imprime resumo completo.
    """
    if er_alvos is None:
        er_alvos = [9.4, 9.6, 9.8, 10.0, 10.2]

    modelo, scaler_X, scaler_Y, df = treinar_modelo(dataset_path)

    # Validação de extrapolação
    er_min, er_max = df['er'].min(), df['er'].max()
    for er in er_alvos:
        if not (er_min <= er <= er_max):
            print(f"[AVISO] er={er} fora do range [{er_min}, {er_max}] "
                  f"— extrapolação!")

    todos: list[pd.DataFrame] = []
    for er_alvo in er_alvos:
        df_tmp = inverse_design(
            er_alvo, f_res_alvo, df, modelo, scaler_X, scaler_Y, n_sugestoes
        )
        todos.append(df_tmp)

    df_candidatos = pd.concat(todos, ignore_index=True)
    colunas_saida = ['er', 'a_mm', 'b_mm', 'd_mm',
                     'f_pred', 's11_pred', 're_z11',
                     'im_z11', 'vswr', 'erro_mhz']
    df_candidatos = df_candidatos[colunas_saida]
    df_candidatos.to_csv(CANDIDATOS_PATH, index=False)

    print("\n" + "=" * 75)
    print(f"CO-DESIGN MULTI-OBJETIVO — f_res alvo = {f_res_alvo} GHz")
    print("=" * 75)
    print(df_candidatos.to_string(index=False))
    print(f"\nArquivo salvo: {CANDIDATOS_PATH}")
    print("\nValores ideais de referência:")
    print("  f_res   = alvo definido")
    print("  s11     = o mais negativo possível")
    print("  Re(Z11) = 50 Ω")
    print("  Im(Z11) = 0 Ω")
    print("  VSWR    = 1.0")
    print("\nPesos do objetivo combinado:")
    for nome, peso in zip(['frequência', 's11', 're_z11', 'im_z11', 'vswr'],
                           [W_FREQ, W_S11, W_RE_Z, W_IM_Z, W_VSWR]):
        print(f"  {nome:12s}: {peso}")


# =============================================================================
# PARTE 5 — VALIDAÇÃO HFSS DOS CANDIDATOS
# =============================================================================

def configurar_hfss_validacao(hfss, freq_ghz: float = 13.5):
    """Cria Setup_Val + Sweep_val para a etapa de validação."""
    for s in hfss.setup_names:
        hfss.delete_setup(s)

    setup = hfss.create_setup("Setup_Val")
    setup.props["Frequency"]         = f"{freq_ghz}GHz"
    setup.props["MaxDeltaS"]         = 0.02
    setup.props["MaximumPasses"]     = 12
    setup.props["MinimumPasses"]     = 2
    setup.props["PercentRefinement"] = 30
    setup.update()

    for sw in hfss.get_sweeps("Setup_Val"):
        try:
            hfss.delete_sweep("Setup_Val", sw)
        except Exception:
            pass

    hfss.create_linear_count_sweep(
        setup="Setup_Val",
        units="GHz",
        start_frequency=11,
        stop_frequency=16,
        num_of_freq_points=201,
        name="Sweep_val",
        sweep_type="Interpolating",
        save_fields=False
    )
    sweep_nome = hfss.get_sweeps("Setup_Val")[0]
    print(f"Setup de validação pronto: {sweep_nome}")
    return sweep_nome


def exportar_s11_validacao(oModule, sweep_nome: str, csv_path: str) -> None:
    _deletar_reports(oModule, ["S11_val"])
    time.sleep(1)
    oModule.CreateReport(
        "S11_val", "Modal Solution Data", "Rectangular Plot",
        f"Setup_Val : {sweep_nome}",
        ["Domain:=", "Sweep"],
        ["Freq:=", ["All"]],
        ["X Component:=", "Freq", "Y Component:=", ["dB(S(1,1))"]],
        []
    )
    oModule.ExportToFile("S11_val", csv_path, False)


def exportar_z11_validacao(oModule, sweep_nome: str, csv_path: str) -> None:
    _deletar_reports(oModule, ["Z11_val"])
    time.sleep(1)
    oModule.CreateReport(
        "Z11_val", "Modal Solution Data", "Rectangular Plot",
        f"Setup_Val : {sweep_nome}",
        ["Domain:=", "Sweep"],
        ["Freq:=", ["All"]],
        ["X Component:=", "Freq",
         "Y Component:=", ["re(Z(1,1))", "im(Z(1,1))"]],
        []
    )
    oModule.ExportToFile("Z11_val", csv_path, False)


def extrair_resultados_validacao(f_res_ref: float,
                                  csv_s11: str, csv_z11: str
                                  ) -> tuple:
    """
    Extrai f_res, s11_min, BW (-10 dB), VSWR, Re(Z11) e Im(Z11)
    do par de CSVs exportados pelo HFSS na etapa de validação.

    Retorna
    -------
    df_s11, f_res, s11_min, bw, vswr, re_z11, im_z11
    """
    df_s = pd.read_csv(csv_s11, skiprows=1, header=None,
                       names=['freq_ghz', 's11_db'])

    idx_min = df_s['s11_db'].idxmin()
    f_res   = round(float(df_s['freq_ghz'].iloc[idx_min]), 4)
    s11_min = round(float(df_s['s11_db'].iloc[idx_min]),   4)
    vswr    = round(_vswr_from_s11_db(s11_min), 4)

    # BW a -10 dB — mesma janela que cobre idx_min
    abaixo = df_s['s11_db'] <= -10.0
    dentro = False
    inicio = 0
    bw     = 0.0
    for j in range(len(df_s)):
        if abaixo.iloc[j] and not dentro:
            inicio = j
            dentro = True
        elif not abaixo.iloc[j] and dentro:
            if inicio <= idx_min <= j - 1:
                bw = round(
                    df_s['freq_ghz'].iloc[j - 1] -
                    df_s['freq_ghz'].iloc[inicio], 4
                )
            dentro = False
    # Região ainda aberta ao fim
    if dentro and inicio <= idx_min:
        bw = round(
            df_s['freq_ghz'].iloc[-1] -
            df_s['freq_ghz'].iloc[inicio], 4
        )

    # Z11 na frequência de ressonância
    try:
        df_z     = pd.read_csv(csv_z11, skiprows=1, header=None,
                                names=['freq_ghz', 're_z11', 'im_z11'])
        idx_fres = (df_z['freq_ghz'] - f_res).abs().idxmin()
        re_z11   = round(float(df_z['re_z11'].iloc[idx_fres]), 3)
        im_z11   = round(float(df_z['im_z11'].iloc[idx_fres]), 3)
    except Exception as e:
        print(f"  AVISO Z11: {e}")
        re_z11 = np.nan
        im_z11 = np.nan

    return df_s, f_res, s11_min, bw, vswr, re_z11, im_z11


def run_validacao_hfss(candidatos_path: str = CANDIDATOS_PATH) -> None:
    """
    Simula no HFSS cada candidato gerado pelo inverse design,
    compara predito vs simulado e gera gráficos S11 por er.
    """
    hfss = conectar_hfss(PROJECT_PATH)
    oModule    = hfss.odesign.GetModule("ReportSetup")
    sweep_nome = configurar_hfss_validacao(hfss)

    df_cand    = pd.read_csv(candidatos_path)
    candidatos = df_cand.to_dict('records')
    print(f"Candidatos carregados: {len(candidatos)}")
    print(df_cand.to_string(index=False))

    resultados: list[dict] = []
    curvas: list[tuple]    = []

    for i, c in enumerate(candidatos):
        print(f"\n[{i+1}/{len(candidatos)}] "
              f"er={c['er']} a={c['a_mm']} b={c['b_mm']} d={c['d_mm']}")
        print(f"  Modelo previu: f={c['f_pred']} GHz | "
              f"S11={c['s11_pred']} dB | "
              f"Re(Z11)={c['re_z11']} Ω | Im(Z11)={c['im_z11']} Ω | "
              f"VSWR={c['vswr']}")

        try:
            hfss.materials['rutile'].permittivity = c['er']
            hfss["a"] = f"{c['a_mm']}mm"
            hfss["b"] = f"{c['b_mm']}mm"
            hfss["d"] = f"{c['d_mm']}mm"
            hfss.analyze_setup("Setup_Val")

            exportar_s11_validacao(oModule, sweep_nome, CSV_S11_VAL)
            exportar_z11_validacao(oModule, sweep_nome, CSV_Z11_VAL)

            df_s11, f_res, s11_min, bw, vswr, re_z11, im_z11 = \
                extrair_resultados_validacao(c['f_pred'], CSV_S11_VAL, CSV_Z11_VAL)

            def _err(a, b):
                return np.nan if (np.isnan(a) or np.isnan(b)) else round(abs(a - b), 3)

            resultados.append({
                'er'           : c['er'],
                'a_mm'         : c['a_mm'],
                'b_mm'         : c['b_mm'],
                'd_mm'         : c['d_mm'],
                # Frequência
                'f_pred_ghz'   : c['f_pred'],
                'f_hfss_ghz'   : f_res,
                'erro_f_mhz'   : round(abs(f_res - c['f_pred']) * 1000, 1),
                # S11
                's11_pred_db'  : c['s11_pred'],
                's11_hfss_db'  : s11_min,
                'erro_s11_db'  : round(abs(s11_min - c['s11_pred']), 2),
                # Impedância
                're_z11_pred'  : c['re_z11'],
                're_z11_hfss'  : re_z11,
                'erro_rez_ohm' : _err(re_z11, c['re_z11']),
                'im_z11_pred'  : c['im_z11'],
                'im_z11_hfss'  : im_z11,
                'erro_imz_ohm' : _err(im_z11, c['im_z11']),
                # VSWR
                'vswr_pred'    : c['vswr'],
                'vswr_hfss'    : vswr,
                'erro_vswr'    : round(abs(vswr - c['vswr']), 3),
                # Extra
                'bw_ghz'       : bw,
            })

            print(f"  HFSS:  f={f_res} GHz | S11={s11_min} dB | "
                  f"Re(Z11)={re_z11} Ω | Im(Z11)={im_z11} Ω | "
                  f"VSWR={vswr} | BW={bw} GHz")

            label = (f"er={c['er']} | f={f_res} GHz "
                     f"(err={round(abs(f_res - c['f_pred'])*1000,1)} MHz) | "
                     f"S11={s11_min} dB")
            curvas.append((c['er'], c['f_pred'], label, df_s11.copy()))

        except Exception as e:
            print(f"  ERRO: {e}")

    # ------------------------------------------------------------------
    # Tabela de validação
    # ------------------------------------------------------------------
    df_val = pd.DataFrame(resultados)

    print("\n" + "=" * 80)
    print("TABELA DE VALIDAÇÃO — Inverse Design Multi-Output vs HFSS")
    print("=" * 80)

    for titulo, colunas in [
        ("Frequência",
         ['er','a_mm','b_mm','d_mm','f_pred_ghz','f_hfss_ghz','erro_f_mhz']),
        ("S11",
         ['er','s11_pred_db','s11_hfss_db','erro_s11_db']),
        ("Impedância e VSWR",
         ['er','re_z11_pred','re_z11_hfss','erro_rez_ohm',
          'im_z11_pred','im_z11_hfss','erro_imz_ohm',
          'vswr_pred','vswr_hfss','erro_vswr']),
    ]:
        print(f"\n--- {titulo} ---")
        print(df_val[colunas].to_string())

    print("\n" + "=" * 50)
    print("RESUMO GERAL DE ERROS")
    print("=" * 50)
    for col, label, fmt in [
        ('erro_f_mhz',   'Frequência ', '{:.1f} MHz'),
        ('erro_s11_db',  'S11        ', '{:.2f} dB '),
        ('erro_rez_ohm', 're(Z11)    ', '{:.2f} Ω  '),
        ('erro_imz_ohm', 'im(Z11)    ', '{:.2f} Ω  '),
        ('erro_vswr',    'VSWR       ', '{:.3f}    '),
    ]:
        vals = df_val[col].dropna()
        mae  = fmt.format(vals.mean())
        mx   = fmt.format(vals.max())
        print(f"  {label}: MAE = {mae} | max = {mx}")

    df_val.to_csv(VALIDACAO_PATH, index=False)
    print(f"\nResultados salvos em: {VALIDACAO_PATH}")

    # ------------------------------------------------------------------
    # Plots S11 por er
    # ------------------------------------------------------------------
    cores      = plt.cm.tab10.colors
    ers_unicos = sorted(df_val['er'].unique())

    for er in ers_unicos:
        curvas_er = [(fp, lab, dfs)
                     for (er_c, fp, lab, dfs) in curvas if er_c == er]
        if not curvas_er:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        for idx, (fp, lab, df_s11) in enumerate(curvas_er):
            cor = cores[idx % len(cores)]
            ax.plot(df_s11['freq_ghz'], df_s11['s11_db'],
                    color=cor, lw=1.5, label=lab)
            ax.axvline(fp, color=cor, ls=':', lw=1.5, alpha=0.5)

        ax.axhline(-10, color='gray', ls='--', lw=1.2,
                   alpha=0.7, label='-10 dB ref')
        ax.set_xlabel('Frequency (GHz)', fontsize=12)
        ax.set_ylabel('S11 (dB)',         fontsize=12)
        ax.set_title(
            f'Validation HFSS — εr = {er}\n'
            f'Dotted lines = target frequencies', fontsize=12
        )
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(11, 16)
        ax.set_ylim(-55, 5)
        plt.tight_layout()

        fig_path = os.path.join(
            BASE_DIR, f's11_er{str(er).replace(".", "p")}.png'
        )
        plt.savefig(fig_path, dpi=150)
        plt.show()

    print("\nPlots salvos.")
    hfss.release_desktop(close_projects=False, close_desktop=False)
    log.info("HFSS liberado. Fim da validação.")


# =============================================================================
# ENTRY POINT
# =============================================================================

def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline RDRA SHF: simulacao parametrica HFSS -> benchmark ML -> "
            "inverse design (DE) -> validacao HFSS."
        )
    )
    parser.add_argument(
        '--parte', choices=['simulacao', 'benchmark', 'inverse', 'validacao'],
        required=True,
        help=(
            "simulacao: gera o dataset via HFSS (requer HFSS + pyaedt). "
            "benchmark: compara MLP/RF/GB no dataset ja existente (nao requer HFSS). "
            "inverse: treina o modelo multi-output e roda o inverse design (nao requer HFSS). "
            "validacao: simula os candidatos no HFSS (requer HFSS + pyaedt)."
        )
    )
    parser.add_argument('--f-res-alvo', type=float, default=13.5,
                         help="Frequencia alvo em GHz (default: 13.5).")
    parser.add_argument(
        '--er-alvos', type=float, nargs='+', default=[9.0, 9.2, 9.4, 9.6, 9.8, 10.0],
        help="Lista de permissividades-alvo para o inverse design."
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    log = configurar_log(LOG_PATH)

    if args.parte == 'simulacao':
        # PARTE 2 -- Gera o dataset via simulacao parametrica no HFSS
        # (requer HFSS + pyaedt; ver PROJECT_PATH acima)
        run_simulacao_parametrica()

    elif args.parte == 'benchmark':
        # PARTE 3 -- Benchmark de modelos (MLP vs RF vs GB), roda sobre o
        # dataset ja incluido em data/dataset_treinamento.csv
        melhor_modelo = run_benchmark_modelos(dataset_path=DATASET_PATH)

    elif args.parte == 'inverse':
        # PARTE 4 -- Treina o modelo multi-output e gera candidatos via
        # inverse design (Differential Evolution)
        run_inverse_design(
            f_res_alvo=args.f_res_alvo,
            er_alvos=args.er_alvos,
            dataset_path=DATASET_PATH
        )

    elif args.parte == 'validacao':
        # PARTE 5 -- Valida os candidatos no HFSS e gera plots S11
        # (requer HFSS + pyaedt)
        run_validacao_hfss(candidatos_path=CANDIDATOS_PATH)