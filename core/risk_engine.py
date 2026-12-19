"""
Pruebas automatizadas de core/risk_engine.py (15 casos pedidos + extras).

Ejecutar desde la raíz del repo (donde están core/, tests/ y app.py):
    python tests/test_risk_engine.py        # runner propio: muestra cada resultado
    pytest tests/test_risk_engine.py -q     # también con pytest, si lo tienes instalado

Los ejemplos numéricos están calculados A MANO (la aritmética está en los comentarios) y se comparan con
constantes escritas aquí, no con la fórmula del motor. Los escenarios BUY/SELL/WAIT salen de la cadena real
confluencia → decisión.
"""
import copy
import importlib
import json
import math
import os
import random
import subprocess
import sys
import traceback
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# RISK_MODULE solo se usa en las pruebas de mutación (tests/audit_lookahead_risk_engine.py --seccion M)
_RE = importlib.import_module(os.environ.get("RISK_MODULE", "core.risk_engine"))
analyze_risk, RiskConfig, LIMITES_ABSOLUTOS = _RE.analyze_risk, _RE.RiskConfig, _RE.LIMITES_ABSOLUTOS
from core.risk_engine import ESPECIFICACIONES_DE_EJEMPLO, cuenta_de_ejemplo, escenarios_riesgo  # noqa: E402
from core.confluence_engine import _normalizar  # noqa: E402

SPEC_A = ESPECIFICACIONES_DE_EJEMPLO["XAUUSD · contrato 100 oz (ejemplo A)"]
SPEC_B = ESPECIFICACIONES_DE_EJEMPLO["XAUUSD · contrato 10 oz (ejemplo B)"]
SPEC_E = ESPECIFICACIONES_DE_EJEMPLO["EURUSD · lote de 100 000 (ejemplo)"]
TS = pd.Timestamp("2025-06-02 09:15:00")
DOS = {"max_open_positions": 2}   # el valor por defecto es 1 operación simultánea; estas pruebas necesitan una posición ya abierta


def _p(*a):
    print("      ", *a)


@lru_cache(maxsize=None)
def _escenarios():
    return escenarios_riesgo()


def esc(prefijo):
    """Argumentos (copia fresca) del escenario simulado cuyo nombre empieza por `prefijo`."""
    for nombre, e in _escenarios().items():
        if nombre.startswith(prefijo):
            return copy.deepcopy(e["args"])
    raise KeyError(prefijo)


def decision_sintetica(lado="BUY", ts=TS, minutos=30, **extra):
    d = {"decision": lado, "direction": "bullish" if lado == "BUY" else "bearish", "timestamp": ts, "as_of": ts,
         "valid_until": ts + pd.Timedelta(minutes=minutos), "input_status": "ok", "supporting_evidence": []}
    d.update(extra)
    return d


def manual(lado="BUY", symbol="XAUUSD", entrada=2350.0, sl=None, tp=None, specs=SPEC_A, equity=10000.0, config=None, levels=None, **acc):
    """Operación armada a mano (sin pipeline): precios exactos para verificar la aritmética."""
    md = {"symbol": symbol, "entry_price": entrada, "timestamp": TS}
    if sl is not None:
        md["proposed_stop_loss"] = sl
    if tp is not None:
        md["proposed_take_profit"] = tp
    if levels is not None:
        md["levels"] = levels
    cuenta = cuenta_de_ejemplo(equity)
    cuenta.update(acc)
    return dict(decision_result=decision_sintetica(lado), market_data=md, account_data=cuenta,
                instrument_specs=copy.deepcopy(specs), config=config, as_of=None)


def cerca(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol


def rechazada(r, texto=None):
    assert r["approved"] is False and r["status"] == "REJECTED", (r["status"], r["reason"])
    for k in ("stop_loss", "take_profit", "risk_amount", "risk_percentage", "reward_amount", "risk_reward_ratio", "position_size"):
        assert r[k] is None, f"una operación rechazada no debe exponer {k}={r[k]!r}"
    assert not r["reason"].startswith("error inesperado"), r["reason"]
    if texto:
        assert texto.lower() in r["reason"].lower(), (texto, r["reason"])
    return r


# ───────────────────────────── 1 ─────────────────────────────
def test_01_buy_valido():
    a = esc("1 ·")
    r = analyze_risk(**a)
    assert r["approved"] is True and r["status"] == "APPROVED" and r["symbol"] == "XAUUSD"
    assert r["direction"] == "bullish" and r["side"] == "BUY" and r["missing_data"] == [] and r["warnings"] == []
    # cálculo a mano (entrada 2371.60, mínimo del sweep 2322.10):
    #   margen 0.02% × 2371.60 = 0.47432 → SL bruto 2321.62568 → al tick hacia fuera = 2321.62
    #   distancia 49.98 → pérdida por lote = 49.98/0.01 × 1.0 = 4998.00; presupuesto 0.5% × 20 000 = 100
    #   lote bruto 100/4998 = 0.0200080 → hacia abajo 0.02 → riesgo 0.02×4998 = 99.96 (0.4998%)
    #   TP = 2371.60 + 2×49.98 = 2471.56; beneficio 0.02 × (99.96/0.01) × 1.0 = 199.92
    assert r["entry_price"] == a["market_data"]["entry_price"] and cerca(r["entry_price"], 2371.6, 1e-6)
    assert cerca(r["stop_loss"], 2321.62) and cerca(r["take_profit"], 2471.56) and cerca(r["risk_reward_ratio"], 2.0, 1e-6)
    assert cerca(r["loss_per_lot"], 4998.0) and cerca(r["position_size"], 0.02) and cerca(r["risk_amount"], 99.96)
    assert cerca(r["risk_percentage"], 0.4998, 1e-6) and cerca(r["reward_amount"], 199.92) and cerca(r["maximum_allowed_loss"], 200.0)
    assert r["stop_loss"] < r["entry_price"] < r["take_profit"] and r["position_size_unit"] == "lots"
    sid = [e["id"].split(":", 2)[-1] for e in a["decision_result"]["supporting_evidence"] if e["category"] == "setup"][0]
    assert r["stop_loss_source"] == f"setup:{sid}", r["stop_loss_source"]
    assert r["timestamp"] == r["reference_time"] and r["config_used"]["risk_per_trade_pct"] == 0.5
    _p(f"BUY aprobado: entrada {r['entry_price']:.2f}, SL {r['stop_loss']} (invalidación del setup), TP {r['take_profit']}, "
       f"{r['position_size']} lotes, riesgo ${r['risk_amount']} ({r['risk_percentage']:.4f}%), R:R {r['risk_reward_ratio']}")


# ───────────────────────────── 2 ─────────────────────────────
def test_02_sell_valido():
    a = esc("3 ·")
    r = analyze_risk(**a)
    assert r["approved"] and r["side"] == "SELL" and r["direction"] == "bearish" and r["symbol"] == "EURUSD"
    assert r["take_profit"] < r["entry_price"] < r["stop_loss"]
    # comprobación independiente de la aritmética con los números reales de la salida:
    dist = round(r["stop_loss"] - r["entry_price"], 5)
    assert cerca(r["loss_per_lot"], dist / 0.00001 * 1.0, 1e-3)                  # (distancia/tick_size) × tick_value
    assert cerca(r["risk_amount"], r["position_size"] * r["loss_per_lot"], 1e-6)
    assert r["risk_amount"] <= 0.005 * 20000 + 1e-9 and cerca(r["risk_reward_ratio"], 2.0, 1e-3)
    assert cerca(r["take_profit"], round(r["entry_price"] - 2 * dist, 5), 2e-5)
    assert abs((r["position_size"] * 100) - round(r["position_size"] * 100)) < 1e-9   # múltiplo de 0.01
    _p(f"SELL aprobado (EURUSD): entrada {r['entry_price']:.5f}, SL {r['stop_loss']}, TP {r['take_profit']}, {r['position_size']} lotes, riesgo ${r['risk_amount']:.2f}")


# ───────────────────────────── 3 ─────────────────────────────
def test_03_wait_rechazado():
    r = rechazada(analyze_risk(**esc("4 ·")), "NO TRADE")
    assert r["status"] == "REJECTED" and r["calculation_for_reference"] is None
    a = manual()
    a["decision_result"] = decision_sintetica("BUY") | {"decision": "WAIT", "direction": None}
    rechazada(analyze_risk(**a), "NO TRADE")
    a["market_data"], a["account_data"] = None, None      # WAIT manda: ni siquiera se evalúa el resto
    rechazada(analyze_risk(**a), "NO TRADE")
    for malo in ("BUY?", None, 7, "SELL ", {}):             # solo se aceptan BUY/SELL válidos
        b = manual()
        b["decision_result"] = decision_sintetica("BUY") | {"decision": malo}
        rechazada(analyze_risk(**b))
    _p("WAIT → REJECTED 'NO TRADE', incluso con el resto de las entradas corruptas; decisiones no BUY/SELL tampoco se aprueban")


# ───────────────────────────── 4 ─────────────────────────────
def test_04_stop_loss_incorrecto():
    rechazada(analyze_risk(**manual("BUY", sl=2353.0)), "lado incorrecto")           # SL sobre la entrada en un BUY
    rechazada(analyze_risk(**manual("SELL", sl=2347.0)), "lado incorrecto")          # SL bajo la entrada en un SELL
    rechazada(analyze_risk(**manual("BUY", sl=2350.0)), "lado incorrecto")           # SL = entrada
    for malo in (float("nan"), -5.0, 0.0, "2347", float("inf")):
        rechazada(analyze_risk(**manual("BUY", sl=malo)), "inválido")
    rechazada(analyze_risk(**esc("5 ·")), "lado incorrecto")                         # escenario real
    _p("SL del lado incorrecto, igual a la entrada o inválido → REJECTED (en BUY y en SELL)")
    # niveles de invalidación del lado incorrecto (calculados): se descartan; con uno válido se usa ese
    mal = {"kind": "setup", "role": "stop", "direction": "bullish", "price": 2355.0, "available_at": TS, "source_id": "setup-malo"}
    r = rechazada(analyze_risk(**manual("BUY", levels=[mal])), "lado incorrecto")
    bien = {"kind": "structure", "role": "stop", "direction": "bullish", "price": 2340.0, "available_at": TS, "source_id": "swing_low:1"}
    r = analyze_risk(**manual("BUY", levels=[mal, bien]))
    assert r["approved"] and r["stop_loss_source"] == "structure:swing_low:1" and any("lado incorrecto" in w for w in r["warnings"]), r["reason"]
    # distancias mínima/máxima
    rechazada(analyze_risk(**manual("BUY", sl=2349.9)), "mínima")                     # 0.0043% < 0.03%
    rechazada(analyze_risk(**manual("BUY", sl=2250.0)), "máxima")                     # 4.26% > 2.5%
    # con el máximo ampliado a 5% sí pasa la validación de distancia; con equity 100 000: presupuesto $500, pérdida/lote 100/0.01 = $10 000 → 0.05 lotes
    r = analyze_risk(**manual("BUY", sl=2250.0, equity=100000.0, config={"max_stop_distance_pct": 5.0}))
    assert r["approved"] and cerca(r["position_size"], 0.05) and cerca(r["risk_amount"], 500.0)
    rechazada(analyze_risk(**manual("BUY", sl=2250.0, config={"max_stop_distance_pct": 5.0})), "lote mínimo")      # equity 10 000: el lote mínimo arriesgaría $100 > $50
    _p("nivel del lado incorrecto se descarta (con aviso); distancia fuera de [0.03%, 2.5%] → REJECTED; los límites son configurables")


# ───────────────────────────── 5 ─────────────────────────────
def test_05_take_profit_incorrecto():
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, tp=2345.0)), "lado incorrecto")
    rechazada(analyze_risk(**manual("SELL", sl=2353.0, tp=2355.0)), "lado incorrecto")
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, tp=2350.0)), "lado incorrecto")   # TP = entrada
    for malo in (float("nan"), -1.0, "x"):
        rechazada(analyze_risk(**manual("BUY", sl=2347.0, tp=malo)), "inválido")
    rechazada(analyze_risk(**esc("6 ·")), "lado incorrecto")
    # objetivos de liquidez del lado incorrecto
    liq_mal = {"kind": "liquidity", "role": "target", "direction": "bullish", "price": 2340.0, "available_at": TS, "source_id": "eq:EQH:5"}
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, levels=[liq_mal], config={"tp_mode": "liquidity"})), "objetivo de liquidez")
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[liq_mal], config={"tp_mode": "liquidity_or_rr"}))
    assert r["approved"] and cerca(r["take_profit"], 2356.0) and r["take_profit_source"] == "rr:2"
    assert any("lado incorrecto" in w for w in r["warnings"]) and any("Take Profit por relación" in w for w in r["warnings"])
    _p("TP propuesto del lado incorrecto/igual a la entrada/inválido → REJECTED; liquidez del lado incorrecto se ignora (en 'liquidity_or_rr' cae al R:R con aviso)")


# ───────────────────────────── 6 ─────────────────────────────
def test_06_riesgo_superior_al_maximo():
    for cfg in ({"risk_per_trade_pct": 1.5}, {"risk_per_trade_pct": 2.5, "max_risk_per_trade_pct": 2.5}, {"max_risk_per_trade_pct": 3.0}):
        try:
            analyze_risk(**manual("BUY", sl=2347.0, config=cfg))
            raise AssertionError(f"debía rechazar la configuración {cfg}")
        except ValueError:
            pass
    _p("riesgo objetivo > máximo, o por encima del techo absoluto de 2% → ValueError (la configuración permisiva no se acepta)")
    # el lote mínimo (0.01) arriesgaría 0.01 × 300 = $3.00; con equity 500 el máximo (1%) es $5.00 → cabe; con 200 no
    r = rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=200.0)), "lote mínimo")
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=200.0, config={"allow_min_lot_above_target": True})), "lote mínimo")
    _p("equity 200: el lote mínimo arriesgaría $3.00 > máximo 1% ($2.00) → REJECTED, incluso con allow_min_lot_above_target")
    # equity 500: objetivo 0.5% = $2.50 < $3.00 (lote mínimo) ≤ máximo 1% = $5.00
    r = rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=500.0)), "lote mínimo")
    r = analyze_risk(**manual("BUY", sl=2347.0, equity=500.0, config={"allow_min_lot_above_target": True}))
    assert r["approved"] and cerca(r["position_size"], 0.01) and cerca(r["risk_amount"], 3.0) and r["risk_percentage"] <= 1.0
    assert any("lote mínimo" in w for w in r["warnings"])
    _p("equity 500: por defecto REJECTED; con allow_min_lot_above_target → 0.01 lotes, riesgo $3.00 (0.6%) ≤ máximo, con aviso")
    # propiedad: en 400 combinaciones aleatorias, un riesgo aprobado NUNCA supera el máximo configurado
    rng = random.Random(12345)
    aprobadas = 0
    for _ in range(400):
        tick = rng.choice([0.01, 0.1, 0.0001, 0.00001]); contrato = rng.choice([1.0, 10.0, 100.0, 100000.0])
        vmin = rng.choice([0.01, 0.1, 1.0]); paso = rng.choice([0.01, 0.05, 0.1, 1.0])
        specs = {"symbol": "XAUUSD", "tick_size": tick, "tick_value": tick * contrato * rng.choice([1.0, 0.5, 2.0]), "contract_size": contrato,
                 "volume_min": vmin, "volume_max": vmin * rng.choice([5, 50, 500]), "volume_step": paso}
        equity = rng.uniform(300, 800000); entrada = rng.uniform(1, 3500); pct = rng.uniform(0.04, 2.4)
        riesgo = rng.choice([0.1, 0.25, 0.5, 1.0]); maxr = rng.choice([1.0, 1.5, 2.0])
        cfg = {"risk_per_trade_pct": min(riesgo, maxr), "max_risk_per_trade_pct": maxr, "allow_min_lot_above_target": rng.random() < 0.5}
        lado = rng.choice(["BUY", "SELL"])
        sl = entrada * (1 - pct / 100) if lado == "BUY" else entrada * (1 + pct / 100)
        tp = entrada + (entrada - sl) * 2.1
        r = analyze_risk(**manual(lado, entrada=entrada, sl=sl, tp=tp, specs=specs, equity=equity, config=cfg))
        if r["approved"]:
            aprobadas += 1
            assert r["risk_amount"] <= equity * maxr / 100 + 1e-6, (r["risk_amount"], equity * maxr / 100)
            assert r["risk_percentage"] <= maxr + 1e-9 and r["risk_reward_ratio"] >= 2.0 - 1e-9
            assert specs["volume_min"] - 1e-12 <= r["position_size"] <= specs["volume_max"] + 1e-12
            if lado == "BUY":
                assert r["stop_loss"] < r["entry_price"] < r["take_profit"]
            else:
                assert r["take_profit"] < r["entry_price"] < r["stop_loss"]
        else:
            rechazada(r)
    assert aprobadas > 60, aprobadas
    _p(f"propiedad en 400 casos aleatorios (contratos, ticks, lotes y límites distintos): {aprobadas} aprobados, ninguno superó el riesgo máximo ni el lado correcto")


# ───────────────────────────── 7 ─────────────────────────────
def test_07_capital_invalido():
    for malo in (0, -100.0, float("nan"), float("inf"), None, "20000", True, [], {}):
        a = manual("BUY", sl=2347.0)
        a["account_data"]["equity"] = malo
        r = rechazada(analyze_risk(**a), "capital")
        assert r["position_size"] is None
    a = manual("BUY", sl=2347.0)
    del a["account_data"]["equity"]
    assert "account_data.equity" in analyze_risk(**a)["missing_data"]
    for malo in (0, -5.0, float("nan")):
        a = manual("BUY", sl=2347.0)
        a["account_data"]["day_start_equity"] = malo
        rechazada(analyze_risk(**a), "day_start_equity")
    rechazada(analyze_risk(**esc("9 ·")), "capital")
    _p("equity 0, negativo, NaN, inf, None, texto, bool o ausente → REJECTED sin calcular posición; day_start_equity inválido también")


# ───────────────────────────── 8 ─────────────────────────────
def test_08_datos_faltantes():
    for campo in ("symbol", "entry_price", "timestamp"):
        a = manual("BUY", sl=2347.0)
        del a["market_data"][campo]
        r = rechazada(analyze_risk(**a))
        assert f"market_data.{campo}" in r["missing_data"], campo
    for campo in ("daily_pnl", "trades_today", "open_positions"):
        a = manual("BUY", sl=2347.0)
        del a["account_data"][campo]
        r = rechazada(analyze_risk(**a))
        assert f"account_data.{campo}" in r["missing_data"], campo
    for campo in ("valid_until", "timestamp", "direction", "input_status"):
        a = manual("BUY", sl=2347.0)
        a["decision_result"][campo] = None
        r = rechazada(analyze_risk(**a))
        assert f"decision_result.{campo}" in r["missing_data"], campo
    for arg in ("market_data", "account_data", "instrument_specs"):
        a = manual("BUY", sl=2347.0)
        a[arg] = None
        r = rechazada(analyze_risk(**a))
        assert arg in r["missing_data"]
    rechazada(analyze_risk(decision_result=None, market_data=None, account_data=None, instrument_specs=None))
    a = manual("BUY", sl=2347.0, config=DOS, open_positions=[{"symbol": "EURUSD", "direction": "SELL"}])      # posición sin riesgo conocido
    r = rechazada(analyze_risk(**a))
    assert any("risk_amount" in m for m in r["missing_data"])
    r = rechazada(analyze_risk(**esc("10 ·")), "entrada")
    assert "market_data.entry_price" in r["missing_data"]
    r = rechazada(analyze_risk(**esc("11 ·")), "no se inventan niveles")
    assert r["stop_loss"] is None and any("levels" in m for m in r["missing_data"])
    _p("falta símbolo/precio/hora/cuenta/decisión → REJECTED y missing_data lo dice; sin niveles de invalidación NO se inventa un SL")


# ───────────────────────────── 9 ─────────────────────────────
def test_09_especificaciones_faltantes():
    for campo in ("symbol", "tick_size", "tick_value", "contract_size", "volume_min", "volume_max", "volume_step"):
        a = manual("BUY", sl=2347.0)
        del a["instrument_specs"][campo]
        r = rechazada(analyze_risk(**a), "especificaciones")
        assert f"instrument_specs.{campo}" in r["missing_data"] and r["position_size"] is None, campo
    for campo in ("tick_size", "tick_value", "contract_size", "volume_min", "volume_step"):
        for malo in (0, -1.0, float("nan"), None, "0.01"):
            a = manual("BUY", sl=2347.0)
            a["instrument_specs"][campo] = malo
            rechazada(analyze_risk(**a), "especificaciones")
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, specs={})), "especificaciones")
    _p("cada una de las 7 especificaciones indispensables, ausente o inválida (0, negativa, NaN, None, texto) → REJECTED y se informa cuál falta; nunca un lote ficticio")
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_E)), "no coincide")
    r = rechazada(analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_A | {"tick_value": 5.0})), "inconsistentes")    # 0.01×100 = 1.0 ≠ 5.0
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_A | {"volume_max": 0.005})), "volume_max")
    ok = analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_A | {"tick_value": 5.0, "quote_currency": "EUR"}))
    assert ok["approved"] and any("contrastar" in w for w in ok["warnings"])
    sin_moneda = manual("BUY", sl=2347.0)
    del sin_moneda["account_data"]["currency"]
    assert analyze_risk(**sin_moneda)["approved"] and any("contrastar" in w for w in analyze_risk(**sin_moneda)["warnings"])
    _p("símbolo distinto, tick_value incoherente con tick_size×contract_size (misma moneda), volume_max < volume_min → REJECTED; con otra moneda de cotización solo aviso")


# ───────────────────────────── 10 ─────────────────────────────
def test_10_calculo_tamano_posicion():
    # Ej.1 XAUUSD contrato 100 oz: equity 10 000, riesgo 0.5% = $50; entrada 2350.00, SL 2347.00 → distancia 3.00
    #   pérdida/lote = 3.00/0.01 × 1.0 = 300 → lote bruto 50/300 = 0.1666… → 0.16 → riesgo 0.16×300 = $48.00 (0.48%)
    #   TP a 2:1 = 2350 + 6 = 2356.00 → beneficio 0.16 × (6.00/0.01 × 1.0) = 0.16 × 600 = $96.00
    r = analyze_risk(**manual("BUY", sl=2347.0))
    assert r["approved"] and cerca(r["loss_per_lot"], 300.0) and cerca(r["raw_volume"], 50 / 300, 1e-9)
    assert cerca(r["position_size"], 0.16) and cerca(r["risk_amount"], 48.0) and cerca(r["risk_percentage"], 0.48)
    assert cerca(r["take_profit"], 2356.0) and cerca(r["reward_amount"], 96.0) and cerca(r["risk_reward_ratio"], 2.0)
    _p("Ej.1 XAUUSD (100 oz): pérdida/lote $300 → 50/300 = 0.1667 → 0.16 lotes, riesgo $48.00 (0.48%), TP 2356.00, beneficio $96.00")
    # Ej.2 el MISMO XAUUSD en otro broker (contrato 10 oz, tick_value 0.1): pérdida/lote = 3.00/0.01 × 0.1 = $30
    #   lote bruto 50/30 = 1.6666… → 1.66 → riesgo 1.66×30 = $49.80; beneficio 1.66 × (6.00/0.01 × 0.1) = 1.66 × 60 = $99.60
    r = analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_B))
    assert cerca(r["loss_per_lot"], 30.0) and cerca(r["position_size"], 1.66) and cerca(r["risk_amount"], 49.8) and cerca(r["reward_amount"], 99.6)
    _p("Ej.2 mismo XAUUSD, contrato 10 oz: pérdida/lote $30 → 1.66 lotes, riesgo $49.80, beneficio $99.60 (contrato distinto, lote distinto)")
    # Ej.3 EURUSD: equity 10 000; entrada 1.08500, SL 1.08300 → 0.00200 = 200 ticks de 0.00001
    #   pérdida/lote = 200 × 1.0 = $200 → lote bruto 50/200 = 0.25 → 0.25 → riesgo $50.00 exacto (0.5%); TP 1.08900; beneficio 0.25 × 400 = $100.00
    r = analyze_risk(**manual("BUY", symbol="EURUSD", entrada=1.085, sl=1.083, specs=SPEC_E))
    assert cerca(r["loss_per_lot"], 200.0) and cerca(r["position_size"], 0.25) and cerca(r["risk_amount"], 50.0) and cerca(r["risk_percentage"], 0.5)
    assert cerca(r["take_profit"], 1.089) and cerca(r["reward_amount"], 100.0)
    _p("Ej.3 EURUSD: 200 ticks → pérdida/lote $200 → 0.25 lotes, riesgo exacto $50.00 (0.50%), TP 1.08900, beneficio $100.00")
    # Ej.4 SELL XAUUSD simétrico: SL 2353.00 → mismo 0.16 lotes, TP 2344.00
    r = analyze_risk(**manual("SELL", sl=2353.0))
    assert cerca(r["position_size"], 0.16) and cerca(r["risk_amount"], 48.0) and cerca(r["take_profit"], 2344.0) and cerca(r["reward_amount"], 96.0)
    # Ej.5 otra escala de tick con el mismo contrato económico: tick 0.1, tick_value 10 (0.1 × 100) → 3.00/0.1 × 10 = $300 (igual)
    r = analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_A | {"tick_size": 0.1, "tick_value": 10.0}))
    assert cerca(r["loss_per_lot"], 300.0) and cerca(r["position_size"], 0.16)
    # Ej.6 el riesgo en dinero depende SOLO de equity y %: duplicar el equity duplica los lotes (0.33 = ⌊100/300/0.01⌋)
    r = analyze_risk(**manual("BUY", sl=2347.0, equity=20000.0))
    assert cerca(r["position_size"], 0.33) and cerca(r["risk_amount"], 99.0)
    _p("Ej.4-6: SELL simétrico (0.16 lotes, TP 2344.00); otra escala de tick (mismo $300/lote); equity ×2 → 0.33 lotes, riesgo $99.00")


# ───────────────────────────── 11 ─────────────────────────────
def test_11_redondeo_volumen():
    # pérdida/lote $300 (SL a 3.00); presupuesto = 0.5% × equity ⇒ lote bruto = equity × 0.005 / 300
    cases = [(10200.0, 0.17, "bruto exactamente 0.17 → 0.17"), (10199.99, 0.16, "bruto 0.169999 → 0.16 (hacia abajo, no al más cercano)"),
             (10190.0, 0.16, "bruto 0.16983 → 0.16"), (9600.0, 0.16, "bruto exactamente 0.16 → 0.16"), (9599.99, 0.15, "bruto 0.159999 → 0.15")]
    for equity, esperado, _ in cases:
        r = analyze_risk(**manual("BUY", sl=2347.0, equity=equity))
        assert cerca(r["position_size"], esperado), (equity, r["position_size"], esperado)
        assert r["risk_amount"] <= equity * 0.005 + 1e-9, "redondear nunca puede superar el presupuesto"
    _p("hacia ABAJO siempre: bruto 0.169999 → 0.16, bruto exacto 0.17 → 0.17, bruto 0.159999 → 0.15; el riesgo nunca supera el presupuesto")
    r = analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_A | {"volume_max": 0.10}))
    assert cerca(r["position_size"], 0.10) and any("máximo permitido" in w for w in r["warnings"]) and cerca(r["risk_amount"], 30.0)
    # rejilla anclada en volume_min: min 0.03, paso 0.02 → 0.03, 0.05, 0.07, 0.09, 0.11…; equity 6000 → bruto 0.10 → 0.09
    r = analyze_risk(**manual("BUY", sl=2347.0, equity=6000.0, specs=SPEC_A | {"volume_min": 0.03, "volume_step": 0.02}))
    assert cerca(r["position_size"], 0.09) and cerca(r["risk_amount"], 27.0)
    r = analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_A | {"volume_min": 0.1, "volume_step": 0.1}))
    assert cerca(r["position_size"], 0.1) and cerca(r["risk_amount"], 30.0)
    r = analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_A | {"volume_min": 0.05, "volume_step": 0.05}))
    assert cerca(r["position_size"], 0.15)
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=1000.0, specs=SPEC_A | {"volume_min": 1.0, "volume_step": 1.0})), "lote mínimo")
    _p("tope volume_max con aviso; rejilla anclada en volume_min (0.03+0.02·n → 0.09); mínimos 0.1/0.05; por debajo del lote mínimo → REJECTED")
    # redondeo de precios al tick: SL hacia fuera, TP hacia la entrada
    r = analyze_risk(**manual("BUY", sl=2347.004, tp=2356.009))
    assert cerca(r["stop_loss"], 2347.00) and cerca(r["take_profit"], 2356.00) and any("redondeó" in w for w in r["warnings"])
    r = analyze_risk(**manual("SELL", sl=2352.996, tp=2343.991))
    assert cerca(r["stop_loss"], 2353.00) and cerca(r["take_profit"], 2344.00)
    r = analyze_risk(**manual("SELL", sl=2353.004, tp=2343.0))
    assert cerca(r["stop_loss"], 2353.01), r["stop_loss"]
    _p("SL 2347.004→2347.00 (BUY, hacia fuera); SL 2353.004→2353.01 (SELL, hacia fuera); TP 2356.009→2356.00 y 2343.991→2344.00 (hacia la entrada)")


# ───────────────────────────── 12 ─────────────────────────────
def test_12_riesgo_beneficio_insuficiente():
    r = rechazada(analyze_risk(**manual("BUY", sl=2347.0, tp=2354.5)), "insuficiente")        # 4.5/3.0 = 1.5 < 2
    assert "1.5000" in r["reason"] and r["calculation_for_reference"]["risk_reward_ratio"] == 1.5
    assert analyze_risk(**manual("BUY", sl=2347.0, tp=2354.5, config={"min_risk_reward": 1.5}))["approved"] is True
    assert analyze_risk(**manual("BUY", sl=2347.0, tp=2356.0))["approved"] is True            # exactamente 2.0 → se acepta
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, tp=2355.99)), "insuficiente")           # 1.9967
    rechazada(analyze_risk(**esc("7 ·")), "insuficiente")
    for malo in (0.99, 0.5, 0.0, -1.0):
        try:
            analyze_risk(**manual("BUY", sl=2347.0, config={"min_risk_reward": malo, "target_risk_reward": 2.0}))
            raise AssertionError(f"min_risk_reward={malo} debía rechazarse")
        except ValueError:
            pass
    _p("R:R 1.5 < 2 → REJECTED; 1.9967 → REJECTED; exactamente 2.0 → aprobado; con min_risk_reward=1.5 pasa; no se permite un mínimo < 1:1")
    nivel = lambda p, i: {"kind": "liquidity", "role": "target", "direction": "bullish", "price": p, "available_at": TS, "source_id": f"eq:EQH:{i}"}
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[nivel(2353.6, 1), nivel(2357.5, 2)], config={"tp_mode": "liquidity"}))
    assert r["approved"] and cerca(r["take_profit"], 2357.5) and cerca(r["risk_reward_ratio"], 2.5) and r["take_profit_source"] == "liquidity:eq:EQH:2"
    assert any("R:R 1.20 < mínimo" in w or "1.20" in w for w in r["warnings"])
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, levels=[nivel(2353.6, 1)], config={"tp_mode": "liquidity"})), "liquidez")
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[nivel(2353.6, 1)], config={"tp_mode": "liquidity_or_rr"}))
    assert r["approved"] and cerca(r["take_profit"], 2356.0) and any("liquidez" in w for w in r["warnings"])
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[nivel(2353.6, 1)]))                    # modo 'rr' por defecto: avisa del obstáculo
    assert r["approved"] and cerca(r["take_profit"], 2356.0) and any("antes del Take Profit" in w for w in r["warnings"])
    _p("TP en liquidez: salta el nivel con R:R 1.20 y usa el de 2.50; 'liquidity' sin nivel válido → REJECTED; 'liquidity_or_rr' cae al R:R; modo 'rr' avisa de la liquidez intermedia")


# ───────────────────────────── 13 ─────────────────────────────
def test_13_perdida_diaria_maxima():
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=20000.0, daily_pnl=-400.0)), "pérdida diaria")     # 2% de 20 000 = 400
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=20000.0, daily_pnl=-500.0)), "pérdida diaria")
    rechazada(analyze_risk(**esc("13 ·")), "pérdida diaria")
    # quedan $50 (−350): el riesgo objetivo $100 se reduce a $50 → lote bruto 50/300 = 0.1667 → 0.16 → riesgo $48.00 ≤ $50
    r = analyze_risk(**manual("BUY", sl=2347.0, equity=20000.0, daily_pnl=-350.0))
    assert r["approved"] and cerca(r["position_size"], 0.16) and cerca(r["risk_amount"], 48.0) and cerca(r["maximum_allowed_loss"], 50.0)
    assert any("pérdida diaria restante" in w for w in r["warnings"])
    pleno = analyze_risk(**manual("BUY", sl=2347.0, equity=20000.0, daily_pnl=0.0))
    ganando = analyze_risk(**manual("BUY", sl=2347.0, equity=20000.0, daily_pnl=900.0))
    assert cerca(pleno["position_size"], 0.33) and cerca(ganando["position_size"], pleno["position_size"]), "una ganancia del día NO agranda el riesgo"
    # la base del límite es el equity al inicio del día: 2% de 20 000 = 400 aunque ahora el equity sea 18 000
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=18000.0, daily_pnl=-400.0, day_start_equity=20000.0)), "pérdida diaria")
    # −$399 de un tope de $400 (2% de 20 000): quedan $1.00; el lote mínimo (0.01 × $300) arriesgaría $3.00 → REJECTED por lote mínimo
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=18000.0, daily_pnl=-399.0, day_start_equity=20000.0)), "lote mínimo")
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, equity=20000.0, daily_pnl=-300.0, config={"max_daily_loss_pct": 1.5})), "pérdida diaria")   # 1.5% = 300
    try:
        analyze_risk(**manual("BUY", sl=2347.0, config={"max_daily_loss_pct": 6.0}))
        raise AssertionError("max_daily_loss_pct sobre el techo absoluto debía rechazarse")
    except ValueError:
        pass
    _p("−$400 (= 2% de 20 000) → REJECTED; −$350 → aprobado con riesgo reducido a $50 máx.; una ganancia de +$900 NO aumenta el tamaño; base = equity al inicio del día")


# ───────────────────────────── 14 ─────────────────────────────
def test_14_limite_de_operaciones():
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, trades_today=3)), "operaciones diarias")
    assert analyze_risk(**manual("BUY", sl=2347.0, trades_today=2))["approved"] is True
    rechazada(analyze_risk(**esc("14 ·")), "operaciones diarias")
    assert analyze_risk(**manual("BUY", sl=2347.0, trades_today=4, config={"max_daily_trades": 5}))["approved"] is True
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, trades_today=5, config={"max_daily_trades": 5})), "operaciones diarias")
    for malo in (11, 0, -1, True, 2.5):
        try:
            analyze_risk(**manual("BUY", sl=2347.0, config={"max_daily_trades": malo}))
            raise AssertionError(f"max_daily_trades={malo} debía rechazarse")
        except ValueError:
            pass
    for malo in (-1, 2.5, True, "3"):
        a = manual("BUY", sl=2347.0)
        a["account_data"]["trades_today"] = malo
        rechazada(analyze_risk(**a))
    _p("3 de 3 operaciones → REJECTED; 2 → aprobado; configurable hasta el techo absoluto de 10; trades_today inválido → REJECTED")
    pos = lambda r, **k: {"symbol": "EURUSD", "direction": "SELL", "risk_amount": r, **k}
    # operaciones simultáneas: por defecto 1 → una posición abierta ya impide abrir otra
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, open_positions=[pos(50.0)])), "simultáneas")
    assert analyze_risk(**manual("BUY", sl=2347.0, open_positions=[]))["approved"] is True
    assert analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[pos(50.0)]))["approved"] is True
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[pos(50.0), pos(50.0)])), "simultáneas")
    rechazada(analyze_risk(**esc("19 ·")), "simultáneas")
    # exposición (con 2 simultáneas permitidas): tope 3% × 10 000 = $300. Con $250 abiertos quedan $50 = el objetivo: NO hay reducción ni aviso
    r = analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[pos(250.0)]))
    assert r["approved"] and cerca(r["risk_amount"], 48.0) and cerca(r["maximum_allowed_loss"], 50.0) and not any("exposición" in w for w in r["warnings"])
    # con $275 abiertos quedan $25 < objetivo $50 → presupuesto $25 → bruto 25/300 = 0.0833 → 0.08 lotes → riesgo $24.00, con aviso
    r = analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[pos(275.0)]))
    assert r["approved"] and cerca(r["position_size"], 0.08) and cerca(r["risk_amount"], 24.0) and cerca(r["maximum_allowed_loss"], 25.0)
    assert any("exposición total" in w for w in r["warnings"]), r["warnings"]
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[pos(300.0)])), "exposición")
    _p("1 posición simultánea por defecto (una abierta ya bloquea); con max_open_positions=2 se permite una y la segunda bloquea; "
       "exposición (tope $300): $250 abiertos sin reducción, $275 → $24 (0.08 lotes) con aviso, $300 → REJECTED")


# ───────────────────────────── 15 ─────────────────────────────
def test_15_reproducibilidad():
    nombres = list(_escenarios())
    for nombre in nombres:
        a = copy.deepcopy(_escenarios()[nombre]["args"])
        antes = copy.deepcopy(a)
        r1, r2 = analyze_risk(**a), analyze_risk(**a)
        assert _normalizar(r1) == _normalizar(r2), f"{nombre}: dos corridas difieren"
        assert _normalizar(a) == _normalizar(antes), f"{nombre}: la entrada fue modificada"
        assert r1["status"] == _escenarios()[nombre]["esperado"], f"{nombre}: {r1['status']} ({r1['reason']})"
    _p(f"{len(nombres)} escenarios: dos corridas idénticas, entradas intactas y el resultado esperado en cada uno")
    codigo = ("import sys, json, hashlib; sys.path.insert(0, %r); "
              "from core.risk_engine import analyze_risk, escenarios_riesgo; from core.confluence_engine import _normalizar; "
              "r = {k: _normalizar(analyze_risk(**v['args'])) for k, v in escenarios_riesgo().items()}; "
              "print(hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest())") % str(ROOT)
    digests = set()
    for semilla in ("0", "1", "424242"):
        out = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=semilla))
        assert out.returncode == 0, out.stderr[-400:]
        digests.add(out.stdout.strip())
    assert len(digests) == 1, digests
    _p(f"3 procesos con PYTHONHASHSEED distinto → mismo digest ({list(digests)[0][:16]}…) en los {len(nombres)} escenarios")


# ───────────────────────────── extras ─────────────────────────────
def test_16_sin_martingala_ni_promediar():
    mismo = lambda **k: {"symbol": "XAUUSD", "direction": "BUY", "risk_amount": 50.0, **k}
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[mismo(floating_pnl=-10.0)])), "perdedoras")
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[mismo()])), "floating_pnl")           # no verificable → no se añade
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[{"symbol": "XAUUSD", "direction": "??", "risk_amount": 5.0}])), "dirección")
    rechazada(analyze_risk(**esc("15 ·")), "perdedoras")
    r = analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[mismo(floating_pnl=20.0)]))
    assert r["approved"] and any("ganadora" in w for w in r["warnings"])
    r = analyze_risk(**manual("BUY", sl=2347.0, config=DOS, open_positions=[{"symbol": "XAUUSD", "direction": "SELL", "risk_amount": 50.0, "floating_pnl": -30.0}]))
    assert r["approved"], "una posición en sentido contrario no es 'promediar'"
    tam = []
    for pnl in (0.0, -50.0, -100.0, -200.0, -300.0, -350.0):
        r = analyze_risk(**manual("BUY", sl=2347.0, equity=20000.0, daily_pnl=pnl))
        tam.append(r["position_size"] if r["approved"] else 0.0)
    assert all(a >= b for a, b in zip(tam, tam[1:])), tam
    por_equity = [analyze_risk(**manual("BUY", sl=2347.0, equity=e))["position_size"] for e in (20000.0, 15000.0, 10000.0, 5000.0)]
    assert all(a >= b for a, b in zip(por_equity, por_equity[1:])), por_equity
    _p(f"tamaño tras pérdidas crecientes (0→−350): {tam} (nunca aumenta); con menos equity también baja: {por_equity}")


def test_17_configuracion_permisiva_rechazada():
    A = LIMITES_ABSOLUTOS
    casos = [{"risk_per_trade_pct": A["risk_per_trade_pct"] + 0.01, "max_risk_per_trade_pct": A["max_risk_per_trade_pct"]},
             {"max_risk_per_trade_pct": A["max_risk_per_trade_pct"] + 0.01}, {"max_daily_loss_pct": A["max_daily_loss_pct"] + 0.1},
             {"max_daily_trades": A["max_daily_trades"] + 1}, {"max_open_positions": A["max_open_positions"] + 1},
             {"max_total_risk_pct": A["max_total_risk_pct"] + 0.1}, {"max_stop_distance_pct": A["max_stop_distance_pct"] + 0.1},
             {"min_risk_reward": 0.99}, {"max_daily_loss_pct": None}, {"max_daily_loss_pct": 0}, {"max_daily_trades": None},
             {"max_risk_per_trade_pct": float("inf")}, {"risk_per_trade_pct": float("nan")}, {"risk_per_trade_pct": -0.1},
             {"min_stop_distance_pct": 3.0, "max_stop_distance_pct": 2.0}, {"target_risk_reward": 1.5}, {"tp_mode": "mágico"},
             {"sl_source_priority": ("ema",)}, {"sl_source_priority": ()}, {"sl_source_priority": ("setup", "setup")},
             {"allow_min_lot_above_target": "si"}, {"límite_inventado": 1}, {"max_price_age_minutes": 0}, {"sl_buffer_pct": -1.0}]
    for cfg in casos:
        try:
            analyze_risk(**manual("BUY", sl=2347.0, config=cfg))
            raise AssertionError(f"debía rechazar la configuración {cfg}")
        except ValueError:
            pass
    for cfg in (123, "x", [1]):
        try:
            analyze_risk(**manual("BUY", sl=2347.0, config=cfg))
            raise AssertionError("debía rechazar un tipo de configuración inválido")
        except ValueError:
            pass
    ok = RiskConfig(risk_per_trade_pct=A["risk_per_trade_pct"], max_risk_per_trade_pct=A["max_risk_per_trade_pct"], max_daily_loss_pct=A["max_daily_loss_pct"])
    r = analyze_risk(**manual("BUY", sl=2347.0, config=ok))
    assert r["approved"] and cerca(r["position_size"], 0.66) and cerca(r["risk_amount"], 198.0) and r["risk_percentage"] <= 2.0
    antes = copy.deepcopy(ok.__dict__)
    analyze_risk(**manual("BUY", sl=2347.0, config=ok))
    assert ok.__dict__ == antes
    _p(f"{len(casos)} configuraciones permisivas/inválidas rechazadas (techos absolutos, None/0, NaN, R:R < 1, claves desconocidas…); los valores máximos permitidos sí funcionan")


def test_18_informacion_futura_y_vigencia():
    a = manual("BUY", sl=2347.0)
    ts = TS
    # decisión posterior a as_of, con el precio FRESCO y anterior a as_of: solo debe disparar la guarda de la decisión
    d1 = manual("BUY", sl=2347.0)
    d1["market_data"]["timestamp"] = ts - pd.Timedelta(minutes=10)
    r = rechazada(analyze_risk(**(d1 | {"as_of": ts - pd.Timedelta(minutes=5)})), "la decisión es posterior")
    assert [c["id"] for c in r["checks"] if not c["passed"]] == ["future_decision"], r["checks"]
    rechazada(analyze_risk(**(a | {"as_of": ts - pd.Timedelta(minutes=1)})), "posterior")                                            # (aquí también el precio es futuro)
    assert analyze_risk(**(a | {"as_of": ts}))["approved"] is True
    rechazada(analyze_risk(**(a | {"as_of": ts + pd.Timedelta(minutes=31)})), "vigente")                                             # decisión vencida
    b = manual("BUY", sl=2347.0)
    b["market_data"]["timestamp"] = ts + pd.Timedelta(minutes=5)                                                                      # precio posterior a as_of
    rechazada(analyze_risk(**(b | {"as_of": ts})), "precio de entrada es posterior")
    c = manual("BUY", sl=2347.0)
    c["decision_result"]["valid_until"] = ts + pd.Timedelta(hours=3)
    rechazada(analyze_risk(**(c | {"as_of": ts + pd.Timedelta(minutes=16)})), "máximo 15")                                          # precio viejo (16 > 15)
    assert analyze_risk(**(c | {"as_of": ts + pd.Timedelta(minutes=15)}))["approved"] is True
    assert analyze_risk(**(c | {"as_of": ts + pd.Timedelta(minutes=40), "config": {"max_price_age_minutes": 60.0}}))["approved"] is True
    rechazada(analyze_risk(**(a | {"as_of": "esto no es fecha"})), "as_of")
    assert analyze_risk(**(a | {"as_of": ts.tz_localize("UTC")}))["approved"] is True
    assert analyze_risk(**(a | {"as_of": ts.tz_localize("UTC").tz_convert("America/New_York")}))["approved"] is True
    rechazada(analyze_risk(**esc("16 ·")), "vigente")
    rechazada(analyze_risk(**esc("17 ·")), "posterior")
    _p("decisión posterior a as_of / vencida / precio posterior / precio de >15 min / as_of inválido → REJECTED; zonas horarias normalizadas")
    # niveles: solo cuentan los conocidos en la referencia temporal
    futuro = {"kind": "setup", "role": "stop", "direction": "bullish", "price": 2340.0, "available_at": ts + pd.Timedelta(minutes=1), "source_id": "setup-futuro"}
    r = rechazada(analyze_risk(**manual("BUY", levels=[futuro])), "no hay ningún nivel")
    assert any("después de la referencia" in w for w in r["warnings"])
    pasado = dict(futuro, available_at=ts, source_id="setup-pasado")
    assert analyze_risk(**manual("BUY", levels=[futuro, pasado]))["stop_loss_source"] == "setup:setup-pasado"
    sin_fecha = {k: v for k, v in pasado.items() if k != "available_at"}
    rechazada(analyze_risk(**manual("BUY", levels=[sin_fecha])), "no hay ningún nivel")
    conf_futura = {"symbol": "XAUUSD", "timestamp": ts + pd.Timedelta(minutes=5), "all_evidence": [
        {"id": "order_block:ltf:bullish:3", "category": "order_block", "timeframe": "ltf", "direction": "bullish", "counted": True, "zone": {"top": 2345.0, "bottom": 2340.0}}]}
    b2 = manual("BUY")
    b2["market_data"]["confluence"] = conf_futura
    rechazada(analyze_risk(**b2), "no hay ningún nivel")
    _p("un nivel (o una confluencia) conocido DESPUÉS de la referencia se ignora con aviso; sin available_at válido tampoco se usa")


def test_19_prioridad_del_stop_loss_y_order_block():
    setup = {"kind": "setup", "role": "stop", "direction": "bullish", "price": 2342.0, "available_at": TS, "source_id": "S1"}
    estr = {"kind": "structure", "role": "stop", "direction": "bullish", "price": 2345.0, "available_at": TS, "source_id": "swing_low:9"}
    conf_ob = {"symbol": "XAUUSD", "timestamp": TS, "all_evidence": [
        {"id": "order_block:ltf:bullish:3", "category": "order_block", "timeframe": "ltf", "direction": "bullish", "counted": True, "zone": {"top": 2348.0, "bottom": 2343.0}},
        {"id": "order_block:htf:bullish:1", "category": "order_block", "timeframe": "htf", "direction": "bullish", "counted": True, "zone": {"top": 2300.0, "bottom": 2290.0}},
        {"id": "order_block:ltf:bearish:7", "category": "order_block", "timeframe": "ltf", "direction": "bearish", "counted": True, "zone": {"top": 2400.0, "bottom": 2390.0}},
        {"id": "order_block:ltf:bullish:9", "category": "order_block", "timeframe": "ltf", "direction": "bullish", "counted": False, "zone": {"top": 2349.0, "bottom": 2344.0}}]}
    def sl_de(levels, cfg=None, conf=None):
        a = manual("BUY", levels=levels, config=cfg)
        if conf is not None:
            a["market_data"]["confluence"] = conf
        return analyze_risk(**a)
    r = sl_de([setup, estr], conf=conf_ob)
    assert r["stop_loss_source"] == "setup:S1" and cerca(r["stop_loss"], 2341.53), (r["stop_loss_source"], r["stop_loss"])      # 2342 − 0.47 = 2341.53
    r = sl_de([estr], conf=conf_ob)
    assert r["stop_loss_source"].startswith("order_block:order_block:ltf:bullish:3") and cerca(r["stop_loss"], 2342.53), (r["stop_loss_source"], r["stop_loss"])   # base de la zona 2343 − 0.47
    r = sl_de([estr])
    assert r["stop_loss_source"] == "structure:swing_low:9" and cerca(r["stop_loss"], 2344.53)
    r = sl_de([setup, estr], cfg={"sl_source_priority": ("structure", "setup")})
    assert r["stop_loss_source"] == "structure:swing_low:9"
    r = sl_de([setup], cfg={"sl_source_priority": ("structure", "order_block")})
    rechazada(r, "no hay ningún nivel")
    lejos = dict(setup, price=2200.0, source_id="S-lejos")                 # 6.4% de distancia > 2.5%: se salta al siguiente
    r = sl_de([lejos, estr])
    assert r["stop_loss_source"] == "structure:swing_low:9" and any("máxima" in w for w in r["warnings"])
    r = sl_de([setup], cfg={"sl_buffer_pct": 0.0})
    assert cerca(r["stop_loss"], 2342.0)
    r = sl_de([setup], cfg={"sl_buffer_pct": 0.1})                          # 0.1% × 2350 = 2.35 → 2339.65
    assert cerca(r["stop_loss"], 2339.65)
    # el setup que respalda la decisión se prefiere aunque haya otro más cercano
    a = manual("BUY", levels=[dict(setup, price=2346.0, source_id="OTRO"), dict(setup, price=2338.0, source_id="MIO")])
    a["decision_result"]["supporting_evidence"] = [{"id": "setup:ltf:MIO", "category": "setup"}]
    assert analyze_risk(**a)["stop_loss_source"] == "setup:MIO"
    _p("prioridad setup → order block → estructura (configurable); OB de la confluencia usa solo zonas LTF contadas de la dirección; margen configurable; el setup de la decisión se prefiere")


def test_20_simbolo_decision_y_apalancamiento():
    a = manual("BUY", sl=2347.0)
    a["market_data"]["confluence"] = {"symbol": "EURUSD", "timestamp": TS, "all_evidence": []}
    rechazada(analyze_risk(**a), "confluencia")
    r = analyze_risk(**(manual("BUY", sl=2347.0, symbol="XAU/USD") | {"instrument_specs": SPEC_A | {"symbol": "xauusd"}}))
    assert r["approved"], "el símbolo se compara sin importar mayúsculas ni separadores"
    for cambio in ({"input_status": "invalid"}, {"direction": "bearish"}, {"valid_until": None}):
        b = manual("BUY", sl=2347.0)
        b["decision_result"].update(cambio)
        rechazada(analyze_risk(**b))
    rechazada(analyze_risk(**(manual("BUY", sl=2347.0) | {"decision_result": "BUY"})), "dict")
    # apalancamiento nocional (opcional): 0.16 lotes × 100 oz × 2350 = $37 600 → 3.76× sobre $10 000
    assert analyze_risk(**manual("BUY", sl=2347.0, config={"max_notional_leverage": 5.0}))["approved"] is True
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, config={"max_notional_leverage": 3.0})), "apalancamiento")
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, specs=SPEC_A | {"quote_currency": "EUR"}, config={"max_notional_leverage": 5.0})), "quote_currency")
    r = rechazada(analyze_risk(**manual("BUY", sl=2347.0, config={"max_notional_leverage": 5.0, "max_open_positions": 2},
                                        open_positions=[{"symbol": "EURUSD", "direction": "SELL", "risk_amount": 10.0}])), "nocional")
    assert any("notional" in m for m in r["missing_data"])
    _p("símbolo de confluencia/especificaciones distinto → REJECTED; decisión con input_status ≠ ok, dirección inconsistente o sin valid_until → REJECTED; apalancamiento nocional opcional (3.76× vs 3×/5×)")


def test_21_escenarios_simulados_de_la_interfaz():
    for nombre, e in _escenarios().items():
        r = analyze_risk(**copy.deepcopy(e["args"]))
        assert r["status"] == e["esperado"], f"{nombre}: {r['status']} — {r['reason']}"
        assert not r["reason"].startswith("error inesperado"), nombre
        assert r["approved"] == (r["status"] == "APPROVED")
        if r["approved"]:
            assert r["missing_data"] == [] and r["stop_loss"] and r["take_profit"] and r["position_size"] and r["rejection_reasons"] == []
        else:
            assert r["rejection_reasons"] and r["position_size"] is None
    aprobados = sum(1 for e in _escenarios().values() if e["esperado"] == "APPROVED")
    _p(f"{len(_escenarios())} escenarios de la interfaz: {aprobados} aprobados y {len(_escenarios()) - aprobados} rechazados, todos con el resultado esperado")


def test_22_tp_por_rr_con_entrada_fuera_de_la_rejilla():
    """Regresión (hallada por la auditoría): con la entrada fuera de la rejilla de ticks, el TP calculado a 2:1 no puede
    quedar en 1.9999… y hacer que el motor rechace su propia operación."""
    from decimal import Decimal
    # entrada 2384.803 (no es múltiplo de 0.01), SL propuesto 2381.50 → distancia 3.303; TP exacto a 2:1 = 2391.409 → al tick hacia fuera = 2391.41
    r = analyze_risk(**manual("BUY", entrada=2384.803, sl=2381.5))
    assert r["approved"], r["reason"]
    assert cerca(r["take_profit"], 2391.41) and r["risk_reward_ratio"] >= 2.0, (r["take_profit"], r["risk_reward_ratio"])
    exacto = (Decimal(str(r["take_profit"])) - Decimal("2384.803")) / (Decimal("2384.803") - Decimal(str(r["stop_loss"])))
    assert exacto >= Decimal(2), f"R:R exacto {exacto}"
    r = analyze_risk(**manual("SELL", entrada=2384.803, sl=2388.1))
    assert r["approved"] and r["risk_reward_ratio"] >= 2.0 and r["take_profit"] < 2384.803
    # propiedad: 400 entradas/niveles aleatorios fuera de la rejilla → el R:R calculado NUNCA queda por debajo del mínimo
    rng = random.Random(777)
    aprobadas = 0
    for _ in range(400):
        tick = rng.choice([0.01, 0.1, 0.00001, 0.0001])
        entrada = rng.uniform(1, 3000) + rng.random() * tick * 0.9             # fuera de la rejilla casi siempre
        lado = rng.choice(["BUY", "SELL"])
        nivel = entrada * (1 - rng.uniform(0.1, 2.0) / 100) if lado == "BUY" else entrada * (1 + rng.uniform(0.1, 2.0) / 100)
        specs = {"symbol": "XAUUSD", "tick_size": tick, "tick_value": tick * 100, "contract_size": 100.0, "volume_min": 0.01, "volume_max": 1000.0,
                 "volume_step": 0.01, "quote_currency": "USD"}
        lv = [{"kind": "setup", "role": "stop", "direction": "bullish" if lado == "BUY" else "bearish", "price": nivel, "available_at": TS, "source_id": "N"}]
        r = analyze_risk(**manual(lado, entrada=entrada, specs=specs, equity=rng.uniform(50000, 900000), levels=lv))
        assert "relación riesgo-beneficio" not in r["reason"], (lado, entrada, nivel, r["reason"])
        if r["approved"]:
            aprobadas += 1
            e, sl, tp = Decimal(str(r["entry_price"])), Decimal(str(r["stop_loss"])), Decimal(str(r["take_profit"]))
            assert abs(tp - e) / abs(e - sl) >= Decimal(2), (lado, entrada, r["stop_loss"], r["take_profit"])
    assert aprobadas > 150, aprobadas
    _p(f"entrada fuera de la rejilla (2384.803): TP {2391.41} y R:R ≥ 2.0 exacto; en 400 casos aleatorios ({aprobadas} aprobados) el R:R calculado nunca quedó bajo el mínimo")


def test_23_tick_value_distinto_de_tick_size_por_contrato():
    """Si la moneda de cotización ≠ moneda de la cuenta, tick_value (ya convertido por el broker) NO es tick_size × contract_size.
    La pérdida por lote debe salir de tick_value; el contrato no puede intervenir."""
    # USDJPY con cuenta en USD: precio 150.00, tick 0.001, contrato 100 000, el broker informa tick_value = 0.6667 USD por tick y lote
    usdjpy = {"symbol": "USDJPY", "tick_size": 0.001, "tick_value": 0.6667, "contract_size": 100000.0, "volume_min": 0.01,
              "volume_max": 100.0, "volume_step": 0.01, "quote_currency": "JPY", "volume_unit": "lots"}
    #   SL 149.50 → distancia 0.50 = 500 ticks → pérdida/lote = 500 × 0.6667 = 333.35 USD
    #   presupuesto 0.5% × 10 000 = 50 → lote bruto 50/333.35 = 0.149992… → 0.14 → riesgo 0.14 × 333.35 = 46.669 (0.46669%)
    #   TP a 2:1 = 150.00 + 1.00 = 151.00 → beneficio 0.14 × (1.00/0.001 × 0.6667) = 0.14 × 666.7 = 93.338
    r = analyze_risk(**manual("BUY", symbol="USDJPY", entrada=150.0, sl=149.5, specs=usdjpy))
    assert r["approved"], r["reason"]
    assert cerca(r["loss_per_lot"], 333.35) and cerca(r["position_size"], 0.14) and cerca(r["risk_amount"], 46.669)
    assert cerca(r["risk_percentage"], 0.46669, 1e-6) and cerca(r["take_profit"], 151.0) and cerca(r["reward_amount"], 93.338)
    assert any("contrastar" in w for w in r["warnings"]), "con otra moneda de cotización debe avisar que tick_value no se pudo contrastar"
    # el contrato NO interviene en la pérdida: cambiarlo (100 000 → 1) no altera nada
    r2 = analyze_risk(**manual("BUY", symbol="USDJPY", entrada=150.0, sl=149.5, specs=usdjpy | {"contract_size": 1.0}))
    assert cerca(r2["loss_per_lot"], 333.35) and cerca(r2["position_size"], 0.14) and cerca(r2["risk_amount"], 46.669)
    # y un tick_value incoherente SIN quote_currency conocida no se puede contrastar: se acepta con aviso, nunca se "corrige"
    r3 = analyze_risk(**manual("BUY", symbol="USDJPY", entrada=150.0, sl=149.5, specs={k: v for k, v in usdjpy.items() if k != "quote_currency"}))
    assert r3["approved"] and cerca(r3["loss_per_lot"], 333.35) and any("contrastar" in w for w in r3["warnings"])
    _p("USDJPY (cuenta USD): pérdida/lote = 500 ticks × 0.6667 = $333.35 → 0.14 lotes, riesgo $46.669, beneficio $93.338; el contrato no interviene; sin quote_currency solo se avisa")


def test_24_objetivos_estructurales_para_el_take_profit():
    """Los objetivos estructurales (swings, target_reference del setup) pueden ser el TP; nunca se inventan niveles."""
    est = lambda p, i, d="bullish": {"kind": "structure", "role": "target", "direction": d, "price": p, "available_at": TS, "source_id": f"swing_high:{i}"}
    liq = lambda p, i: {"kind": "liquidity", "role": "target", "direction": "bullish", "price": p, "available_at": TS, "source_id": f"eq:EQH:{i}"}
    # BUY entrada 2350, SL 2347 (distancia 3.00): para R:R ≥ 2 el objetivo debe estar en ≥ 2356.00
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[est(2353.0, 1), est(2358.0, 2)], config={"tp_mode": "targets"}))
    assert r["approved"] and cerca(r["take_profit"], 2358.0) and r["take_profit_source"] == "structure:swing_high:2" and cerca(r["risk_reward_ratio"], 8 / 3, 1e-6)
    assert any("estructura swing_high:1" in w and "1.00" in w for w in r["warnings"]), r["warnings"]
    # el más cercano que cumple el R:R, sea liquidez o estructura
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[liq(2357.0, 1), est(2358.0, 2)], config={"tp_mode": "targets"}))
    assert cerca(r["take_profit"], 2357.0) and r["take_profit_source"] == "liquidity:eq:EQH:1"
    # los modos de liquidez IGNORAN los objetivos estructurales
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, levels=[est(2358.0, 2)], config={"tp_mode": "liquidity"})), "objetivo de liquidez")
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[est(2358.0, 2)], config={"tp_mode": "liquidity_or_rr"}))
    assert cerca(r["take_profit"], 2356.0) and r["take_profit_source"] == "rr:2"
    # 'targets' sin ningún objetivo válido → REJECTED (no se inventa); 'targets_or_rr' cae al R:R con aviso
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, levels=[est(2353.0, 1)], config={"tp_mode": "targets"})), "objetivo (liquidez/estructura)")
    rechazada(analyze_risk(**manual("BUY", sl=2347.0, levels=[], config={"tp_mode": "targets"})), "No hay niveles")
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[est(2353.0, 1)], config={"tp_mode": "targets_or_rr"}))
    assert r["approved"] and cerca(r["take_profit"], 2356.0) and any("Take Profit por relación" in w for w in r["warnings"]) and any("estructura" in w for w in r["warnings"])
    # lado incorrecto, dirección contraria y niveles conocidos después de la referencia: ignorados
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[est(2340.0, 1), est(2358.0, 2, "bearish"), dict(est(2358.0, 3), available_at=TS + pd.Timedelta(minutes=1))],
                              config={"tp_mode": "targets_or_rr"}))
    assert r["approved"] and r["take_profit_source"] == "rr:2" and any("lado incorrecto" in w for w in r["warnings"]) and any("después de la referencia" in w for w in r["warnings"])
    # el modo por defecto ('rr') no usa estructura ni la menciona
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[est(2358.0, 2)]))
    assert cerca(r["take_profit"], 2356.0) and r["take_profit_source"] == "rr:2" and r["warnings"] == []
    # SELL: entrada 2350, SL 2353 (3.00) → objetivo bajista en 2343.00 → R:R 7/3
    r = analyze_risk(**manual("SELL", sl=2353.0, levels=[est(2343.0, 9, "bearish")], config={"tp_mode": "targets"}))
    assert r["approved"] and cerca(r["take_profit"], 2343.0) and r["take_profit_source"] == "structure:swing_high:9" and cerca(r["risk_reward_ratio"], 7 / 3, 1e-6)
    # redondeo al tick hacia la entrada (no sobreestima el beneficio): objetivo 2358.009 → 2358.00 en un BUY
    r = analyze_risk(**manual("BUY", sl=2347.0, levels=[est(2358.009, 4)], config={"tp_mode": "targets"}))
    assert cerca(r["take_profit"], 2358.0)
    _p("TP en objetivo estructural (R:R 2.667), el más cercano entre liquidez y estructura, modos de liquidez los ignoran, 'targets' rechaza sin objetivo válido y 'targets_or_rr' cae al R:R con aviso")


def test_25_valores_por_defecto_segun_la_especificacion():
    c = RiskConfig()
    assert (c.risk_per_trade_pct, c.max_risk_per_trade_pct, c.max_daily_loss_pct, c.min_risk_reward, c.max_daily_trades, c.max_open_positions) == (0.5, 1.0, 2.0, 2.0, 3, 1)
    r = analyze_risk(**manual("BUY", sl=2347.0))
    assert r["config_used"]["max_open_positions"] == 1 and r["config_used"]["risk_per_trade_pct"] == 0.5 and r["config_used"]["min_risk_reward"] == 2.0
    assert analyze_risk(**manual("BUY", sl=2347.0, config={"max_open_positions": 5}, open_positions=[{"symbol": "EURUSD", "direction": "SELL", "risk_amount": 10.0}] * 4))["approved"] is True
    _p("defaults: riesgo 0.5%, máximo 1%, pérdida diaria 2%, R:R 2:1, 3 operaciones por día, 1 simultánea (todas modificables hasta sus techos)")


def _correr():
    pruebas = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    fallos = 0
    for nombre, f in pruebas:
        print(f"\n{nombre}")
        try:
            f()
            print("   [PASS]")
        except Exception:
            fallos += 1
            print("   [FAIL]")
            traceback.print_exc(limit=3)
    print("\n" + "=" * 70)
    print(f"RESUMEN: {len(pruebas) - fallos}/{len(pruebas)} pruebas PASS")
    return fallos


if __name__ == "__main__":
    sys.exit(1 if _correr() else 0)
