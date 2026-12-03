"""Tests for FunnelScript HTTP Runtime API Server.

Validates:
1. /api/health endpoint.
2. /api/check semantic linter endpoint.
3. /api/simulate execution endpoint returning canonical simulation telemetry for Web Studio.
"""

import json
from http.server import HTTPServer
import threading
import urllib.request
import urllib.error
import pytest

from funnelscript.runtime.server import FunnelScriptAPIHandler


@pytest.fixture(scope="module")
def local_server():
    server = HTTPServer(("127.0.0.1", 0), FunnelScriptAPIHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_api_health_endpoint(local_server: str):
    url = f"{local_server}/api/health"
    with urllib.request.urlopen(url) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["status"] == "ok"
        assert "run-world" in data["capabilities"]
        assert "solve" in data["capabilities"]


def test_api_check_world_source_endpoint(local_server: str):
    world_src = """world APITestWorld {
  entity Prospect {
    state revenue: float = 0.0;
    event Convert(amount: float);
    rule Record on event Convert {
      transition revenue = revenue + payload.amount;
    }
  }
}"""
    status, data = _post_json(f"{local_server}/api/check", {"source": world_src})
    assert status == 200
    assert data["valid"] is True
    assert data["kind"] == "world"
    assert data["world"] == "APITestWorld"

    status_bad, data_bad = _post_json(f"{local_server}/api/check", {"source": "world Broken {"})
    assert status_bad == 200
    assert data_bad["valid"] is False
    assert "error" in data_bad


def test_api_run_world_endpoint(local_server: str):
    world_src = """world APIRunWorld {
  entity Prospect {
    state revenue: float = 0.0;
    event Convert(amount: float);
    rule Record on event Convert {
      transition revenue = revenue + payload.amount;
    }
  }
}"""
    status, data = _post_json(
        f"{local_server}/api/run-world",
        {
            "source": world_src,
            "events": [{"name": "Prospect.Convert", "time": 0, "payload": {"amount": 125.5}}],
            "seed": 1,
        },
    )
    assert status == 200
    assert data["world"] == "APIRunWorld"
    assert data["processed_events"] == 1
    assert data["state"]["Prospect"]["revenue"] == 125.5


def test_api_solve_endpoint(local_server: str):
    status, data = _post_json(
        f"{local_server}/api/solve",
        {
            "total_budget": 1000.0,
            "channels": [
                {
                    "channel_id": "Meta",
                    "v_max": 2500.0,
                    "k_sat": 400.0,
                    "alpha": 0.85,
                    "min_spend": 100.0,
                    "max_spend": 900.0,
                    "empirical_support": {
                        "min_observed_spend": 50.0,
                        "max_observed_spend": 1000.0,
                        "observations_count": 30,
                    },
                },
                {
                    "channel_id": "Google",
                    "v_max": 2000.0,
                    "k_sat": 300.0,
                    "alpha": 0.8,
                    "min_spend": 100.0,
                    "max_spend": 900.0,
                    "empirical_support": {
                        "min_observed_spend": 50.0,
                        "max_observed_spend": 1000.0,
                        "observations_count": 30,
                    },
                },
            ],
            "lineage": {
                "dataset_fingerprint": "test-sha256",
                "currency": "USD",
                "population_hash": "pop-sha256",
            },
        },
    )
    assert status == 200, data
    assert data["status"] == "OPTIMAL"
    assert sum(data["optimal_allocations"].values()) == pytest.approx(1000.0, rel=1e-3)


def test_api_calibrate_and_backtest_endpoints(local_server: str):
    csv_lines = ["date,channel,spend,impressions,clicks,conversions,revenue"]
    for day in range(1, 15):
        csv_lines.append(f"2026-01-{day:02d},meta,500.0,10000,500,25,1500.0")
    csv_text = "\n".join(csv_lines)

    cal_status, cal_data = _post_json(
        f"{local_server}/api/calibrate",
        {"csv": csv_text, "campaign_name": "API_Cal"},
    )
    assert cal_status == 200, cal_data
    assert cal_data["campaign_name"] == "API_Cal"
    assert cal_data["observation_days"] == 14
    assert "strategy" in cal_data["fnls_source"].lower() or "world" in cal_data["fnls_source"].lower()

    bt_status, bt_data = _post_json(
        f"{local_server}/api/backtest",
        {"csv": csv_text, "split_ratio": 0.5, "initial_cash": 10000.0},
    )
    assert bt_status == 200, bt_data
    assert bt_data["total_days"] == 14
    assert "revenue" in bt_data["metrics"]


def test_api_check_endpoint(local_server: str):
    url = f"{local_server}/api/check"
    payload = {
        "$schema": "https://marketing-lang.org",
        "strategy_name": "APITest",
        "metadata": {"author": "Tester", "industry": "Test", "currency": "USD"},
        "environment": {"market_volatility": "low", "competitor_activity": "passive"},
        "entities": {
            "budgets": {"total_budget": 5000, "max_cpc_limit": 1.5, "initial_cash": 10000, "settlement_delay_days": 2},
            "audiences": [{
                "id": "aud_1", "name": "Cold", "type": "cold", "estimated_size": 1000,
                "attributes": {"brand_affinity": 0.5, "price_sensitivity": 0.5, "fomo_index": 0.5},
            }],
            "touchpoints": [
                {"id": "ad_1", "type": "paid_traffic", "base_cpc": 0.5, "ad_creative_score": 0.8},
                {"id": "lp_1", "type": "conversion_surface", "base_conversion_rate": 0.05},
            ],
        },
        "logic_flow": [{"step": 1, "action": "TriggerTraffic", "source": "aud_1", "via": "ad_1", "destination": "lp_1"}],
        "simulation_engine": {
            "engine_type": "Agent-Based_Monte_Carlo",
            "parameters": {"virtual_agents_count": 500, "timeframe_days": 7, "randomness_factor_sigma": 0.1},
            "output_metrics_requested": ["ROAS"],
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["valid"] is True


def test_api_simulate_endpoint(local_server: str):
    url = f"{local_server}/api/simulate"
    payload = {
        "$schema": "https://marketing-lang.org",
        "strategy_name": "APITest",
        "metadata": {"author": "Tester", "industry": "Test", "currency": "USD"},
        "environment": {"market_volatility": "low", "competitor_activity": "passive"},
        "entities": {
            "budgets": {"total_budget": 5000, "max_cpc_limit": 1.5, "initial_cash": 10000, "settlement_delay_days": 2},
            "audiences": [{
                "id": "aud_1", "name": "Cold", "type": "cold", "estimated_size": 1000,
                "attributes": {"brand_affinity": 0.5, "price_sensitivity": 0.5, "fomo_index": 0.5},
            }],
            "touchpoints": [
                {"id": "ad_1", "type": "paid_traffic", "base_cpc": 0.5, "ad_creative_score": 0.8},
                {"id": "lp_1", "type": "conversion_surface", "base_conversion_rate": 0.05},
            ],
        },
        "logic_flow": [{"step": 1, "action": "TriggerTraffic", "source": "aud_1", "via": "ad_1", "destination": "lp_1"}],
        "simulation_engine": {
            "engine_type": "Agent-Based_Monte_Carlo",
            "parameters": {"virtual_agents_count": 500, "timeframe_days": 7, "randomness_factor_sigma": 0.1},
            "output_metrics_requested": ["ROAS"],
        },
        "trials_count": 10,
        "seed": 42,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["strategy_name"] == "APITest"
        assert "roas" in data
        assert "cash_ruin_probability" in data
        assert len(data["daily_trajectories"]) == 7
