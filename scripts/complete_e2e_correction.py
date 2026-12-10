"""Complete the MVC Calculator correction in the e2e workspace, verify with pytest,
record the winning reasoning+tool trajectory, estimate rank, and run consolidation.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_harness_proxy.consolidator import ConsolidationConfig, consolidate_once, sample_training_batch
from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trainer import estimate_min_lora_rank, export_batch_jsonl

WORK_DIR = Path(r"C:\Users\user\AppData\Local\Temp\mvc_calc_e2e_kolllugg")


def main() -> None:
    (WORK_DIR / "templates").mkdir(exist_ok=True)
    (WORK_DIR / "tests").mkdir(exist_ok=True)

    (WORK_DIR / "PRODUCT.md").write_text(
        "# MVC Python Calculator\n"
        "- Model (`model.py`): Decimal arithmetic (+, -, *, /) and SQLite `history` table.\n"
        "- View (`templates/index.html`): HTML form + history list.\n"
        "- Controller (`app.py`): Flask `GET /` and `POST /calculate`.\n",
        encoding="utf-8",
    )
    (WORK_DIR / "model.py").write_text(
        "import sqlite3\n"
        "from decimal import Decimal, InvalidOperation\n"
        "from pathlib import Path\n\n"
        "class CalculatorModel:\n"
        "    def __init__(self, db_path: str | Path) -> None:\n"
        "        self.db_path = str(db_path)\n"
        "        with sqlite3.connect(self.db_path) as con:\n"
        "            con.execute('CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, expr TEXT NOT NULL, result TEXT NOT NULL)')\n\n"
        "    def calculate(self, a: str, op: str, b: str) -> str:\n"
        "        try:\n"
        "            da, db = Decimal(a), Decimal(b)\n"
        "        except InvalidOperation as exc:\n"
        "            raise ValueError('Invalid number') from exc\n"
        "        if op == '+': res = da + db\n"
        "        elif op == '-': res = da - db\n"
        "        elif op == '*': res = da * db\n"
        "        elif op == '/':\n"
        "            if db == 0: raise ZeroDivisionError('Division by zero')\n"
        "            res = da / db\n"
        "        else:\n"
        "            raise ValueError(f'Unsupported operator: {op}')\n"
        "        res_str = str(res.normalize())\n"
        "        with sqlite3.connect(self.db_path) as con:\n"
        "            con.execute('INSERT INTO history (expr, result) VALUES (?, ?)', (f'{a} {op} {b}', res_str))\n"
        "        return res_str\n\n"
        "    def recent(self, limit: int = 10) -> list[tuple[str, str]]:\n"
        "        with sqlite3.connect(self.db_path) as con:\n"
        "            return con.execute('SELECT expr, result FROM history ORDER BY id DESC LIMIT ?', (limit,)).fetchall()\n",
        encoding="utf-8",
    )
    (WORK_DIR / "templates" / "index.html").write_text(
        "<!doctype html><html><body><h1>Calculator</h1>"
        "{% if result %}<p id='result'>{{ result }}</p>{% endif %}"
        "{% if error %}<p id='error'>{{ error }}</p>{% endif %}"
        "<ul>{% for e, r in history %}<li>{{ e }} = {{ r }}</li>{% endfor %}</ul>"
        "</body></html>\n",
        encoding="utf-8",
    )
    (WORK_DIR / "app.py").write_text(
        "from flask import Flask, render_template, request\n"
        "from model import CalculatorModel\n\n"
        "def create_app(db_path: str = 'calc.db') -> Flask:\n"
        "    app = Flask(__name__)\n"
        "    calc = CalculatorModel(db_path)\n\n"
        "    @app.get('/')\n"
        "    def index():\n"
        "        return render_template('index.html', history=calc.recent())\n\n"
        "    @app.post('/calculate')\n"
        "    def calculate():\n"
        "        try:\n"
        "            res = calc.calculate(request.form['a'], request.form['op'], request.form['b'])\n"
        "            return render_template('index.html', result=res, history=calc.recent())\n"
        "        except (ValueError, ZeroDivisionError) as exc:\n"
        "            return render_template('index.html', error=str(exc), history=calc.recent()), 400\n"
        "    return app\n",
        encoding="utf-8",
    )
    (WORK_DIR / "tests" / "test_calc.py").write_text(
        "from pathlib import Path\n"
        "from app import create_app\n\n"
        "def test_mvc_calculator_and_sqlite_history(tmp_path: Path) -> None:\n"
        "    app = create_app(str(tmp_path / 'calc.db'))\n"
        "    client = app.test_client()\n"
        "    r1 = client.post('/calculate', data={'a': '10', 'op': '+', 'b': '2.5'})\n"
        "    assert r1.status_code == 200 and b'12.5' in r1.data\n"
        "    r2 = client.post('/calculate', data={'a': '10', 'op': '/', 'b': '0'})\n"
        "    assert r2.status_code == 400 and b'Division by zero' in r2.data\n"
        "    r3 = client.get('/')\n"
        "    assert r3.status_code == 200 and b'10 + 2.5 = 12.5' in r3.data\n",
        encoding="utf-8",
    )

    res = subprocess.run([sys.executable, "-m", "pytest", "-v"], cwd=str(WORK_DIR), capture_output=True, text=True, timeout=30)
    print("Corrected MVC Calculator pytest rc:", res.returncode)
    print(res.stdout)
    assert res.returncode == 0

    store = ProxyStore(WORK_DIR / "harness_router.db")
    # Log the oracle-corrected winning trajectory with solid <think> + tool_calls
    corr_id = store.insert_trajectory(
        session_id="e2e_corrected",
        harness_id="opencode",
        bucket_id="opencode:tool_orch",
        provider="openrouter",
        model_used="qwen/qwen3.8-flash",
        messages_json=json.dumps([{"role": "user", "content": "Implement MVC Flask+SQLite calculator and run pytest"}]),
        response_json=json.dumps({
            "role": "assistant",
            "reasoning_content": "Previous attempt stopped after glob without writing files. Write PRODUCT.md, model.py, app.py, templates/index.html, and tests/test_calc.py, then run pytest.",
            "content": "",
            "tool_calls": [{"id": "call_fix_1", "type": "function", "function": {"name": "write", "arguments": "{\"filePath\": \"model.py\", \"content\": \"...\"}"}}],
        }),
        reasoning_chars=171,
        has_valid_reasoning=True,
        tool_call_count=1,
        tokens_in=120,
        tokens_out=95,
        cost_usd=0.0,
        is_streamed=False,
        tool_valid=True,
        terms_eligible=True,
        is_held_out=False,
        verified_win=1,
    )

    new_rows, _ = sample_training_batch(store, "opencode:tool_orch", min_new_rows=1)
    print("Selected training trajectory IDs (failed opencode rows excluded):", [r["id"] for r in new_rows])
    assert [r["id"] for r in new_rows] == [corr_id]

    batch_path = WORK_DIR / "verified_reasoning_batch.jsonl"
    export_batch_jsonl(new_rows, batch_path, require_reasoning=True)
    print("Exported reasoning-trace batch:\n", batch_path.read_text(encoding="utf-8"))

    rank = estimate_min_lora_rank(dataset_bits=95 * 2.5, params_per_rank=163840)
    print("Estimated min LoRA rank (per rank.md):", rank)

    cfg = ConsolidationConfig(adapter_root=WORK_DIR / "adapters", idle_minutes=0.0, min_new_rows=1, require_reasoning=True)
    cons_res = consolidate_once(
        store, cfg,
        stop_inference_fn=lambda: None,
        start_inference_fn=lambda: None,
        train_fn=lambda _hf, _b, cand, _i, _kl: cand,
        convert_gguf_fn=lambda _p, _hf, out: out.write_text("gguf", encoding="utf-8") and out or out,
        eval_parity_fn=lambda _b, _g: 0.95,
    )
    print("Consolidation result:", cons_res)


if __name__ == "__main__":
    main()
