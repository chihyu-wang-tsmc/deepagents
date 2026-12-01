"""用 deepagents 的 model_router 藍圖跑 open-source-jev 的 routing_report.py：
model_route 決定每題送 fast 還是 powerful model，看省多少錢、掉多少分。

子命令和參數都和 open-source-jev 的一樣，只是 route_p 換成藍圖問到的
（怎麼問見 blueprint_classifier.py）：

    python routing_report.py status      [--fast M ...]                 資料齊不齊、缺的要跑什麼
    python routing_report.py report      [--fast M] [--bench ...]       一個 fast：報表、圖、Excel
    python routing_report.py multi-fast  --fast M M ... [--bench ...]   powerful 固定、比好幾個 fast

route_p（該送 powerful 的機率）是藍圖的 model_route；還沒問過的題目，report 和 multi-fast 會先問。
fast 和 powerful 的作答讀這個資料夾的 results/<benchmark>/<model>.jsonl，
先用這裡的 run_bench.py 產生，例如 python run_bench.py all answer --model gemma-4-31b。
藍圖的 model_router 送機率高的那個 model，就是曲線上 τ = 0.5 的點（混淆矩陣也是 τ = 0.5）。
結果寫在這個資料夾的 results/routing/<藍圖的 classifier>/<fast>/。
"""

from __future__ import annotations

import blueprint_classifier as bridge

report = bridge.load_report("routing_report")
report.ROUTER = bridge.NAME
original_header = report.header


def safe_name(name: str) -> str:
    """結果資料夾的名稱，前面多一層 <NAME>/：換 JEV_MODEL 時結果不會混在一起。"""
    return f"{bridge.NAME}/{bridge.common.safe_name(name)}"


def header(*args: object) -> None:
    """open-source-jev 的表頭，加一行藍圖怎麼選。"""
    original_header(*args)
    print("  藍圖的 model_router 送機率高的那個 model，就是 τ = 0.5 的點")


report.safe_name = safe_name  # routing_report 只在 out_dir 用 safe_name 取結果資料夾的名稱
report.header = header

if __name__ == "__main__":
    report.main()
