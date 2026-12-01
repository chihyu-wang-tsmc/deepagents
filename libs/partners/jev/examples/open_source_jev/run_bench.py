"""用 open-source-jev 的 run_bench.py 讓 model 回答 GPQA / AIME / AI2 ARC / GSM8K，
作答存在這個資料夾的 results/<benchmark>/<model>.jsonl，routing_report.py 讀的就是這裡。

子命令和參數都和 open-source-jev 的一樣：

    python run_bench.py <benchmark> answer  --model <model>     讓 model 回答每一題
    python run_bench.py <benchmark> regrade --model <model>     用存下來的回答重新評分
    python run_bench.py <benchmark> summary [--models ...]      各 model 的正確率、token 用量、花費

routing 要 fast 和 powerful 兩邊的作答，預設是 gemma-4-31b 和 gemini-3.5-flash。
這支不經過 deepagents 的藍圖：model 的連線設定照 open-source-jev 的 models.py 和 .env，
只有作答改存到這邊（見 blueprint_classifier.py）。
"""

from __future__ import annotations

import blueprint_classifier as bridge

bench = bridge.load_report("run_bench")

if __name__ == "__main__":
    bench.main()
