"""用 deepagents 的 chat_mode 藍圖跑 open-source-jev 的 mode_report.py：判「這個請求該走 chat mode
還是 agent mode」判得準不準。

子命令和參數都和 open-source-jev 的一樣，只是 --classifier 沒給時問藍圖
（怎麼問見 blueprint_classifier.py）：

    python mode_report.py run     [-n N] [--only ...]   問每個題目檔的 query
    python mode_report.py status                        哪些題目檔已經有結果
    python mode_report.py report  [--threshold T]       印報表、寫 Excel、畫 trade-off 圖

門檻：藍圖的 chat_mode 要 P(chat) ≥ chat_mode.min_probability（預設 0.8）才走 chat，其餘都走 agent，
所以報表的預設門檻是 P(agent) ≥ 0.2。open-source-jev 原本的判法（取機率大的那個）
是 --threshold 0.5。
結果寫在這個資料夾的 results/mode/<classifier>/。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import blueprint_classifier as bridge

if TYPE_CHECKING:
    import argparse

report = bridge.load_report("mode_report")
CHAT = bridge.threshold("chat_mode.min_probability")
report.THRESHOLD = round(1 - CHAT, 6)
report.ACCURACY_LABEL[bridge.NAME] = "Jev（deepagents 藍圖）Accuracy"
original_report = report.cmd_report


def cmd_report(args: argparse.Namespace) -> None:
    """先說明藍圖的門檻，再印 open-source-jev 的報表。"""
    if args.classifier == bridge.NAME:
        print(
            f"deepagents 的 chat_mode 要 P(chat) ≥ {CHAT:g} 才走 chat，其餘都走 agent，"
            f"所以預設門檻是 P(agent) ≥ {report.THRESHOLD:g}；"
            "--threshold 0.5 是 open-source-jev 原本的判法（取機率大的那個）"
        )
    original_report(args)


report.cmd_report = cmd_report

if __name__ == "__main__":
    bridge.default_args(dict.fromkeys(("run", "status", "report"), ("--classifier", bridge.NAME)))
    report.main()
