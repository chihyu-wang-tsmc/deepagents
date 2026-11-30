"""用 deepagents 的 coding_router 藍圖跑 open-source-jev 的 coding_report.py：判「這題要不要寫程式」
判得準不準，和 Gemini 3.7 Flash 比。

子命令和參數都和 open-source-jev 的一樣，只是 --classifier 沒給時問藍圖
（怎麼問見 blueprint_classifier.py）：

    python coding_report.py run      [-n N] [--only ...]   問每個資料集的題目
    python coding_report.py status                         哪些資料集已經有結果
    python coding_report.py report   [--threshold T]       印報表、寫 Excel、畫 ROC
    python coding_report.py compare  [--classifiers ...]   總表：藍圖的指標、各 classifier 的
                                                           coding 率

判 coding 的門檻是藍圖的 coding_router.min_coding（預設 0.5，和 open-source-jev 一樣）。
compare 預設比藍圖和 gemini-3.7-flash。Gemini 的結果用 run --classifier gemini-3.7-flash 跑，照
open-source-jev 原本的方式問，放在 results/coding/gemini-3.7-flash/（和 open-source-jev 共用）。
要看藍圖和直接問 h2o 差多少，三個一起比：

    python coding_report.py compare \\
        --classifiers deepagents-h2o-lightning-4b h2o-lightning-4b gemini-3.7-flash

結果在 results/coding/<classifier>/；compare 的總表寫到
results/<藍圖的 classifier>/coding/compare.xlsx，不會蓋掉 open-source-jev 自己的
results/coding/compare.xlsx。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import blueprint_classifier as bridge

if TYPE_CHECKING:
    from pathlib import Path

report = bridge.load_report("coding_report")
report.THRESHOLD = bridge.threshold("coding_router.min_coding")
report.LABELS[bridge.NAME] = "Jev（deepagents 藍圖）判斷coding率"


def result_dir(classifier: str) -> Path:
    """每個 classifier 的結果照原本放在 results/coding/<classifier>/。"""
    return bridge.common.RESULTS_DIR / "coding" / classifier


# compare 把總表寫到 RESULTS_DIR/coding/compare.xlsx：RESULTS_DIR 換成 results/<NAME>/，
# 各 classifier 的結果還是從 result_dir 讀
report.result_dir = result_dir
report.RESULTS_DIR = bridge.common.RESULTS_DIR / bridge.NAME

if __name__ == "__main__":
    bridge.default_args(
        {
            "run": ("--classifier", bridge.NAME),
            "status": ("--classifier", bridge.NAME),
            "report": ("--classifier", bridge.NAME),
            "compare": ("--classifiers", bridge.NAME, "gemini-3.7-flash"),
        }
    )
    report.main()
