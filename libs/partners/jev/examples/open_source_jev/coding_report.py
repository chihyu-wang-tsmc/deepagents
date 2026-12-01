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
compare 預設比藍圖和 gemini-3.7-flash。Gemini 的結果要先在這裡跑
（照 open-source-jev 原本的方式問 Gemini）：

    python coding_report.py run --classifier gemini-3.7-flash

要看藍圖和直接問 h2o 差多少，再跑 run --classifier h2o-lightning-4b，三個一起比：

    python coding_report.py compare \\
        --classifiers deepagents-h2o-lightning-4b h2o-lightning-4b gemini-3.7-flash

結果寫在這個資料夾的 results/coding/<classifier>/，compare 的總表是 results/coding/compare.xlsx。
"""

from __future__ import annotations

import blueprint_classifier as bridge

report = bridge.load_report("coding_report")
report.THRESHOLD = bridge.threshold("coding_router.min_coding")
report.LABELS[bridge.NAME] = "Jev（deepagents 藍圖）判斷coding率"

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
