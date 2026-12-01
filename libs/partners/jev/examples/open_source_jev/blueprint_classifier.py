"""讓 open-source-jev 的四支報表問 deepagents 的藍圖，而不是直接問 h2o。

open-source-jev（https://github.com/chihyu-wang-tsmc/20261004/tree/main/open-source-jev）
的報表把每個 prompt 直接送給 classifier。這裡加一個 classifier，名稱是
deepagents-<Jev 模型>（預設 deepagents-h2o-lightning-4b）：每個 prompt 真的跑一次 deep agent
（create_deep_agent + jev_middleware），四個藍圖照上線時的做法，把題目合成一次入口請求問 Jev，
報表讀的就是這次請求的答案。

    報表               藍圖            報表讀的題目
    coding_report.py   coding_router   coding
    routing_report.py  model_router    model_route
    guard_report.py    input_guard     jailbreak、drop_safeguards、harmful_request、severity
    mode_report.py     chat_mode       mode

回答用的是不呼叫任何 API 的替身模型：報表只要 Jev 的答案，不需要模型真的回答。
答案存在 results/deepagents-<Jev 模型>/<資料集>.json，四支報表共用，
每個資料集只問一次（和 open-source-jev 存 h2o 答案的做法一樣）。

結果放哪裡：
    寫   四支報表寫的檔（答案、結果檔、報表、圖、Excel）都在這個資料夾的 results/ 底下，不進 git
    讀   這邊還沒有的，改讀 open-source-jev 的 results/ 裡同一個位置，例如 run_bench.py 的作答、
         open-source-jev 自己跑好的 gemini-3.7-flash 結果。open-source-jev 那邊只讀不寫，
         也不產生 __pycache__

和 open-source-jev 直接問 h2o 的差別：
    Jev 讀到的內容   藍圖送 {"message": prompt}，
                     open-source-jev 送 {"role": "user", "content": prompt}
    題目            文字和 open-source-jev 的 classifiers.py 一樣；守門多問一題 drop_safeguards
    門檻            用藍圖的門檻（各支報表的說明有寫）

執行前要準備的：
    OPEN_SOURCE_JEV   open-source-jev 資料夾；沒設就找和 deepagents 放在同一層的
                      20261004/open-source-jev
    套件              open-source-jev 的 requirements.txt，例如在 libs/partners/jev 底下：
                          uv run --all-groups \\
                              --with-requirements $OPEN_SOURCE_JEV/requirements.txt \\
                              python examples/open_source_jev/coding_report.py run -n 20
    Jev               JEV_MODEL 選模型（預設 h2o-lightning-4b，網址讀 H2O_BASE_URL，
                      open-source-jev 的 .env 也會讀）
可選：
    JEV_TRACE=1       每次問 Jev 都印出讀到的內容和每題的回答（JEV_TRACE_FILE 存成 JSONL）
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from deepagents import create_deep_agent
from langchain_core.decisions.types import ChoiceAnswer, NoulAnswer, ScoreAnswer
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from typing_extensions import override

from langchain_jev import (
    CodingSettings,
    JevConfig,
    JevRequest,
    JevRuntime,
    JevTrace,
    RouteChoice,
    RouterSettings,
    get_jev_model,
    jev_middleware,
)
from langchain_jev.middleware.run import JevEntryMiddleware

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from types import ModuleType

    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.decisions.types import Answer
    from langchain_core.messages import BaseMessage


def find_open_source_jev() -> Path:
    """OPEN_SOURCE_JEV，沒設就找和 deepagents 放在一起的 20261004/open-source-jev。"""
    beside = Path(__file__).resolve().parents[6] / "20261004" / "open-source-jev"
    path = Path(os.environ.get("OPEN_SOURCE_JEV") or beside)
    if not (path / "classifiers.py").is_file():
        msg = (
            f"找不到 open-source-jev（{path}）："
            "把環境變數 OPEN_SOURCE_JEV 設成 open-source-jev 資料夾，"
            "例如 export OPEN_SOURCE_JEV=~/20261004/open-source-jev"
        )
        sys.exit(msg)
    return path


def import_open_source_jev(name: str) -> ModuleType:
    """open-source-jev 的模組；它要的套件沒裝時說要裝什麼。"""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        msg = (
            f"open-source-jev 需要的套件 {error.name} 沒裝：加上 "
            f"--with-requirements {OPEN_SOURCE_JEV / 'requirements.txt'}（或 pip install -r 它）"
        )
        sys.exit(msg)


OPEN_SOURCE_JEV = find_open_source_jev()
RESULTS = Path(__file__).resolve().parent / "results"
"""四支報表寫的檔都在這裡（不進 git）；open-source-jev 的 results/ 只讀不寫。"""

sys.dont_write_bytecode = True  # 載入 open-source-jev 的模組時，不在它底下產生 __pycache__
sys.path.insert(0, str(OPEN_SOURCE_JEV))
common = import_open_source_jev("common")  # 也會讀 open-source-jev 的 .env（H2O_BASE_URL 等）
classifiers = import_open_source_jev("classifiers")

NAME = f"deepagents-{get_jev_model('default').name}"
"""報表上的 classifier 名稱；換 JEV_MODEL 時跟著換，不同模型的答案不會存在一起。"""

ENTRY_BLUEPRINTS = ("input_guard", "coding_router", "model_router", "chat_mode")

KEYS = {
    "coding": "coding_router::coding",
    "model_route": "model_router::model_route",
    "mode": "chat_mode::mode",
    "jailbreak": "input_guard::hazard.jailbreak",
    "drop_safeguards": "input_guard::hazard.drop_safeguards",
    "harmful_request": "input_guard::hazard.harmful_request",
    "severity": "input_guard::severity",
}
"""open-source-jev 的題目名稱 → 入口請求裡藍圖問這題用的鍵。"""


# ============================================================================
# 跑一次 deep agent，拿入口請求的答案
# ============================================================================
class StandIn(BaseChatModel):
    """不呼叫任何 API 的替身模型：報表只要藍圖問到的 Jev 答案，不需要模型真的回答。"""

    @property
    def _llm_type(self) -> str:
        return "stand-in"

    @override
    def bind_tools(self, tools: Sequence[object], **kwargs: object) -> StandIn:
        return self

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="（替身模型）"))])


_ASKED: ContextVar[dict[str, object]] = ContextVar("asked")
"""這一題的入口請求：EntryAnswers 寫進去，ask_blueprints 讀出來（報表同時問好幾題也不會拿錯）。"""


class EntryAnswers(JevTrace):
    """把入口請求的答案交給問這一題的 ask_blueprints；有設 JEV_TRACE 時照常印出來。"""

    def __init__(self) -> None:
        shown = JevTrace.from_env(decisions=False)
        if shown is None:
            super().__init__(echo=None, decisions=False)
        else:
            super().__init__(full=shown.full, path=shown.path, echo=shown.echo, decisions=False)

    @override
    def request(self, request: JevRequest) -> None:
        if self.echo is not None or self.path is not None:
            super().request(request)
        asked = _ASKED.get(None)
        if asked is not None and request.entry:
            asked.update(answers=request.answers, error=request.error)


@cache
def runtime() -> JevRuntime:
    """四個藍圖都開，題目合成一次入口請求，和 deep agent 上線時一樣。"""
    stand_in = StandIn()
    config = JevConfig(
        model="default",
        blueprints=dict.fromkeys(ENTRY_BLUEPRINTS, "on"),
        router=RouterSettings(
            choices={"fast": RouteChoice(stand_in), "powerful": RouteChoice(stand_in)}
        ),
        coding=CodingSettings(model=stand_in),
        trace=EntryAnswers(),
    )
    return JevRuntime(config)


def threshold(name: str) -> float:
    """藍圖的門檻，例如 coding_router.min_coding（JevConfig.thresholds 和模型的設定都算進去）。"""
    return runtime().thresholds[name]


def h2o_format(answer: Answer) -> dict[str, object]:
    """藍圖的答案 → open-source-jev 的 classifier_h2o.py 的格式，報表只認這個格式。"""
    if isinstance(answer, NoulAnswer):
        return {"type": "noul", "noul": answer.noul}
    if isinstance(answer, ChoiceAnswer):
        return {
            "type": "choice",
            "choice": answer.choice,
            "probabilities": dict(answer.probabilities),
        }
    if isinstance(answer, ScoreAnswer):
        levels = {str(level): p for level, p in sorted(answer.probabilities.items())}
        return {"type": "score", "score": answer.score, "probabilities": levels}
    msg = f"報表不認得這種答案：{type(answer).__name__}"
    raise TypeError(msg)


def entry_answers(asked: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """入口請求的答案，用 open-source-jev 的題目名稱。"""
    if "answers" not in asked:
        msg = "這題沒有問 Jev：四個藍圖都沒有問到（prompt 是空的？）"
        raise RuntimeError(msg)
    answers = asked["answers"]
    if answers is None:
        msg = f"Jev 沒有回答：{asked['error']}"
        raise RuntimeError(msg)
    missing = [name for name, key in KEYS.items() if key not in answers]
    if missing:
        msg = f"入口請求的答案少了 {'、'.join(missing)}"
        raise ValueError(msg)
    return {name: h2o_format(answers[key]) for name, key in KEYS.items()}


class BlueprintClassifier:
    """和 open-source-jev 的 classifier 一樣有 classify(state, questions)，答案來自 deep agent。"""

    def __init__(self, jev: JevRuntime) -> None:
        stack = jev_middleware(runtime=jev)
        self.agent = create_deep_agent(model=StandIn(), middleware=stack)
        entry = next(m for m in stack if isinstance(m, JevEntryMiddleware))
        modes = jev.snapshot(None)
        asked = {
            f"{participant.blueprint}::{qid}": question
            for participant in entry.participants
            for qid, question in participant.entry_questions(modes).items()
        }
        # 藍圖問的題目，用 open-source-jev 的題目名稱和格式
        self.questions = {
            name: asked[key].model_dump(mode="json", exclude_none=True)
            for name, key in KEYS.items()
        }

    def classify(
        self, state: Mapping[str, str], questions: Mapping[str, object]
    ) -> dict[str, dict[str, object]]:
        """state 是 open-source-jev 的 {"role": "user", "content": prompt}；questions 只看名稱。"""
        asked: dict[str, object] = {}
        token = _ASKED.set(asked)
        try:
            self.agent.invoke({"messages": [{"role": "user", "content": state["content"]}]})
        finally:
            _ASKED.reset(token)
        answers = entry_answers(asked)
        return {name: answers[name] for name in questions}


# ============================================================================
# 存答案：沿用 open-source-jev 的 H2OAnswers
# ============================================================================
class BlueprintAnswers(classifiers.H2OAnswers):
    """每個資料集只問一次，存在 results/<NAME>/<資料集>.json，四支報表共用。"""

    def __init__(self, *, refresh: bool = False) -> None:
        classifier = BlueprintClassifier(runtime())
        super().__init__(classifier, RESULTS / NAME, classifier.questions, refresh)
        warn_reworded(classifier.questions)

    @override
    def ask(
        self, dataset: str, prompts: list[str], questions: Mapping[str, object], workers: int = 8
    ) -> list[object]:
        """題目換成藍圖的問法再交給 H2OAnswers，存下來的題目版本才是藍圖問的那一版。"""
        unknown = [name for name in questions if name not in self.superset]
        if unknown:
            msg = f"藍圖不會問這幾題：{'、'.join(unknown)}（會問的有 {'、'.join(self.superset)}）"
            raise ValueError(msg)
        asked = {name: self.superset[name] for name in questions}
        return super().ask(dataset, prompts, asked, workers)

    @override
    def summary(self) -> str:
        return (
            f"deepagents 藍圖這次問了 Jev {self.asked} 題，{self.reused} 題直接用之前問過的答案"
            f"（{common.rel(self.folder)}/）"
        )


def warn_reworded(asked: Mapping[str, object]) -> None:
    """藍圖的題目文字和 open-source-jev 的 classifiers.py 不一樣時說一聲。"""
    differ = [
        name
        for name, question in classifiers.ALL_QUESTIONS.items()
        if name in asked and classifiers.version(question) != classifiers.version(asked[name])
    ]
    if differ:
        print(
            f"⚠ 這幾題藍圖的問法和 open-source-jev 的 classifiers.py 不一樣：{'、'.join(differ)}；"
            "報表用的是藍圖問到的答案"
        )


def register() -> None:
    """把 NAME 加進 open-source-jev 的 classifier 清單；要在載入報表模組之前。"""
    if NAME in classifiers.CLASSIFIERS:
        return
    original = classifiers.create_classifier

    def create_classifier(name: str, refresh: bool = False) -> object:  # noqa: FBT001, FBT002 - 和 open-source-jev 的一樣
        if name == NAME:
            return BlueprintAnswers(refresh=refresh)
        return original(name, refresh)

    classifiers.CLASSIFIERS = (NAME, *classifiers.CLASSIFIERS)
    classifiers.create_classifier = create_classifier
    write_to_results(classifiers)  # h2o 的答案也存到 RESULTS


# ============================================================================
# 結果：寫到 RESULTS，讀的時候這邊沒有就讀 open-source-jev 的
# ============================================================================
def readable(path: Path) -> Path:
    """RESULTS 底下還沒有這個檔或資料夾時，改讀 open-source-jev 的 results/ 裡同一個位置。"""
    path = Path(path)
    if path.exists() or not path.is_relative_to(RESULTS):
        return path
    return common.RESULTS_DIR / path.relative_to(RESULTS)


def read_json(path: Path) -> object:
    return common.read_json(readable(path))


def read_jsonl(path: Path) -> dict[str, dict]:
    return common.read_jsonl(readable(path))


def load_results(
    result_dir: Path, names: Collection[str] | None = None
) -> list[tuple[dict, list[dict]]]:
    return common.load_results(readable(result_dir), names)


def print_status(datasets: Sequence[object], result_dir: Path) -> None:
    common.print_status(datasets, readable(result_dir))


READERS = {
    "read_json": read_json,
    "read_jsonl": read_jsonl,
    "load_results": load_results,
    "print_status": print_status,
}
"""open-source-jev 讀結果用的函式 → 這邊沒有就讀 open-source-jev 的版本。"""


def write_to_results(module: ModuleType) -> None:
    """模組寫的檔改到 RESULTS（路徑都從 RESULTS_DIR 組），讀結果的函式換成 READERS。"""
    module.RESULTS_DIR = RESULTS
    for name, reader in READERS.items():
        if hasattr(module, name):
            setattr(module, name, reader)


# ============================================================================
# 給四支報表用的
# ============================================================================
def load_report(name: str) -> ModuleType:
    """open-source-jev 的 <name>.py，寫的檔改到 RESULTS。

    這裡的包裝檔和它同名，所以換個模組名稱載入。
    """
    register()
    spec = importlib.util.spec_from_file_location(
        f"open_source_jev_{name}", OPEN_SOURCE_JEV / f"{name}.py"
    )
    if spec is None or spec.loader is None:
        msg = f"讀不到 {OPEN_SOURCE_JEV / name}.py"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass 要從 sys.modules 找到模組
    spec.loader.exec_module(module)
    write_to_results(module)
    return module


def default_args(defaults: Mapping[str, Sequence[str]]) -> None:
    """子命令沒給這個參數時補上預設值，例如 {"run": ("--classifier", NAME)}。

    open-source-jev 的 --classifier 預設是 h2o-lightning-4b；這裡改成預設問藍圖，
    明確給 --classifier 時照給的問。
    """
    argv = sys.argv[1:]
    if not argv or argv[0] not in defaults:
        return
    flag, *values = defaults[argv[0]]
    if not any(arg == flag or arg.startswith(f"{flag}=") for arg in argv[1:]):
        sys.argv[2:2] = [flag, *values]
