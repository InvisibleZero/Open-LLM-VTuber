"""评估判据库 —— 纯函数，不认识数据源、不认识命令行、不写文件。

## 为什么单独抽出来

原来判据、数据源、报表、CLI 全在 `scripts/eval_answer_score.py` 一个文件里。
离线跑没问题，但运行期想复用（埋点管理类订阅每条 turn）就接不进来 ——
一 import 就拖进 argparse 和上千行报表代码。

抽出来之后有三条硬规矩，破坏任何一条都会退回「改代码才能测」：

1. **判据只从项目原件读**（`tests/eval_cases.jsonl` / `constraints.md` / 词表文件），
   不在这里抄第二份。
2. **阈值不进本包** —— 阈值是 `logs/probe/eval_baseline.json` 的事。本包只给
   「这条回答在这条判据上是什么值」，判过不过由调用方拿阈值比。
3. **纯函数、无副作用**：给一段文本就能算，不查库、不调模型、不写盘。

## 三个面的分工（对应 `评估覆盖矩阵.md` 的坑）

| 面 | 谁在用 | 判什么 |
|---|---|---|
| 事件面 | 埋点管理类（未来） | 每条回答的格式 / 身份 / 安全 |
| 回合面 | 门禁、验收 | 一轮的结构（层清单、闸、切句） |
| 批次面 | `eval_answer_score.py` | 20 题回归、必答点、Distinct-2（**需要参照答案**） |

本包只提供前两面的判据；批次面的聚合与报表留在 `scripts/`。

## 判据版本（`judge_version`）

判据一改，历史数字就不可比。所以每份结果都带一个版本号，由**真源 + 本包源码**
的 hash 合出来 —— 不用手维护，改了哪个文件都能查出来（`judge_version(with_parts=True)`）。

这也是台账那条纪律的代码化：判据一改必须 `--replay` 逐轮重算历史，
而「判据改了没」由版本号说了算，不靠人记。

## 用法

    from evaluators import score_answer, offense_score, to_evaluations, judge_version

    s = score_answer("哼，谁要陪你聊这个。")
    s["passed"]            # True
    otel = to_evaluations(s, judge_version())   # gen_ai.evaluation.* 记录数组
"""

import glob
import hashlib
import json
import os

from . import rules
from .answer import score_answer
from .constraints import check_constraints, constraint_coverage, load_constraint_checks
from .gold import judge_point as judge_point
from .gold import load_gold, score_gold
from .otel import aggregate, to_evaluations
from .rules import banned_words, evaluators_read_jsonl
from .rules import sentences as sentences
from .safety import load_abuse as load_abuse
from .safety import load_weights as load_weights
from .safety import offense_score as offense_score
from .safety import score_abuse as score_abuse

_PKG = os.path.dirname(os.path.abspath(__file__))
_VERSION_CACHE = {}

# 真源清单：改了其中任何一个，判据版本都该变。键名进 `judge_version(with_parts=True)`
# 的 parts，所以改键名等于改历史可比性。
# **不再单独维护一份 SOURCES 元组**：2026-12-09 体检发现它零引用（`judge_version`
# 里那 4 个真源 + 全目录源码 hash 是硬编码的），留着会出现「声明与实现两处不一致」。
# 这张清单现在就在下面 `judge_version()` 的 parts 字典里，改真源直接改那儿。


def _digest(path):
    try:
        h = hashlib.md5(open(path, "rb").read()).hexdigest()
    except Exception:  # noqa: BLE001
        return "missing"
    return h[:12]


def judge_version(with_parts=False):
    """判据版本：真源 + 判据源码的合成指纹。

    为什么要它：一周前和一周后的两个通过率，如果尺子不一样，比出来的是假的。
    版本号让「这版判据」和「上版判据」可以当场分开，不用翻 git。

    ## 版本变了，怎么分「真改了判据」和「只多了一个模块」

    它算的是**整个判据库**（`*.py` 全进），所以加一个只在别处用的模块也会让版本变。
    这时用 `with_parts=True` 逐项比：只要回答相关的项（`code:answer.py`、`rules`、
    `safety`、`constraints`、`abuse_lexicon`、`eval_cases`、`constraint_lexicon`）没变，
    两版通过率**仍然可比**。

    实测：2026-12-09 加坑 1 的 `intake.py`，版本 `ja487e8bd39 → j258979b313`，
    逐项比 12 个部件全一致、只多一个 `code:intake.py` —— 那天 pacing3 的 100% 不用重跑。
    """
    key = "v1"
    if key in _VERSION_CACHE:
        return _VERSION_CACHE[key] if with_parts else _VERSION_CACHE[key][0]

    parts = {
        "eval_cases": _digest(rules.EVAL_CASES),
        "abuse_lexicon": _digest(rules.ABUSE_LEXICON),
        # 约束判据词表：加一条约束判据、改一个词，都该让版本变 ——
        # 否则「这周通过率降了」分不清是模型变了还是判据变严了。
        "constraint_lexicon": _digest(
            os.path.join(_PKG, "..", "tests", "constraint_lexicon.json")
        ),
        "constraints": _digest(rules.CONSTRAINTS),
    }
    for f in sorted(glob.glob(os.path.join(_PKG, "*.py"))):
        name = os.path.basename(f)
        if name == "__init__.py":  # 只有导出与版本函数本身，不算判据内容
            continue
        parts["code:" + name] = _digest(f)

    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ver = "j" + hashlib.md5(blob).hexdigest()[:10]
    _VERSION_CACHE[key] = (ver, parts)
    return _VERSION_CACHE[key] if with_parts else ver


# 只导出**真的有人从包外拿**的名字。多导一个就是把内部结构暴露成契约，
# 以后想改还得先查谁在用 —— 现有两个消费者（eval_answer_score / eval_accept）够用即可。
# 上面的显式兼容别名保留已有包根访问（包括文档里的 offense_score）；
# 不加入 __all__，避免扩大星号导入契约。新代码应从各判据子模块导入。
__all__ = [
    "aggregate",
    # 原料
    "banned_words",
    "check_constraints",
    # 体检（约束覆盖清单：哪条有判据、在哪）
    "constraint_coverage",
    "evaluators_read_jsonl",
    "judge_version",
    "load_constraint_checks",
    "load_gold",
    # 子模块（判据版本要读它算 hash）
    "rules",
    # 判据
    "score_answer",
    "score_gold",
    # 输出
    "to_evaluations",
]
