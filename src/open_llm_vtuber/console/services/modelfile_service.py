"""Modelfile 的路径选择、文本构建、写入、解析与采样参数转换。

从 panel.py 的 Modelfile 域抽出，刻意不依赖 panel / panel_events：
- 解析只吃整段文本，不选路径、不读文件；
- 参数转换只做类型归一，不碰配置、不写文件；
- 路径选择只收发目录、兜底名与模型名，不读 conf、不拼真实 AI_ROOT；
- 写入只接收已解析的字段、目标路径和原子写回调，不自己选目标、不落真实模型目录。

关键行为（与旧 panel 逐字一致，勿改）：
- 路径顺序：当前模型同名文件 → 目录里最近修改的 Modelfile.* → 兜底名；
  模型名的 ``:tag`` 后缀先去掉；目录不存在或没有候选时直接兜底；
- 写入目标：当前模型有名字就 ``Modelfile.<slug>``（允许新建），
  没名字才退回路径选择函数 —— 绝不把最近改过的那份当成目标覆盖；
- 文本顺序：FROM、空行、TEMPLATE、空行、SYSTEM、空行、NUM_PARAMS 顺序、
  其余参数按入参顺序；值为 None / "" 的参数跳过（0 保留）；keep_stops 为真时
  按解析出的 stops 顺序追加 stop 行；整段 rstrip 后补一个换行；
- SYSTEM 内容只 strip("\\n")，不 strip 空格；空白 system 整段省略；
- FROM / TEMPLATE / SYSTEM 各取第一个匹配；
- 逐行用 ``^\\s*PARAMETER\\s+(\\S+)\\s+(.+?)\\s*$`` 匹配，stop 收集进列表，
  其余写进 params（重复键后者覆盖前者，未知参数也保留）；
- stops 为空时回退默认列表 ``['"<|im_end|>"', '"<|im_start|>"']``，顺序不变；
- coerce_param 只把 NUM_PARAMS 及 repeat_last_n / num_predict / num_ctx 转数字：
  bool → int；数值型里 temperature / top_p / min_p / repeat_penalty 保持 float，
  其余取整；非数字键原样返回。

兼容替换点：panel 调用时会把自己的 MF_RE_* / NUM_PARAMS / 目录 / 兜底名 /
路径函数 / 原子写回调注入进来，外部 monkeypatch panel 上这些名字仍然生效。
"""

import os
import re

# 与 panel.NUM_PARAMS 保持一致（顺序即写回顺序，勿改）。
NUM_PARAMS = [
    "temperature",
    "top_p",
    "min_p",
    "repeat_penalty",
    "repeat_last_n",
    "num_predict",
    "num_ctx",
]

MF_RE_SYSTEM = re.compile(r'SYSTEM\s+"""(.*?)"""', re.DOTALL)
MF_RE_TEMPLATE = re.compile(r'TEMPLATE\s+"""(.*?)"""', re.DOTALL)
MF_RE_FROM = re.compile(r"^\s*FROM\s+(.+)$", re.MULTILINE)
MF_RE_PARAM = re.compile(r"^\s*PARAMETER\s+(\S+)\s+(.+?)\s*$")

DEFAULT_STOPS = ['"<|im_end|>"', '"<|im_start|>"']


def parse_modelfile_text(
    txt,
    *,
    re_from=None,
    re_template=None,
    re_system=None,
    re_param=None,
    default_stops=None,
):
    """把整段 Modelfile 文本解析成面板契约字典。

    默认用模块内编译好的正则与 stop 列表；panel 会把自身命名空间里的同名对象
    注入进来，使外部 monkeypatch 仍然生效。
    """
    pat_from = MF_RE_FROM if re_from is None else re_from
    pat_template = MF_RE_TEMPLATE if re_template is None else re_template
    pat_system = MF_RE_SYSTEM if re_system is None else re_system
    pat_param = MF_RE_PARAM if re_param is None else re_param
    stops_default = DEFAULT_STOPS if default_stops is None else default_stops

    from_m = pat_from.search(txt)
    tpl_m = pat_template.search(txt)
    sys_m = pat_system.search(txt)
    params, stops = {}, []
    for line in txt.splitlines():
        m = pat_param.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if k == "stop":
            stops.append(v)
        else:
            params[k] = v
    return {
        "from": from_m.group(1).strip() if from_m else "",
        "template": tpl_m.group(1) if tpl_m else "",
        "system": sys_m.group(1).strip("\n") if sys_m else "",
        "params": params,
        "stops": stops or list(stops_default),
    }


def coerce_param(k, v, num_params=None):
    """把参数值归一成运行时需要的数字类型；范围外的键原样返回。

    ``num_params`` 可注入字段白名单；缺省时按模块级 ``NUM_PARAMS``
    （调用时读取），保持默认行为不变。
    """
    params = NUM_PARAMS if num_params is None else num_params
    if k in params or k in ("repeat_last_n", "num_predict", "num_ctx"):
        if isinstance(v, bool):
            return int(v)
        f = float(v)
        return (
            int(f)
            if f == int(f)
            and k not in ("temperature", "top_p", "min_p", "repeat_penalty")
            else f
        )
    return v


def model_slug(model_name):
    """模型名去掉 ``:tag`` 后缀，作为 Modelfile 的文件名后缀。"""
    return re.sub(r":.*$", "", model_name or "")


def modelfile_path(model_dir, fallback, model_name):
    """选线上模型对应的 Modelfile。

    顺序：当前线上模型同名文件 → 最近修改的那份 → 兜底名。
    模型改名/换模型后自动跟上；目录不存在或没有候选时直接返回 ``fallback``。
    """
    slug = model_slug(model_name)
    if slug:
        p = os.path.join(model_dir, f"Modelfile.{slug}")
        if os.path.isfile(p):
            return p
    if os.path.isdir(model_dir):
        ds = [
            os.path.join(model_dir, f)
            for f in os.listdir(model_dir)
            if f.startswith("Modelfile.") and os.path.isfile(os.path.join(model_dir, f))
        ]
        if ds:
            return max(ds, key=os.path.getmtime)
    return fallback


def modelfile_target(model_dir, model_name, path_fn):
    """写入目标：优先线上模型同名文件；没有就按这个名字新建。

    和 modelfile_path 的区别是「不往别的模型身上写」—— 当前模型还没自己的
    Modelfile 时，新建 ``Modelfile.<模型名>``，而不是把最近改过的那份覆盖掉。
    模型名为空时退回 ``path_fn``（panel 传入自己的 modelfile_path，保持替换点）。
    """
    slug = model_slug(model_name)
    if slug:
        return os.path.join(model_dir, f"Modelfile.{slug}")
    return path_fn()


def build_modelfile_text(system, params, current, keep_stops=True, num_params=None):
    """按旧 panel 的字段顺序拼出整段 Modelfile 文本（不写文件）。

    ``current`` 是 parse_modelfile_text 的返回值；``num_params`` 可注入字段
    白名单，缺省按模块级 ``NUM_PARAMS``（调用时读取）。
    """
    order_list = NUM_PARAMS if num_params is None else num_params
    lines = [f"FROM {current['from']}", ""]
    if current["template"]:
        lines += ['TEMPLATE """' + current["template"] + '"""', ""]
    if system.strip():
        lines += ['SYSTEM """' + system.strip("\n") + '"""', ""]
    order = order_list + [k for k in params if k not in order_list]
    for k in order:
        if k in params and params[k] not in (None, ""):
            lines.append(f"PARAMETER {k} {params[k]}")
    if keep_stops:
        for s in current["stops"]:
            lines.append(f"PARAMETER stop {s}")
    return "\n".join(lines).rstrip() + "\n"


def write_modelfile(
    system, params, current, target, write, keep_stops=True, num_params=None
):
    """构建并原子写入 Modelfile，返回写入的整段文本。

    ``current`` / ``target`` 由调用方先算好（panel 在此注入自己的
    parse_modelfile / modelfile_target，替换点仍然生效）；``write(path, text)``
    是原子写回调，异常原样向上抛。
    """
    text = build_modelfile_text(
        system, params, current, keep_stops=keep_stops, num_params=num_params
    )
    write(target, text)
    return text
