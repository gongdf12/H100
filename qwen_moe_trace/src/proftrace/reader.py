"""GB 级 Chrome Trace 流式读取（单遍、常数内存）。

设计
----
* 不 ``json.load`` 整个文件，也不用逐字节扫描找括号（Python 循环扫 3.5GB 要几十秒）。
  改用标准库 json 的 C 扫描器 ``JSONDecoder.raw_decode``：它在 C 里定位一个对象的
  结束位置并直接返回 dict，我们只负责切出原始文本 —— **一遍扫描同时完成定位+解析**。
* 产出 ``(raw_text, dict)``：raw_text 用于 pass-through 输出（未修改事件原样写回，
  13.8M 次重新序列化的开销直接省掉）。
* 支持 ``.json`` / ``.json.gz``；顶层元信息（deviceProperties 等）解析到 ``.meta``。
"""
from __future__ import annotations

import gzip
from json import JSONDecoder
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

_DEC = JSONDecoder()
_CHUNK = 4 << 20
_WS = " \t\r\n,"


class TraceReader:
    """迭代 ``traceEvents``：产出 ``(raw_text, dict)``。"""

    def __init__(self, path: str | Path, chunk_size: int = _CHUNK) -> None:
        self.path = Path(path)
        self.chunk_size = chunk_size
        self.meta: Dict[str, Any] = {}
        self.n_events = 0
        self.n_bytes = 0

    # ------------------------------------------------------------------ meta
    def _parse_prefix(self, blob: str, cut: int) -> None:
        t = blob[:cut].rstrip()
        cands = []
        if t.endswith(","):
            # 真实 kineto 文件的前缀通常停在 "baseTimeNanoseconds": <数字>, 这种
            # 「完整 key:value + 逗号」处，直接补右括号就是合法 JSON。不要只试
            # null}（那要求前缀停在 key 或未闭合的 value 上），否则 deviceProperties
            # 整段会解析失败、meta 退化成空字典。
            cands.append(t[:-1] + "}")
            cands.append(t[:-1] + "null}")
        if t.endswith("{"):
            cands.append("{}")
        cands.append(t + "null}")
        for cand in cands:
            try:
                d = _DEC.decode(cand)
            except ValueError:
                continue
            if isinstance(d, dict):
                self.meta = {k: v for k, v in d.items() if k != "traceEvents"}
                return

    # ------------------------------------------------------------- iteration
    def _open(self):
        if str(self.path).endswith(".gz"):
            return gzip.open(self.path, "rt", encoding="utf-8", errors="replace")
        return open(self.path, "rt", encoding="utf-8", errors="replace")

    def __iter__(self) -> Iterator[Tuple[str, Dict[str, Any]]]:
        dec = _DEC
        cs = self.chunk_size
        with self._open() as f:
            buf = f.read(cs)
            self.n_bytes += len(buf)
            k = buf.find('"traceEvents"')
            while k < 0:
                more = f.read(cs)
                if not more:
                    return
                self.n_bytes += len(more)
                buf += more
                k = buf.find('"traceEvents"')
            if not self.meta:
                self._parse_prefix(buf, k)
            j = buf.find("[", k)
            while j < 0:
                more = f.read(cs)
                if not more:
                    return
                self.n_bytes += len(more)
                buf += more
                j = buf.find("[", k)
            buf = buf[j + 1:]
            pos = 0
            eof = False
            while True:
                n = len(buf)
                while pos < n and buf[pos] in _WS:
                    pos += 1
                if pos >= n:
                    if eof:
                        return
                    more = f.read(cs)
                    if not more:
                        return
                    self.n_bytes += len(more)
                    buf = buf[pos:] + more
                    pos = 0
                    continue
                if buf[pos] == "]":
                    return
                try:
                    obj, end = dec.raw_decode(buf, pos)
                except ValueError:
                    if eof:
                        return
                    more = f.read(cs)
                    if not more:
                        eof = True
                        continue
                    self.n_bytes += len(more)
                    buf = buf[pos:] + more
                    pos = 0
                    continue
                raw = buf[pos:end]
                pos = end
                self.n_events += 1
                yield raw, obj
