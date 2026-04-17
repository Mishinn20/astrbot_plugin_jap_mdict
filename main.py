"""
astrbot_plugin_jap_mdict
基于本地 MDX 词典文件的日语查词插件。
v0.4.2: 增加 /da 主动 AI 专家模式，重构统一 AI 提示词逻辑。
"""

import os
import re
import asyncio
from pathlib import Path
from typing import Optional, List, Tuple

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, register

# 依赖检查
try:
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        from pyglossary import Glossary as _PygGlossary
    _PygGlossary.init()
    PYGLOSSARY_AVAILABLE = True
except ImportError:
    PYGLOSSARY_AVAILABLE = False

try:
    import zhconv
    ZHCONV_AVAILABLE = True
except ImportError:
    ZHCONV_AVAILABLE = False

# 常量
_SHINJITAI_MAP = str.maketrans("樱团龙转传铁驿响变量", "桜団竜転伝铁駅响变量")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")

def _html_to_text(html: str) -> str:
    if not html: return ""
    
    # 1. 移除不相干的样式和脚本块
    text = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    
    # 2. 结构化处理：针对不同词典的特征类名进行换行处理
    text = re.sub(r"<(?:div|p|li|tr|h[1-6])[^>]*(?:MeaningG|def|exam|head|tags)[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<(?:div|p|li|tr|h[1-6])[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    
    # 3. 序号与特殊标记处理
    text = re.sub(r"<span[^>]*BF FM[^>]*>(\d+)</span>", r"\n\1. ", text, flags=re.IGNORECASE)
    text = re.sub(r"<sep>.*?</sep>", " ", text, flags=re.IGNORECASE)
    text = text.replace("▲", "\n  ▲ ")

    # 4. 彻底去掉所有 HTML 标签
    text = _HTML_TAG_RE.sub("", text)
    
    # 5. 处理转义字符
    text = text.replace("&nbsp;", " ").replace("&bull;", "•")
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    
    # 6. 行清理：整理碎裂的换行，并确保序号和例句另起一行
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join([line for line in lines if line]) # 去掉多余空行
    
    # 最后精细化修正：确保序号、例句前缀后有呼吸空间
    text = re.sub(r"(\d+\.)", r"\n\1", text)
    
    return text.strip()

class MdxDict:
    def __init__(self, name: str, mdx_path: str):
        self.name = name
        self.mdx_path = mdx_path
        self._index: Optional[dict[str, str]] = None
        self._loading = False

    def _load_sync(self):
        from pyglossary import Glossary
        glos = Glossary()
        glos.read(self.mdx_path, direct=False)
        index = {}
        for entry in glos:
            defi = entry.defi
            for word in entry.l_word:
                k = word.strip().lower()
                if k: index[k] = defi
        return index

    async def ensure_loaded(self):
        if self._index is not None: return
        if self._loading:
            while self._index is None: await asyncio.sleep(0.5)
            return
        
        self._loading = True
        logger.info(f"[jap_mdict] 正在加载词典: {self.name}...")
        try:
            loop = asyncio.get_event_loop()
            self._index = await loop.run_in_executor(None, self._load_sync)
            logger.info(f"[jap_mdict] {self.name} 加载完毕 ({len(self._index)}条)")
        except Exception as e:
            logger.error(f"[jap_mdict] {self.name} 加载失败: {e}")
            self._index = {}
        finally:
            self._loading = False

    async def lookup(self, word: str) -> Optional[str]:
        await self.ensure_loaded()
        val = self._index.get(word.strip().lower())
        if val and val.startswith("@@@LINK="):
            val = self._index.get(val[8:].strip().lower(), val)
        return _html_to_text(val) if val else None

    async def rev_lookup(self, query: str, limit: int = 5) -> List[Tuple[str, str]]:
        await self.ensure_loaded()
        q = query.strip().lower()
        if not q: return []
        
        core_pat = re.compile(r"<(?:span class=\"cn\"|dfzh)>[^<]*" + re.escape(q) + r"[^<]*</(?:span|dfzh)>", re.IGNORECASE)
        candidates = []
        for k, defi in self._index.items():
            score = 0
            if q in k: score = 100
            if q in defi.lower():
                if score < 80 and core_pat.search(defi): score = 80
                elif score == 0: score = 10
            if score > 0:
                candidates.append((k, defi, score))
        
        if not candidates: return []
        candidates.sort(key=lambda x: (-x[2], len(x[0])))
        
        final_res = []
        seen_words = set()
        for k, defi, score in candidates:
            if k in seen_words: continue
            clean_text = _html_to_text(defi)
            idx = clean_text.lower().find(q)
            if idx == -1: continue 
            snippet = clean_text[max(0, idx-10):idx+40].replace("\n", " ")
            final_res.append((k, snippet))
            seen_words.add(k)
            if len(final_res) >= limit: break
        return final_res

@register("jap_mdict", "shijinkarusui", "本地MDX词典插件", "0.4.2")
class JapMDictPlugin(Star):
    # 统一 AI 专家提示词：精通黑话、俚语和亚文化，不带 Emoji
    AI_EXPERT_PROMPT = (
        "你是一位深耕日本亚文化、网络黑话、方言及禁忌语的日语专家。"
        "请为用户详细解释给出的日语词汇，包括其基本含义、使用场合、是否带有贬义或冒犯性。"
        "如果是网络用语，请说明其来源（如 5ch, Twitter, NicoNico, pixiv）。"
        "回复应简洁、精准、地道，且不使用任何 Emoji 图案，避免生硬的翻译腔。"
    )

    def __init__(self, context: Context, config: dict = None):
        super().__init__(context)
        self.config = config or {}
        self._dicts: list[MdxDict] = []
        self._init_dicts()
        asyncio.create_task(self.preload_all())

    def _resolve_path(self, path_str: str) -> str:
        p = Path(path_str)
        if p.is_absolute(): return str(p)
        data_dir = getattr(getattr(self.context, "base_config", None), "data_dir", None)
        if data_dir: return str(Path(data_dir) / path_str)
        return str(Path(__file__).parent.parent.parent / path_str)

    def _init_dicts(self):
        configs = self.config.get("mdx_dicts", [{"name": "日汉双解", "path": "dist/nihann"}, {"name": "小学馆日汉", "path": "dist/syogakukan2"}])
        for entry in configs:
            name, p = entry.get("name"), self._resolve_path(entry.get("path"))
            if os.path.isdir(p):
                for f in os.listdir(p):
                    if f.lower().endswith(".mdx"):
                        self._dicts.append(MdxDict(name, os.path.join(p, f)))
                        break
            elif os.path.exists(p):
                self._dicts.append(MdxDict(name, p))

    async def preload_all(self):
        for d in self._dicts:
            await d.ensure_loaded()

    @filter.command("d")
    async def cmd_d(self, event: AstrMessageEvent, word: str = None):
        """/d <词条> — 查询本地词典 (无果时自动触发 AI)"""
        if not word:
            yield event.plain_result("请输入要查询的单词。示例：/d 樱花")
            return
        
        candidates = [word]
        if ZHCONV_AVAILABLE: candidates.append(zhconv.convert(word, "zh-hant"))
        sj = word.translate(_SHINJITAI_MAP)
        if sj not in candidates: candidates.append(sj)
        
        lines, found = [word], False
        for d in self._dicts:
            for w in candidates:
                res = await d.lookup(w)
                if res:
                    found = True
                    lines.append(f"\n【{d.name}】\n{res[:800] + '...' if len(res)>800 else res}")
                    break
        
        if found:
            yield event.plain_result("\n".join(lines))
        else:
            yield event.plain_result(f"本地词典未查到 '{word}'，正在请教 AI 专家...")
            yield event.request_llm(
                prompt=f"请详细解释日语词汇/短语：'{word}'",
                system_prompt=self.AI_EXPERT_PROMPT
            )

    @filter.command("da")
    async def cmd_da(self, event: AstrMessageEvent, word: str = None):
        """/da <词条> — 直接启用 AI 日语专家模式专用指令"""
        if not word:
            yield event.plain_result("用法：/da <词条>")
            return
        
        yield event.plain_result(f"已启用 AI 专家模式，正在深度解析 '{word}'...")
        yield event.request_llm(
            prompt=f"请详细解释日语词汇/短语：'{word}'",
            system_prompt=self.AI_EXPERT_PROMPT
        )

    @filter.command("dr")
    async def cmd_dr(self, event: AstrMessageEvent, query: str = None):
        """/dr <含义> — 反向查询"""
        if not query:
            yield event.plain_result("用法：/dr <含义>")
            return
        
        lines, found = [f"反向查询: {query}"], False
        for d in self._dicts:
            res = await d.rev_lookup(query)
            if res:
                found = True
                lines.append(f"\n【{d.name} 相关】")
                for i, (w, snp) in enumerate(res):
                    lines.append(f"{i+1}. {w} : ...{snp}...")
        
        if not found: lines.append("\n未搜索到相关条目。")
        yield event.plain_result("\n".join(lines))
