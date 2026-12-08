"""Bilingual (English / Chinese) UI and report labels for Paper AI Detector."""
from __future__ import annotations

from .engine import ELEVATED, HIGH, HUMAN

SUPPORTED_LANGS = ("en", "zh")

TIER_LABELS = {
    "en": {
        HIGH: "High · 1% cutoff",
        ELEVATED: "Elevated · 5% cutoff",
        HUMAN: "Human-consistent",
        "INSUFFICIENT_LENGTH": "Insufficient length",
        "TOO_SHORT": "Too short",
    },
    "zh": {
        HIGH: "高风险 · 1% 误报阈值",
        ELEVATED: "偏高风险 · 5% 误报阈值",
        HUMAN: "与人类写作一致",
        "INSUFFICIENT_LENGTH": "句数不足",
        "TOO_SHORT": "篇幅过短",
    },
}

GENRE_LABELS = {
    "en": {
        "auto": "Auto-Detect Genre (Recommended)",
        "Empirical_Research": "Empirical Research",
        "Review_Survey": "Review / Survey",
        "ClinicalTrial_MetaAnalysis": "Clinical Trial / Meta-Analysis",
        "BriefLetter_Communication": "Brief Letter / Communication",
        "Perspective_Thematic": "Perspective / Thematic",
    },
    "zh": {
        "auto": "自动识别体裁（推荐）",
        "Empirical_Research": "实证研究论文 (Empirical Research)",
        "Review_Survey": "综述 / 评述 (Review / Survey)",
        "ClinicalTrial_MetaAnalysis": "临床试验 / 荟萃分析 (Clinical Trial / Meta-Analysis)",
        "BriefLetter_Communication": "短讯 / 快报 (Brief Letter / Communication)",
        "Perspective_Thematic": "观点 / 专题评论 (Perspective / Thematic)",
    },
}

DISCIPLINE_LABELS = {
    "en": {
        "EcoEnv": "EcoEnv · Ecology & Environment",
        "BioMed": "BioMed · Biomedicine & Life Sciences",
        "PhysEng": "PhysEng · Physics & Engineering",
        "CompAI": "CompAI · Computer Science & AI",
        "EarthHydro": "EarthHydro · Earth & Hydrology",
        "EconSoc": "EconSoc · Economics & Social Sciences",
    },
    "zh": {
        "EcoEnv": "EcoEnv · 生态与环境",
        "BioMed": "BioMed · 生物医学",
        "PhysEng": "PhysEng · 物理与工程",
        "CompAI": "CompAI · 计算机与人工智能",
        "EarthHydro": "EarthHydro · 地球与水文",
        "EconSoc": "EconSoc · 经济与社会科学",
    },
}

QUADRANT_LABELS_ZH = {
    "OVERT_UNSCRUBBED_AI_PATTERN": "显性未洗词 AI 模式 (OVERT_UNSCRUBBED_AI_PATTERN)",
    "STEALTH_LEXICON_SCRUBBED_AI_PATTERN": "洗词隐身 AI 模式 (STEALTH_LEXICON_SCRUBBED_AI_PATTERN)",
    "FORMULAIC_PHRASEBANK_HUMAN_PATTERN": "套话短语库人类模式 (FORMULAIC_PHRASEBANK_HUMAN_PATTERN)",
    "HUMAN_CONSISTENT_BOTH": "双维度人类一致 (HUMAN_CONSISTENT_BOTH)",
}

QUADRANT_EXPLANATIONS_ZH = {
    "OVERT_UNSCRUBBED_AI_PATTERN": (
        "一维句法节奏风险与表层 RLHF 高频词密度均显著偏高，符合未经人工改写的生成式文本特征。"
    ),
    "STEALTH_LEXICON_SCRUBBED_AI_PATTERN": (
        "尽管表层 RLHF 高频词极少或为零，但一维句法节奏结构风险仍显著偏高，典型见于去除了 AI 标志词或受提示词约束的生成文本。"
    ),
    "FORMULAIC_PHRASEBANK_HUMAN_PATTERN": (
        "尽管存在较多学术套话或表层高频词，但一维句法节奏仍处于 LLM 前人类写作走廊内，可避免将非母语学者或传统学术句库误判为 AI。"
    ),
    "HUMAN_CONSISTENT_BOTH": (
        "一维句法节奏结构与挂载词袋密度均落在 LLM 出现前的人类科研写作基线范围内。"
    ),
}

CHANNEL_LABELS_ZH = {
    # HoloCadence-1D v3.0 (15 channels)
    "sent_word_count": "句长词数",
    "crisp_anchor_le16": "≤16 词短句锚点",
    "mid_bloat_20_32": "20–32 词中句堆积",
    "long_elaboration_ge40": "≥40 词长句展开",
    "comma_clause_density": "逗号分句密度",
    "semicolon_colon_dash": "分号/冒号/破折号节奏",
    "nominalization_suffix_rate": "抽象名词化后缀率",
    "passive_aux_participle_rate": "被动语态助动词分词率",
    "quant_citation_density": "量化数据与引文密度",
    "subordinate_clause_rate": "从句嵌套率",
    "bare_demonstrative_opener": "裸指示代词句首",
    "discourse_connective_opener": "套话衔接副词句首",
    "clause_opening_phase": "句首子句相位",
    "clause_body_phase": "句中主体相位",
    "sentence_tail_closure_phase": "句尾收束相位",
    # Legacy ProseShield v2.2 (12 channels)
    "words_div25": "归一化句长",
    "short_le16": "短句占比(≤16词)",
    "relative_step": "相邻句长跃迁",
    "word_chars_div7": "平均词长",
    "noun_chain_div5": "连续名词链长度",
    "nominal_participle_per_word": "名词化/分词密度",
    "clause_per20": "分句标点密度",
    "num_paren_per20": "数值与括号密度",
    "acronyms_per20": "缩写词密度",
    "subordinate_marker_per20": "从属连词密度",
    "prep_chain_per20": "介词链密度",
    "section_position": "章节位置",
}

CHANNEL_ADVICE_ZH = {
    # HoloCadence-1D v3.0 (15 channels)
    "sent_word_count": "丰富整体句长变化：将简洁明了的核心论断短句与承载实证细节的多分句长句交替搭配。",
    "crisp_anchor_le16": "适当穿插不超过 16 词的干脆短句作为锚点，打破连续均匀中等句长的单调节奏。",
    "mid_bloat_20_32": "打散 20–32 词中等长度句子的集中堆积，改用“短锚句 + 长实证句”的非对称组合。",
    "long_elaboration_ge40": "用直接的定量结论或方法陈述平衡超过 40 词的多重从句长难句。",
    "comma_clause_density": "减少句内对称堆叠的逗号分词短语或同位语分句链。",
    "semicolon_colon_dash": "有意识地使用冒号、分号或破折号制造逻辑对比，而非机械填充句法节奏。",
    "nominalization_suffix_rate": "将抽象名词化长链（-tion/-ment/-ity/-ness）改写为具体的学科主语与主动动词。",
    "passive_aux_participle_rate": "减少连续被动语态助动词+分词结构，直接指出实验执行主体或被测对象。",
    "quant_citation_density": "用具体的测量数值、单位、置信区间或一手文献引用锚定论断。",
    "subordinate_clause_rate": "避免相邻句子重复套用同构的从句或定语从句嵌套（which/whereas/although）。",
    "bare_demonstrative_opener": "将句首裸指示代词（This/These/It/They）替换为明确的领域专有名词或变量名。",
    "discourse_connective_opener": "删去模板化的句首过渡副词（Moreover/Furthermore/Additionally），改用实体概念直接衔接。",
    "clause_opening_phase": "打破连续句子平行重复的主语起句模板，增加句首句法框架的多样性。",
    "clause_body_phase": "用具体的方法学细节替换句中模板化的介词短语和名词化表达。",
    "sentence_tail_closure_phase": "让句子收束在具体的测量实体、作用机制或边界条件上，而非泛泛的总结性评语。",
    # Legacy ProseShield v2.2 (12 channels)
    "words_div25": "检查句长分布是否过于齐整。",
    "short_le16": "检查短论断句的排布节奏。",
    "relative_step": "检视相邻句子的长度变化幅度。",
    "word_chars_div7": "考虑改用更简洁直接的措辞。",
    "noun_chain_div5": "拆解过长的连续名词堆叠。",
    "nominal_participle_per_word": "尝试改用更直接的限定动词表达。",
    "clause_per20": "核查分句边界与逗号切分方式。",
    "num_paren_per20": "在上下文中更自然地阐释量化指标。",
    "acronyms_per20": "检查缩写词密度并确保清晰界定。",
    "subordinate_marker_per20": "检视从句嵌套密度。",
    "prep_chain_per20": "精简层层嵌套的介词短语。",
    "section_position": "检查章节开头与结尾的过渡结构。",
}
