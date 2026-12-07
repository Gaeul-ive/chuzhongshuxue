# -*- coding: utf-8 -*-
"""
初中数学智能题库学习系统 —— 主应用
=====================================

模块设计：
  1. 侧边导航 + 三个大页面：知识点学习 / 刷题 / 错题本
  2. db.json 加载（知识点 knowledge + 题库 questions）
  3. error.json 读写（错题记录）
  4. SymPy 自动判题 + 错题归因
  5. Matplotlib 函数图像绘制

开发说明：
  - 所有对 JSON 的读写都用绝对路径（基于 __file__），避免 Streamlit 运行目录问题
  - SymPy 判题包在多层 try/except 里，输入不友好提示，绝不崩溃
  - 判题策略：能转 sympy 表达式就化简对比；不能转就字符串对比；都不行就提示人工判断
"""

import json
import os
import re
import traceback
from datetime import datetime

import streamlit as st
import sympy as sp
import matplotlib
matplotlib.use("Agg")  # 非交互式后端，Streamlit 环境必须
import matplotlib.pyplot as plt

# ============================================================
# 全局配置
# ============================================================

# 解决 matplotlib 中文乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# 项目根目录（基于本文件位置）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "db.json")
ERROR_PATH = os.path.join(BASE_DIR, "error.json")
VIDEO_PROGRESS_PATH = os.path.join(BASE_DIR, "video_progress.json")
STATS_PATH = os.path.join(BASE_DIR, "stats.json")


# ============================================================
# JSON 读写工具函数
# ============================================================

def load_db():
    """
    加载题库数据库 db.json。
    不使用 cache_data，每次都读文件，确保新增/修改后立刻生效。
    返回：{"knowledge": [...], "questions": [...]}
    """
    try:
        with open(DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"❌ 题库加载失败：{e}")
        st.stop()


def load_errors():
    """
    加载错题本 error.json。
    错题本需要实时读写，不用 cache_data。
    """
    try:
        with open(ERROR_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("errors", [])
    except FileNotFoundError:
        return []
    except Exception as e:
        st.warning(f"⚠️ 错题本读取异常，已重置：{e}")
        return []


def save_errors(errors):
    """
    保存错题本到 error.json（整个列表覆盖写）。
    """
    try:
        with open(ERROR_PATH, "w", encoding="utf-8") as f:
            json.dump({"errors": errors}, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.error(f"❌ 错题本保存失败：{e}")


def load_stats():
    """加载刷题统计 stats.json。"""
    try:
        with open(STATS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("records", [])
    except FileNotFoundError:
        return []
    except Exception:
        return []


def save_stats(records):
    """保存刷题统计到 stats.json（整个列表覆盖写）。"""
    try:
        with open(STATS_PATH, "w", encoding="utf-8") as f:
            json.dump({"records": records}, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.error(f"❌ 统计保存失败：{e}")


def record_attempt(question: dict, user_input: str, correct: bool):
    """追加一条答题记录到 stats.json。"""
    records = load_stats()
    records.append({
        "qid": question["qid"],
        "kid": question.get("kid", ""),
        "user_input": user_input,
        "correct": correct,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })
    save_stats(records)


def load_video_progress():
    """加载视频观看进度 video_progress.json。"""
    try:
        with open(VIDEO_PROGRESS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"videos": {}}
    except Exception:
        return {"videos": {}}


def save_video_progress(progress: dict):
    """保存视频观看进度。"""
    try:
        with open(VIDEO_PROGRESS_PATH, "w", encoding="utf-8") as f:
            json.dump(progress, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"⚠️ 观看进度保存失败：{e}")


def mark_video_watched(vid: str, duration_watched: int = 0):
    """标记一个视频为已观看。"""
    progress = load_video_progress()
    if vid not in progress["videos"]:
        progress["videos"][vid] = {"watched": False, "duration": 0}
    progress["videos"][vid]["watched"] = True
    progress["videos"][vid]["duration"] = max(
        progress["videos"][vid].get("duration", 0), duration_watched
    )
    save_video_progress(progress)


# ============================================================
# LaTeX 渲染辅助函数
# ============================================================

def render_mixed(text: str):
    """
    渲染含 LaTeX 公式的文本为一段紧凑 HTML（一个 Streamlit 组件搞定）。

    策略：
      1. 用 latex2mathml 在 Python 端把 $...$ 里的 LaTeX 转成 MathML（浏览器原生支持）
      2. 普通文本原样保留
      3. 拼成一段 HTML，用一次 st.markdown(unsafe_allow_html=True) 输出
      4. 只有一个 Streamlit 组件，公式和文字自然在同一行！

    优势：
      - 不需要在前端加载 KaTeX JS
      - 不需要 CSS 覆盖 Streamlit 样式
      - 不管一条 tip 里有多少个公式，都是一个组件，绝不会各占一行
    """
    if not text:
        return
    # 延迟导入（避免 app 启动时如果库不存在就崩）
    from latex2mathml.converter import convert as latex2mathml_convert

    parts = re.split(r"\$(.+?)\$", text)
    html_segments = []
    for i, seg in enumerate(parts):
        if i % 2 == 0:
            # 普通文本：HTML escape（把 < > & 变成实体）
            escaped = seg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            html_segments.append(escaped)
        else:
            latex_code = seg.strip()
            if latex_code:
                try:
                    # 转成 MathML（浏览器原生支持，display="inline"）
                    mathml = latex2mathml_convert(latex_code)
                    html_segments.append(mathml)
                except Exception:
                    # 降级：直接显示原始公式
                    html_segments.append(f'<code style="background:#f0f0f0;padding:0 2px;border-radius:2px;">${latex_code}$</code>')

    full_html = "<span style='display:inline'>" + "".join(html_segments) + "</span>"
    st.markdown(full_html, unsafe_allow_html=True)


# ============================================================
# SymPy 安全判题模块
# ============================================================

def _preprocess_expr(raw: str) -> str:
    """
    把学生输入/标准答案预处理成 SymPy 能解析的字符串。
    规则：
      - 全角符号 → 半角符号
      - × ÷ → * /
      - ^ → ** （指数）
      - 去空格
      - 中文 'π' → 'pi'
      - '√3' → 'sqrt(3)'
    """
    if not raw:
        return ""
    s = raw.strip()
    # 全角→半角
    for a, b in [
        ("（", "("), ("）", ")"),
        ("，", ","), ("；", ";"),
        ("＋", "+"), ("－", "-"),
        ("×", "*"), ("÷", "/"),
        ("≤", "<="), ("≥", ">="), ("≠", "!="),
        ("π", "pi"), ("Π", "pi"),
    ]:
        s = s.replace(a, b)
    s = s.replace("^", "**")
    s = s.replace(" ", "")
    # √ 替换：√3 → sqrt(3)，√(x+1) → sqrt(x+1)
    s = re.sub(r"√(\w+)", r"sqrt(\1)", s)
    s = re.sub(r"√\(([^)]+)\)", r"sqrt(\1)", s)
    return s


def _try_sympy_compare(user_raw: str, std_raw: str, std_expr_hint: str = None):
    """
    尝试用 SymPy 化简比较两个表达式是否等价。

    参数：
      user_raw: 学生输入的原始字符串
      std_raw:  标准答案的原始字符串（展示用）
      std_expr_hint: 可选，标准答案的 sympy 友好表达式（存放在 db.json 的 answer_expr 字段）

    返回：
      (bool or None, str)
        bool  → True=判对  False=判错
        None  → 无法用 sympy 判定（可能是坐标点、多个答案、需要人工复核）
        第二个字符串是判定说明
    """
    if std_expr_hint:
        std_proc = _preprocess_expr(std_expr_hint)
    else:
        std_proc = _preprocess_expr(std_raw)
    user_proc = _preprocess_expr(user_raw)

    if not user_proc:
        return None, "输入为空"

    # 策略 A：两个都是简单数值/单表达式，直接 sympify 比较
    try:
        user_sym = sp.sympify(user_proc)
        std_sym = sp.sympify(std_proc)
        # evaluate=False 防止过度化简时出问题
        diff = sp.simplify(user_sym - std_sym)
        if diff == 0:
            return True, "sympy 化简后两式相等"
        else:
            return False, f"sympy 化简后差值为 {diff}"
    except sp.SympifyError:
        # sympy 解析失败（比如输入是坐标点、包含中文、奇怪格式），走其他策略
        pass
    except Exception:
        # 其他未知异常也继续尝试
        pass

    # 策略 B：坐标点格式 "(a,b)" —— 必须有括号才匹配，避免拦截 "2,3" 这类多答案
    point_match = re.fullmatch(r"\s*\(?\s*([^,，\s()（）]+)\s*[，,]\s*([^,，\s()（）]+)\s*\)?\s*", user_raw)
    std_point_match = re.fullmatch(r"\s*\(?\s*([^,，\s()（）]+)\s*[，,]\s*([^,，\s()（）]+)\s*\)?\s*", std_raw)
    # 要求至少一边有括号才算坐标点（裸 "x,y" 让给策略 C）
    has_paren = ("(" in user_raw or "（" in user_raw or ")" in user_raw or "）" in user_raw
                 or "(" in std_raw or "（" in std_raw or ")" in std_raw or "）" in std_raw)
    if point_match and std_point_match and has_paren:
        try:
            ux = sp.sympify(_preprocess_expr(point_match.group(1)))
            uy = sp.sympify(_preprocess_expr(point_match.group(2)))
            sx = sp.sympify(_preprocess_expr(std_point_match.group(1)))
            sy = sp.sympify(_preprocess_expr(std_point_match.group(2)))
            if sp.simplify(ux - sx) == 0 and sp.simplify(uy - sy) == 0:
                return True, "坐标点 x、y 均匹配"
            else:
                return False, f"坐标不匹配：你的({ux},{uy}) vs 标准({sx},{sy})"
        except Exception:
            pass

    # 策略 C：多个根的形式 "a,b" —— 各自解析比较（忽略顺序）
    u_parts = [p.strip() for p in re.split(r"[，,]", user_raw) if p.strip()]
    s_parts = [p.strip() for p in re.split(r"[，,]", std_raw) if p.strip()]
    if len(u_parts) > 1 and len(s_parts) > 1:
        if len(u_parts) != len(s_parts):
            return False, f"答案数量不对：标准有 {len(s_parts)} 个，你输入了 {len(u_parts)} 个"
        try:
            u_sorted = sorted(u_parts, key=lambda x: float(sp.sympify(_preprocess_expr(x))))
            s_sorted = sorted(s_parts, key=lambda x: float(sp.sympify(_preprocess_expr(x))))
            for up, sp_ans in zip(u_sorted, s_sorted):
                u = sp.sympify(_preprocess_expr(up))
                s = sp.sympify(_preprocess_expr(sp_ans))
                if sp.simplify(u - s) != 0:
                    return False, "多答案中至少一项不匹配"
            return True, "多答案逐项匹配（顺序无关）"
        except Exception:
            return False, "多答案解析失败，请检查格式"

    # 策略 D：简单字符串对比（选择题、标记题）
    if user_raw.strip().lower() == std_raw.strip().lower():
        return True, "字符串直接匹配"

    # 全部策略失败 —— 交给人工
    return None, f"自动判题暂不支持这种格式（输入：{user_raw}）"


def check_answer(question: dict, user_input: str):
    """
    统一判题入口。

    参数：
      question: db.json 中的一道题（dict）
      user_input: 用户输入的答案字符串

    返回：
      {
        "correct": True / False / None（None 表示无法自动判定）,
        "message": 友好的判定说明,
        "standard_answer": 标准答案（用于展示）
      }
    """
    q_type = question.get("type", "")
    std_raw = question.get("answer", "")
    std_expr = question.get("answer_expr")

    if not user_input or not user_input.strip():
        return {"correct": False, "message": "你还没输入答案哦 ~", "standard_answer": std_raw}

    # 选择题：直接字符串比较（大小写不敏感，忽略前后空格）
    if "选择" in q_type or "选项" in q_type:
        cleaned = user_input.strip().upper().lstrip("答案：").lstrip("答：")
        std_clean = std_raw.strip().upper()
        if cleaned == std_clean:
            return {"correct": True, "message": "🎉 答对啦！继续保持！", "standard_answer": std_raw}
        else:
            return {"correct": False, "message": f"这道题选错了", "standard_answer": std_raw}

    # 简单解答题（几何证明）：不自动判，提示人工复核
    if "证明" in question.get("question", "") or "求证" in question.get("question", ""):
        return {
            "correct": None,
            "message": "💡 几何证明题逻辑链较长，建议老师或同学互相批改哦~",
            "standard_answer": std_raw,
        }

    # SymPy 判题主流程
    try:
        result, reason = _try_sympy_compare(user_input, std_raw, std_expr)
    except Exception:
        # 任何意想不到的异常都吞掉，不让应用崩溃
        traceback.print_exc()
        result, reason = None, "判题过程中出现未知错误"

    if result is True:
        return {"correct": True, "message": f"🎉 答对啦！（{reason}）", "standard_answer": std_raw}
    elif result is False:
        return {"correct": False, "message": f"❌ 答错了（{reason}）", "standard_answer": std_raw}
    else:
        return {"correct": None, "message": f"🤔 {reason}，无法自动判定", "standard_answer": std_raw}


# ============================================================
# 函数绘图模块
# ============================================================

def plot_function(func_type: str, params: dict):
    """
    用 matplotlib 画初中常见函数图像。

    参数 func_type:
      "linear"    —— 一次函数 y = kx + b
      "inverse"   —— 反比例函数 y = k/x
      "quadratic" —— 二次函数 y = ax^2 + bx + c
    params: 各函数的系数
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    x = sp.symbols("x")

    try:
        if func_type == "linear":
            k = float(params.get("k", 1))
            b = float(params.get("b", 0))
            xs = [i * 0.1 for i in range(-50, 51)]
            ys = [k * v + b for v in xs]
            ax.plot(xs, ys, color="#1f77b4", linewidth=2, label=f"y = {k}x + {b}")
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.axvline(0, color="gray", linewidth=0.5)
            ax.legend()

        elif func_type == "inverse":
            k = float(params.get("k", 1))
            xs_pos = [i * 0.1 for i in range(1, 51)]
            xs_neg = [i * 0.1 for i in range(-50, 0)]
            ys_pos = [k / v for v in xs_pos]
            ys_neg = [k / v for v in xs_neg]
            ax.plot(xs_pos, ys_pos, color="#ff7f0e", linewidth=2, label=f"y = {k}/x")
            ax.plot(xs_neg, ys_neg, color="#ff7f0e", linewidth=2)
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.axvline(0, color="gray", linewidth=0.5)
            ax.set_ylim(-10, 10)
            ax.legend()

        elif func_type == "quadratic":
            a = float(params.get("a", 1))
            b = float(params.get("b", 0))
            c = float(params.get("c", 0))
            xs = [i * 0.1 for i in range(-50, 51)]
            ys = [a * v ** 2 + b * v + c for v in xs]
            ax.plot(xs, ys, color="#2ca02c", linewidth=2,
                    label=f"y = {a}x² + {b}x + {c}")
            # 顶点
            h = -b / (2 * a) if a != 0 else 0
            k_val = a * h ** 2 + b * h + c
            ax.scatter([h], [k_val], color="red", zorder=5, label=f"顶点({h:.2f}, {k_val:.2f})")
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.axvline(0, color="gray", linewidth=0.5)
            ax.legend()

        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("函数图像预览")

    except Exception as e:
        st.error(f"❌ 绘图失败：{e}")
        return None

    return fig


# ============================================================
# 页面 1：知识点学习
# ============================================================

def render_knowledge_page(db: dict):
    """
    知识点学习页面 —— 左右分栏：
      左边：知识点文字（定义/易错点/例题）
      右边：对应讲解视频
    """
    st.title("📚 知识点学习")
    st.caption("左边看文字，右边看视频，先听课再做题~")

    knowledge_list = db.get("knowledge", [])
    videos = db.get("videos", [])
    categories = list(dict.fromkeys(k["category"] for k in knowledge_list))

    # 分类选择 —— 全部胶囊状 pills，不弹键盘
    col1, col2 = st.columns([1, 3])
    with col1:
        categories = list(dict.fromkeys(k["category"] for k in knowledge_list))
        category = st.pills(
            "选择领域", categories, default=categories[0], key="knowledge_cat", wrap=False,
        )
        if not category:
            category = categories[0]
    with col2:
        cat_knowledge = [k for k in knowledge_list if k["category"] == category]
        kid_names = [k["name"] for k in cat_knowledge]
        selected_name = st.pills(
            "选择知识点", kid_names, default=kid_names[0], key="knowledge_select_pills", wrap=False,
        )
        if not selected_name:
            selected_name = kid_names[0]
        selected = next(k for k in cat_knowledge if k["name"] == selected_name)

    st.divider()

    # ========== 左右分栏 ==========
    left, right = st.columns([3, 2])

    # --- 左侧：知识点文字 ---
    with left:
        st.subheader(f"🎯 {selected['name']}")
        render_mixed(selected["overview"])

        st.subheader("⚠️ 易错警示")
        for i, tip in enumerate(selected.get("common_mistakes", []), 1):
            render_mixed(f"**{i}.** {tip}")

    # --- 右侧：视频播放器 ---
    with right:
        # 找到绑定这个知识点的视频
        kid_videos = [v for v in videos if selected["id"] in v.get("bind_kids", [])]
        progress = load_video_progress()

        if kid_videos:
            st.subheader("🎬 讲解视频")
            for i, vid_item in enumerate(kid_videos):
                watched = progress["videos"].get(vid_item["vid"], {}).get("watched", False)
                status = "✅ 已学习" if watched else "⬜ 未观看"
                badge = "🟢" if watched else "⚪"

                with st.container(border=True):
                    st.markdown(f"**{badge} {vid_item['title']}**  \n"
                                f"⏱️ {vid_item.get('duration', '?')} · 📊 {vid_item.get('difficulty', '')} · {status}")

                    # 播放在线视频
                    try:
                        st.video(vid_item["url"])
                    except Exception:
                        st.warning("⚠️ 视频加载失败，请检查链接是否有效")

                    # 标记已学习按钮
                    if st.button("✅ 标记已看完", key=f"mark_watched_{vid_item['vid']}"):
                        mark_video_watched(vid_item["vid"])
                        st.success("太棒了！视频已标记为已学习 🎉")
                        st.rerun()

                    if vid_item.get("description"):
                        st.caption(f"📖 {vid_item['description']}")
        else:
            st.info("🎥 这个知识点还没有配视频，换一个知识点看看吧~")

    st.divider()

    # --- 经典例题（独立一整行，方便展开） ---
    st.subheader("📝 经典例题")
    def _safe_title(text: str, maxlen: int = 40) -> str:
        """把 LaTeX 公式简化成可读纯文本（用于 expander 标题）。"""
        import re as _re
        _SUP = {"0":"⁰","1":"¹","2":"²","3":"³","4":"⁴","5":"⁵","6":"⁶","7":"⁷","8":"⁸","9":"⁹","+":"⁺","-":"⁻"}
        def _num_to_sup(num_str):
            return "".join(_SUP.get(c, c) for c in num_str)
        def _strip_latex(m):
            inner = m.group(1).strip()
            inner = inner.replace("\\times", "×").replace("\\cdot", "·")
            inner = inner.replace("\\div", "÷").replace("\\pm", "±")
            inner = inner.replace("\\sqrt", "√")
            inner = inner.replace("\\left", "").replace("\\right", "")
            inner = inner.replace("\\{", "").replace("\\}", "")
            # \frac{p}{q} → p/q
            inner = _re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1/\2", inner)
            # x^{数字} → xⁿ
            inner = _re.sub(r"\^\{([-+0-9]+)\}", lambda mm: _num_to_sup(mm.group(1)), inner)
            # x^数字 → xⁿ
            inner = _re.sub(r"\^([-+0-9])", lambda mm: _SUP.get(mm.group(1), mm.group(1)), inner)
            # ^2 这种残留（没 {} 也没跟数字）
            inner = inner.replace("^", "↑")
            # 去掉孤立的 \命令
            inner = _re.sub(r"\\[a-zA-Z]+", "", inner)
            # || → 绝对值符号的竖线保留，去掉多余花括号
            inner = inner.replace("|{","|").replace("}|","|").replace("{","").replace("}","")
            # 去掉多余空格
            inner = _re.sub(r"\s+", " ", inner).strip()
            return inner
        result = _re.sub(r"\$(.+?)\$", _strip_latex, text)
        if len(result) > maxlen:
            result = result[:maxlen] + "…"
        return result

    for i, ex in enumerate(selected.get("examples", []), 1):
        title = _safe_title(ex["question"], 50) or f"例题 {i}"
        with st.expander(f"💡 例题 {i}：{title}", expanded=False):
            st.markdown("**题目：**")
            render_mixed(ex["question"])
            with st.expander("👀 查看解答", expanded=False):
                st.markdown("**详细解答：**")
                render_mixed(ex.get("answer", ex.get("solution", "")))
                st.info(f"💡 {ex.get('explanation', ex.get('tip', ''))}")


# ============================================================
# 页面 2：刷题模块
# ============================================================

def render_practice_page(db: dict):
    """
    刷题页面。
    1. 按分类 / 知识点筛选题目
    2. 一题一题展示，用户输入答案
    3. 点击提交 → SymPy 判题 → 展示错因（如答错）→ 错题写入 error.json
    """
    st.title("✍️ 智能刷题")
    st.caption("选择知识点，开始练习。答错会自动分析错因哦！")

    knowledge_list = db.get("knowledge", [])
    questions = db.get("questions", [])

    # --- 筛选区 ---
    st.subheader("🎛️ 选题")
    # 全部用 st.pills（胶囊状）：没有搜索框，绝不弹 iOS 键盘！
    col1, col2 = st.columns(2)
    with col1:
        categories = list(dict.fromkeys(k["category"] for k in knowledge_list))
        selected_category = st.pills(
            "领域", ["全部"] + categories,
            default="全部",
            key="p_cat",
            wrap=False,
        )
        if not selected_category:
            selected_category = "全部"
    with col2:
        difficulties = ["全部", "简单", "中等", "困难"]
        selected_diff = st.pills(
            "难度", difficulties,
            default="全部",
            key="p_diff",
            wrap=False,
        )
        if not selected_diff:
            selected_diff = "全部"

    col3, col4 = st.columns(2)
    with col3:
        # 四大题型
        selected_type = st.pills(
            "题型",
            ["全部", "选择题", "填空题", "计算题", "证明题"],
            default="全部",
            key="p_type",
            wrap=False,
        )
        if not selected_type:
            selected_type = "全部"
    with col4:
        # 知识点 pills：跟着领域联动缩小范围
        if selected_category == "全部":
            cat_kids = [k["id"] for k in knowledge_list]
        else:
            cat_kids = [k["id"] for k in knowledge_list if k["category"] == selected_category]
        kid_names = {k["id"]: k["name"] for k in knowledge_list}
        kid_options = ["全部"] + cat_kids
        kid_labels = ["全部"] + [kid_names.get(k, k) for k in cat_kids]
        selected_kid = st.pills(
            "知识点",
            kid_options,
            default="全部",
            format_func=lambda x: kid_labels[kid_options.index(x)],
            key="p_kid_pills",
            wrap=False,
        )
        if not selected_kid:
            selected_kid = "全部"

    # --- 筛选题目 ---
    # 先构建 kid → category 映射
    kid_to_cat = {k["id"]: k["category"] for k in knowledge_list}

    filtered = questions
    # 1. 按领域筛选
    if selected_category != "全部":
        filtered = [q for q in filtered if kid_to_cat.get(q["kid"], "") == selected_category]
    # 2. 按知识点筛选
    if selected_kid != "全部":
        filtered = [q for q in filtered if q["kid"] == selected_kid]
    # 3. 按难度筛选
    if selected_diff != "全部":
        filtered = [q for q in filtered if q.get("difficulty") == selected_diff]
    # 4. 按题型筛选
    if selected_type != "全部":
        filtered = [q for q in filtered if q.get("type") == selected_type]

    st.info(f"共筛选出 **{len(filtered)}** 道题目")
    if not filtered:
        st.warning("当前筛选条件下没有题目，换个条件试试~")
        return

    # --- Session State 管理当前题目索引 ---
    if "q_idx" not in st.session_state:
        st.session_state.q_idx = 0
    if st.session_state.q_idx >= len(filtered):
        st.session_state.q_idx = 0

    q_idx = st.session_state.q_idx
    question = filtered[q_idx]

    st.divider()
    st.subheader(f"第 {q_idx + 1} / {len(filtered)} 题")
    st.caption(f"📎 {kid_names.get(question['kid'], '未知')} · 📊 {question.get('difficulty', '')}")

    render_mixed(question["question"])

    # 选择题：显示选项
    if question.get("type") == "选择题" and question.get("options"):
        st.markdown("**选项：**")
        for opt in question["options"]:
            st.markdown(f"- {opt}")

    # 绘图按钮（仅对函数类题目显示）
    knowledge_cat = next(
        (k["category"] for k in knowledge_list if k["id"] == question["kid"]), ""
    )
    if knowledge_cat == "数与代数":
        with st.expander("📈 函数图像绘制（辅助理解）", expanded=False):
            draw_function_plot()

    # --- 答题区 ---
    st.markdown("---")
    st.markdown(f"**题型：** {question.get('type', '')}")

    user_input = st.text_input("✏️ 输入你的答案", key="answer_input" + question["qid"],
                               placeholder="支持分式 1/2、根号 sqrt(3)、指数 x**2、常数 pi")

    col_prev, col_submit, col_next = st.columns([1, 1, 1])
    prev_pressed = col_prev.button("⬅️ 上一题", use_container_width=True)
    submit_pressed = col_submit.button("✅ 提交判题", use_container_width=True)
    next_pressed = col_next.button("➡️ 下一题", use_container_width=True)

    if prev_pressed:
        if st.session_state.q_idx > 0:
            st.session_state.q_idx -= 1
        else:
            st.session_state.q_idx = len(filtered) - 1
        st.rerun()

    if submit_pressed:
        result = check_answer(question, user_input)
        _show_judgment(question, user_input, result)

        # 无论对错都记录刷题统计
        record_attempt(question, user_input, result["correct"])

        # 答错的自动记录错题本
        if result["correct"] is False:
            _save_to_error_book(question, user_input)
            st.warning("📌 已自动加入错题本")

    if next_pressed:
        if st.session_state.q_idx < len(filtered) - 1:
            st.session_state.q_idx += 1
        else:
            st.session_state.q_idx = 0
        st.rerun()


def draw_function_plot():
    """刷题页面中的函数图像绘制小工具"""
    func_type = st.selectbox("函数类型", ["一次函数", "反比例函数", "二次函数"], key="draw_type")
    if func_type == "一次函数":
        k = st.number_input("k（斜率）", value=1.0, step=0.5)
        b = st.number_input("b（截距）", value=0.0, step=0.5)
        fig = plot_function("linear", {"k": k, "b": b})
    elif func_type == "反比例函数":
        k = st.number_input("k", value=1.0, step=0.5)
        fig = plot_function("inverse", {"k": k})
    elif func_type == "二次函数":
        a = st.number_input("a", value=1.0, step=0.5)
        b = st.number_input("b", value=0.0, step=0.5)
        c = st.number_input("c", value=0.0, step=0.5)
        fig = plot_function("quadratic", {"a": a, "b": b, "c": c})
    else:
        fig = None
    if fig is not None:
        st.pyplot(fig)
        plt.close(fig)


def _show_judgment(question: dict, user_input: str, result: dict):
    """
    展示判题结果。
    答对 → 鼓励
    答错 → 标准答案 + 错因分析（从题目预设的 common_errors 中推荐）
    无法判定 → 提示
    """
    correct = result["correct"]
    std_ans = result["standard_answer"]

    if correct is True:
        st.success(result["message"])
    elif correct is False:
        st.error(result["message"])
        # 展示标准答案
        with st.expander("📖 查看标准答案", expanded=True):
            st.markdown("**标准答案：**")
            render_mixed(std_ans)
            if question.get("hint"):
                st.info(f"💡 提示：{question['hint']}")
        # 错因归因
        errors = question.get("common_errors", [])
        if errors:
            st.markdown("### 🔍 错因分析")
            st.markdown("你可能遇到了以下问题（点击展开看解决方法）：")
            for err in errors:
                st.markdown(f"- {err}")
        # 让学生自评
        st.markdown("**觉得自己是哪种错误？**")
        col1, col2, col3 = st.columns(3)
        if col1.button("🤔 概念/公式不牢", key="reason_concept"):
            st.info("✅ 建议：回到知识点学习页面，把定义和公式过一遍！")
        if col2.button("🔢 计算粗心", key="reason_calc"):
            st.info("✅ 建议：下次计算时放慢节奏，每步写完再检查！")
        if col3.button("📝 答案格式错", key="reason_format"):
            st.info("✅ 建议：注意看清题目要求，比如是否要化成最简形式。")
    else:
        st.info(result["message"])
        with st.expander("📖 查看标准答案", expanded=False):
            st.markdown(f"**参考答案：** {std_ans}")


def _save_to_error_book(question: dict, user_input: str):
    """
    把一道错题写入 error.json。
    重复错题不追加（按 qid 去重）。
    """
    errors = load_errors()
    # 去重：同一 qid 只保留最新一条
    errors = [e for e in errors if e.get("qid") != question["qid"]]

    record = {
        "qid": question["qid"],
        "kid": question.get("kid", ""),
        "question": question["question"],
        "your_answer": user_input,
        "standard_answer": question.get("answer", ""),
        "common_errors": question.get("common_errors", []),
        "hint": question.get("hint", ""),
    }
    errors.append(record)
    save_errors(errors)


# ============================================================
# 页面 3：错题本
# ============================================================

def render_error_book_page(db: dict):
    """
    错题本页面。
    1. 读取 error.json，按知识点分类展示
    2. 支持重做（再次判题）
    3. 支持删除已掌握的错题
    4. 支持一键跳转对应讲解视频
    """
    st.title("📒 我的错题本")
    st.caption("温故知新，错题重做是最高效的复习方式")

    errors = load_errors()
    videos = db.get("videos", [])

    if not errors:
        st.success("🎉 太棒了！错题本是空的，继续保持！")
        return

    st.info(f"共 **{len(errors)}** 道错题，加油把它们全部消灭吧！")

    # 按知识点分组展示
    knowledge_dict = {k["id"]: k["name"] for k in db.get("knowledge", [])}
    by_kid = {}
    for err in errors:
        kid = err.get("kid", "unknown")
        by_kid.setdefault(kid, []).append(err)

    for kid, errs in by_kid.items():
        kn_name = knowledge_dict.get(kid, "未分类")
        # 找到这个知识点对应的视频
        kid_videos = [v for v in videos if kid in v.get("bind_kids", [])]

        with st.expander(f"📂 {kn_name}（{len(errs)} 道）", expanded=True):
            # 视频推荐
            if kid_videos:
                st.markdown("🎬 **推荐讲解视频：**")
                for v in kid_videos:
                    st.markdown(f"  - 📹 {v['title']} —— {v.get('description', '')[:60]}...")
                    try:
                        st.video(v["url"])
                    except Exception:
                        pass

            for i, err in enumerate(errs):
                st.markdown("---")
                st.markdown(f"**第 {i+1} 题 · {err['qid']}**")
                render_mixed(err["question"])

                # 显示之前的错误
                with st.expander("❌ 上次的错误", expanded=False):
                    st.markdown(f"- 你的答案：**{err['your_answer']}**")
                    st.markdown("- 标准答案：")
                    render_mixed(err["standard_answer"])
                    if err.get("hint"):
                        st.info(f"💡 {err['hint']}")
                    if err.get("common_errors"):
                        st.markdown("**常见错因：**")
                        for e in err["common_errors"]:
                            st.markdown(f"  - {e}")

                # 重做 + 看视频 + 删除
                row1, row2, row3 = st.columns(3)

                # 重做区
                new_input = row1.text_input(
                    "✏️ 再做一次！",
                    key="redo_" + err["qid"],
                    placeholder="重新输入答案",
                )

                if row2.button("🔄 重新判题", key="redo_submit_" + err["qid"]):
                    all_q = db.get("questions", [])
                    original = next((q for q in all_q if q["qid"] == err["qid"]), None)
                    if original:
                        result = check_answer(original, new_input)
                        if result["correct"] is True:
                            st.success("🎯 这次答对了！可以标记掌握了。")
                        else:
                            st.error(result["message"])
                            with st.expander("📖 标准答案"):
                                render_mixed(err['standard_answer'])
                    else:
                        st.info("原题加载失败，请人工核对")

                # 看讲解视频
                if row3.button("🎬 看讲解视频", key="watch_" + err["qid"]):
                    if kid_videos:
                        st.success(f"📌 已为你找到 {len(kid_videos)} 个讲解视频！")
                        st.info("👉 请回到【知识点学习】页面，选择对应的知识点，右侧就能看到视频播放器。")
                    else:
                        st.warning("这个知识点暂时还没有配视频哦~")

                if st.button("🗑️ 标记已掌握", key="remove_" + err["qid"]):
                    updated = [e for e in load_errors() if e.get("qid") != err["qid"]]
                    save_errors(updated)
                    st.success("✅ 已从错题本移除！刷新页面查看最新错题本~")


# ============================================================
# 页面 4：视频学习（独立视频列表）
# ============================================================

def render_video_page(db: dict):
    """
    视频学习页面 —— 下拉选择式，移动端友好。
      用 st.pills 替代 selectbox：没有搜索框，不会弹 iOS 键盘！
    """
    st.title("🎬 视频学习中心")
    st.caption("15 个知识点配套讲解视频，支持倍速播放，自动记录学习进度")

    videos = db.get("videos", [])
    knowledge_dict = {k["id"]: k["name"] for k in db.get("knowledge", [])}
    progress = load_video_progress()

    # === 筛选区 ===
    # 用 pills 替代 selectbox，不弹键盘
    all_kids = ["全部"] + list(knowledge_dict.keys())
    kid_labels = ["全部"] + [knowledge_dict[k] for k in knowledge_dict.keys()]
    col1, col2 = st.columns([3, 1])
    with col1:
        selected_kid = st.pills(
            "筛选知识点",
            all_kids,
            default="全部",
            format_func=lambda x: kid_labels[all_kids.index(x)],
            key="video_filter",
            help="选择一个领域来筛选视频",
            wrap=False,
        )
        if not selected_kid:
            selected_kid = "全部"
    with col2:
        watched_only = st.checkbox("只看未学", value=False)

    # 关键词搜索（搜索框弹键盘是正常的，因为用户确实要输入）
    search_q = st.text_input(
        "🔍 搜索视频（标题 / 知识点 / 描述）",
        key="video_search",
        placeholder="输入关键词，如：函数、三角...",
        label_visibility="visible",
    ).strip()

    # 先按知识点筛选
    if selected_kid == "全部":
        filtered = videos
    else:
        filtered = [v for v in videos if selected_kid in v.get("bind_kids", [])]
    # 再按关键词搜索
    if search_q:
        ql = search_q.lower()
        filtered = [
            v for v in filtered
            if ql in v.get("title", "").lower()
            or ql in v.get("description", "").lower()
            or any(ql in knowledge_dict.get(k, "").lower() for k in v.get("bind_kids", []))
        ]
    if watched_only:
        filtered = [v for v in filtered if not progress["videos"].get(v["vid"], {}).get("watched", False)]

    st.info(f"共 **{len(filtered)}** 个视频可选" + (f"  🔎 搜索：{search_q}" if search_q else ""))

    if not filtered:
        st.warning("当前筛选条件下没有视频，换个条件试试~")
        return

    # === 视频选择器（pills 代替 selectbox）===
    # 用 pills：流式排布，点选式，没有搜索框 → 绝不弹键盘
    vid_labels = [f"{v['title'][:10]}.." if len(v['title']) > 10 else v['title'] for v in filtered]
    selected_idx = st.pills(
        "选择视频",
        range(len(filtered)),
        default=0,
        format_func=lambda i: vid_labels[i],
        key="video_select",
        label_visibility="visible",
        wrap=False,
    )
    if selected_idx is None:
        selected_idx = 0
    selected_vid = filtered[selected_idx]

    # === 视频播放器 ===
    watched = progress["videos"].get(selected_vid["vid"], {}).get("watched", False)
    status_badge = "✅ 已学习" if watched else "⬜ 未观看"

    with st.container(border=True):
        st.subheader(f"🎬 {selected_vid['title']}")
        col_a, col_b = st.columns([1, 3])
        with col_a:
            st.caption(f"⏱️ {selected_vid.get('duration', '?')}")
            st.caption(f"📊 {selected_vid.get('difficulty', '')}")
            st.caption(status_badge)
        with col_b:
            bound_kn = [knowledge_dict.get(kid, kid) for kid in selected_vid.get("bind_kids", [])]
            st.caption(f"📍 绑定知识点：{', '.join(bound_kn)}")
            if selected_vid.get("description"):
                st.caption(f"📖 {selected_vid['description']}")

        try:
            st.video(selected_vid["url"])
        except Exception:
            st.warning("⚠️ 视频加载失败（可能是占位链接，请后台管理替换真实视频 URL）")

        if not watched:
            if st.button("✅ 标记已看完", key=f"vid_watched_{selected_vid['vid']}", use_container_width=True):
                mark_video_watched(selected_vid["vid"])
                st.success("太棒了！🎊")
                st.rerun()


# ============================================================
# 页面 5：学习统计
# ============================================================

def render_stats_page(db: dict):
    """
    学习统计面板 —— 视频学习 + 刷题数据合并。
    """
    st.title("📊 学习统计")
    st.caption("看看你的学习情况，找到薄弱环节！")

    progress = load_video_progress()
    errors = load_errors()
    records = load_stats()
    videos = db.get("videos", [])
    questions = db.get("questions", [])
    knowledge_list = db.get("knowledge", [])
    knowledge_dict = {k["id"]: k["name"] for k in knowledge_list}

    # --- 计算刷题统计 ---
    total_attempts = len(records)
    correct_attempts = sum(1 for r in records if r.get("correct"))
    accuracy = correct_attempts / total_attempts * 100 if total_attempts > 0 else 0

    # --- 六大指标卡片 ---
    vids_watched = sum(1 for v in videos if progress["videos"].get(v["vid"], {}).get("watched", False))
    col1, col2, col3 = st.columns(3)
    col1.metric("📚 总知识点", len(knowledge_list))
    col2.metric("🎬 视频已学", f"{vids_watched}/{len(videos)}")
    col3.metric("✍️ 题库总数", len(questions))

    col4, col5, col6 = st.columns(3)
    col4.metric("📝 总答题数", total_attempts)
    col5.metric("✅ 答对次数", correct_attempts)
    col6.metric("🎯 正确率", f"{accuracy:.1f}%" if total_attempts > 0 else "—")

    st.divider()

    # --- ✍️ 刷题统计（新增） ---
    st.subheader("✍️ 刷题统计")
    if total_attempts > 0:
        # 总体正确率进度条
        st.progress(accuracy / 100, text=f"总体正确率 {accuracy:.1f}%（{correct_attempts}/{total_attempts}）")

        # 按知识点正确率排行
        kid_stats = {}
        for r in records:
            kid = r.get("kid", "unknown")
            if kid not in kid_stats:
                kid_stats[kid] = {"total": 0, "correct": 0}
            kid_stats[kid]["total"] += 1
            if r.get("correct"):
                kid_stats[kid]["correct"] += 1

        st.markdown("**📈 各知识点正确率**")
        sorted_kids = sorted(kid_stats.items(),
                             key=lambda x: x[1]["correct"] / x[1]["total"],
                             reverse=True)
        for kid, stat in sorted_kids:
            kn_name = knowledge_dict.get(kid, kid)
            acc = stat["correct"] / stat["total"] * 100
            st.markdown(f"- **{kn_name}** —— {stat['correct']}/{stat['total']}（{acc:.0f}%）")

        # 最近 5 条答题记录
        st.markdown("**🕐 最近 5 次答题**")
        recent = records[-5:][::-1]
        for r in recent:
            status = "✅" if r.get("correct") else "❌"
            kn_name = knowledge_dict.get(r.get("kid", ""), r.get("kid", ""))
            t = r.get("timestamp", "").split("T")[-1] if r.get("timestamp") else ""
            st.markdown(f"{status} `{t}` **{kn_name}** —— 输入 `{r.get('user_input', '')}`")
    else:
        st.info("🆕 还没有答题记录，去智能刷题页面做几道题吧！")

    st.divider()

    # --- 🎬 视频学习进度 ---
    st.subheader("🎬 视频学习进度")
    if videos:
        watched_count = sum(1 for v in videos if progress["videos"].get(v["vid"], {}).get("watched", False))
        st.progress(watched_count / len(videos), text=f"{watched_count}/{len(videos)} 已完成")

        unwatched = [v for v in videos if not progress["videos"].get(v["vid"], {}).get("watched", False)]
        if unwatched:
            with st.expander(f"⏳ 还剩 {len(unwatched)} 个视频没看"):
                for v in unwatched:
                    st.markdown(f"- {v['title']}")
    else:
        st.info("暂无视频数据")

    st.divider()

    # --- 📒 错题薄弱知识点 ---
    st.subheader("📒 薄弱知识点 TOP")
    if errors:
        kid_errors = {}
        for err in errors:
            kid = err.get("kid", "unknown")
            kid_errors[kid] = kid_errors.get(kid, 0) + 1

        sorted_kids = sorted(kid_errors.items(), key=lambda x: -x[1])
        for rank, (kid, cnt) in enumerate(sorted_kids[:5], 1):
            kn_name = knowledge_dict.get(kid, "未知")
            bar = "█" * min(cnt, 5) + "░" * max(0, 5 - cnt)
            st.markdown(f"**{rank}. {kn_name}** —— {cnt} 道错题  `{bar}`")
    else:
        st.success("🎉 错题本是空的，继续保持！")

    st.divider()

    # --- 💡 智能学习建议 ---
    st.subheader("💡 AI 学习建议")
    suggestions = []

    # 基于正确率的建议
    if total_attempts > 0:
        low_acc_kids = [(k, s) for k, s in kid_stats.items()
                        if s["total"] >= 2 and s["correct"] / s["total"] < 0.6]
        low_acc_kids.sort(key=lambda x: x[1]["correct"] / x[1]["total"])
        if low_acc_kids:
            worst = low_acc_kids[0]
            kn_name = knowledge_dict.get(worst[0], worst[0])
            suggestions.append(f"🔴 **{kn_name}** 正确率只有 {worst[1]['correct']}/{worst[1]['total']}，建议回看知识点讲解！")

        if accuracy < 60:
            suggestions.append("🟡 总体正确率低于 60%，建议先看视频再刷题~")
        elif accuracy >= 90:
            suggestions.append("🟢 正确率超过 90%！挑战更高难度的中考题吧！")

    if errors:
        suggestions.append("📌 记得定期复习错题本哦，每道错题都有对应视频推荐~")

    if vids_watched == 0 and total_attempts == 0:
        suggestions.append("🎬 还没开始看视频，也没刷题，先从知识点学习页面开始吧！")

    if suggestions:
        for s in suggestions:
            st.markdown(s)
    else:
        st.success("🎊 开始你的学习之旅吧！先看视频，再做题~")


# ============================================================
# 页面 6：后台管理（视频 CRUD）
# ============================================================

ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")


def render_admin_page(db: dict):
    """
    后台管理页面 —— 视频的增删改。
    简单密码保护。
    """
    st.title("🛠️ 后台管理")
    st.caption("添加、编辑、删除视频资源")

    # 密码保护
    if "admin_auth" not in st.session_state:
        st.session_state.admin_auth = False

    if not st.session_state.admin_auth:
        pwd = st.text_input("🔐 请输入管理员密码", type="password", key="admin_pwd")
        if st.button("登录"):
            if pwd == ADMIN_PASSWORD:
                st.session_state.admin_auth = True
                st.success("✅ 登录成功")
                st.rerun()
            else:
                st.error("❌ 密码错误")
        return

    # 登录后的管理面板
    if st.button("🚪 退出登录"):
        st.session_state.admin_auth = False
        st.rerun()

    st.divider()

    videos = db.get("videos", [])
    knowledge_list = db.get("knowledge", [])

    # --- 现有视频列表 ---
    st.subheader(f"📋 当前视频（{len(videos)} 个）")
    for vid_item in videos:
        with st.expander(f"🎬 {vid_item['vid']} - {vid_item['title']}", expanded=False):
            st.json(vid_item)

    st.divider()

    # --- 添加新视频 ---
    st.subheader("➕ 添加新视频")
    with st.form("add_video"):
        new_vid = st.text_input("视频 ID（如 v16）", placeholder="v16")
        new_title = st.text_input("标题", placeholder="例如：一元二次方程求解")
        new_url = st.text_input("视频 URL", placeholder="https://...")
        new_desc = st.text_area("简介", placeholder="简要说明视频讲解什么")
        new_duration = st.text_input("时长", placeholder="20:30")
        new_diff = st.selectbox("难度", ["基础", "中等", "困难"])

        # 绑定知识点（多选）
        kid_options = {k["id"]: k["name"] for k in knowledge_list}
        new_bind = st.multiselect(
            "绑定知识点",
            list(kid_options.keys()),
            format_func=lambda x: kid_options[x],
        )

        submitted = st.form_submit_button("✅ 添加视频")
        if submitted:
            if not new_vid or not new_title or not new_url:
                st.error("❌ 视频 ID、标题、URL 不能为空！")
            else:
                # 检查 ID 是否重复
                if any(v["vid"] == new_vid for v in videos):
                    st.error(f"❌ 视频 ID {new_vid} 已存在！")
                else:
                    new_video = {
                        "vid": new_vid,
                        "title": new_title,
                        "url": new_url,
                        "bind_kids": new_bind,
                        "description": new_desc,
                        "duration": new_duration,
                        "difficulty": new_diff,
                    }
                    videos.append(new_video)
                    db["videos"] = videos
                    # 写入 db.json
                    try:
                        with open(DB_PATH, "w", encoding="utf-8") as f:
                            json.dump(db, f, ensure_ascii=False, indent=2)
                        st.success(f"✅ 视频 {new_vid} 添加成功！")
                    except Exception as e:
                        st.error(f"❌ 保存失败：{e}")

    st.divider()

    # --- 删除视频 ---
    st.subheader("🗑️ 删除视频")
    if videos:
        del_vid = st.selectbox(
            "选择要删除的视频",
            [v["vid"] for v in videos],
            format_func=lambda x: next((f"{v['vid']} - {v['title']}" for v in videos if v["vid"] == x), x),
        )
        if st.button("⚠️ 确认删除", type="primary"):
            videos = [v for v in videos if v["vid"] != del_vid]
            db["videos"] = videos
            try:
                with open(DB_PATH, "w", encoding="utf-8") as f:
                    json.dump(db, f, ensure_ascii=False, indent=2)
                st.success(f"✅ 视频 {del_vid} 已删除！")
            except Exception as e:
                st.error(f"❌ 删除失败：{e}")
    else:
        st.info("暂无视频可删除")
# ============================================================

def main():
    # 页面基础配置
    st.set_page_config(
        page_title="初中数学智能题库学习系统",
        page_icon="📐",
        layout="wide",
    )

    # 移动端适配：iOS Safari 下 BaseWeb selectbox 弹层会触发 JS focus → 弹键盘
    # 解决方案：关键筛选器换成 st.radio（按钮式，无搜索框），
    # 仍保留的 selectbox 只有少数几个，加 CSS 让它们 16px 防放大
    # 基础 CSS（iOS 防放大 + pills 滚动条样式）
    st.markdown(
        """<style>
        input[type="text"], textarea { font-size: 16px !important; }
        .stRadio label { font-size: 15px !important; padding: 4px 6px; }
        .stRadio [role="radiogroup"] { gap: 8px; }
        .stPills::-webkit-scrollbar, .stPills [role="group"]::-webkit-scrollbar { height: 8px; }
        .stPills::-webkit-scrollbar-thumb, .stPills [role="group"]::-webkit-scrollbar-thumb {
            background: #aaa; border-radius: 4px;
        }
        </style>""",
        unsafe_allow_html=True,
    )

    # Pills 横向滚动增强：滚轮转横向 + 左右箭头按钮
    st.components.v1.html(
        """
        <script>
        function enhancePills() {
            const pills = parent.document.querySelectorAll('.stPills, div[data-testid="stPills"]');
            pills.forEach(p => {
                let el = p;
                while (el && el.tagName !== 'BODY') {
                    el.style.overflowX = 'auto';
                    el.style.overflowY = 'visible';
                    el = el.parentElement;
                }
                const groups = p.querySelectorAll('[role="group"]');
                groups.forEach(g => {
                    g.style.flexWrap = 'nowrap';
                    g.style.overflowX = 'auto';
                    g.style.overflowY = 'visible';
                    // 鼠标滚轮 → 横向滚动
                    g.addEventListener('wheel', function(e) {
                        if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
                            e.preventDefault();
                            g.scrollLeft += e.deltaY;
                        }
                    }, { passive: false });
                });
                // 只给没加过按钮的 pills 加
                if (p.dataset.arrowsAdded) return;
                p.dataset.arrowsAdded = '1';
                p.style.position = 'relative';

                // 创建左右箭头
                const style = 'position:absolute;top:50%;transform:translateY(-50%);' +
                    'width:28px;height:28px;border-radius:50%;border:none;' +
                    'background:rgba(0,0,0,0.5);color:#fff;font-size:16px;cursor:pointer;' +
                    'z-index:9999;display:flex;align-items:center;justify-content:center;' +
                    'box-shadow:0 2px 6px rgba(0,0,0,0.2);';

                const leftBtn = parent.document.createElement('button');
                leftBtn.textContent = '◀';
                leftBtn.style.cssText = style + 'left:-4px;';
                leftBtn.onclick = () => {
                    const g = p.querySelector('[role="group"]');
                    if (g) g.scrollLeft -= 200;
                };

                const rightBtn = parent.document.createElement('button');
                rightBtn.textContent = '▶';
                rightBtn.style.cssText = style + 'right:-4px;';
                rightBtn.onclick = () => {
                    const g = p.querySelector('[role="group"]');
                    if (g) g.scrollLeft += 200;
                };

                p.appendChild(leftBtn);
                p.appendChild(rightBtn);
            });
        }
        enhancePills();
        const mo = new MutationObserver(enhancePills);
        mo.observe(parent.document.body, { childList: true, subtree: true });
        parent.window.addEventListener('load', enhancePills);
        setTimeout(enhancePills, 500);
        setTimeout(enhancePills, 1500);
        </script>
        """,
        height=0,
    )

    db = load_db()

    # --- 侧边栏 ---
    with st.sidebar:
        st.title("📐 初中数学智能题库")
        st.caption("不仅判对错，还帮你找到错因~")
        st.markdown("---")
        page = st.radio(
            "选择模块",
            [
                "知识点学习 📚",
                "视频学习 🎬",
                "智能刷题 ✍️",
                "错题本 📒",
                "学习统计 📊",
                "后台管理 🛠️",
            ],
            index=0,
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("### 📊 概览")
        errors = load_errors()
        videos = db.get("videos", [])
        progress = load_video_progress()
        vids_watched = sum(1 for v in videos if progress["videos"].get(v["vid"], {}).get("watched", False))
        st.markdown(f"- 📚 知识点：**{len(db.get('knowledge', []))}** 个")
        st.markdown(f"- 🎬 视频：**{vids_watched}/{len(videos)}** 已学")
        st.markdown(f"- ✍️ 题库：**{len(db.get('questions', []))}** 道")
        st.markdown(f"- 📒 错题：**{len(errors)}** 道")
        st.markdown("---")
        st.caption("💡 支持 LaTeX 公式\n💡 SymPy 智能判题\n💡 Matplotlib 函数绘图\n💡 视频学习 + 进度追踪")

    # --- 页面路由 ---
    if "知识点学习" in page:
        render_knowledge_page(db)
    elif "视频学习" in page:
        render_video_page(db)
    elif "智能刷题" in page:
        render_practice_page(db)
    elif "错题本" in page:
        render_error_book_page(db)
    elif "学习统计" in page:
        render_stats_page(db)
    elif "后台管理" in page:
        render_admin_page(db)


if __name__ == "__main__":
    main()
