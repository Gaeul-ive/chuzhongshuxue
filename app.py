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


# ============================================================
# JSON 读写工具函数
# ============================================================

@st.cache_data(show_spinner=False)
def load_db():
    """
    加载题库数据库 db.json。
    使用 st.cache_data 缓存，避免每次交互都重新读文件。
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

    # 策略 B：坐标点格式 "(a,b)" —— 分别解析 x、y 比较
    point_match = re.fullmatch(r"\s*\(?\s*([^,，\s]+)\s*[，,]\s*([^)）\s]+)\s*\)?\s*", user_raw)
    std_point_match = re.fullmatch(r"\s*\(?\s*([^,，\s]+)\s*[，,]\s*([^)）\s]+)\s*\)?\s*", std_raw)
    if point_match and std_point_match:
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

    # 策略 C：多个根的形式 "a,b" —— 各自解析比较
    u_parts = [p.strip() for p in re.split(r"[，,]", user_raw) if p.strip()]
    s_parts = [p.strip() for p in re.split(r"[，,]", std_raw) if p.strip()]
    if len(u_parts) > 1 and len(s_parts) > 1:
        all_match = True
        for up, sp_ans in zip(u_parts, s_parts):
            try:
                u = sp.sympify(_preprocess_expr(up))
                s = sp.sympify(_preprocess_expr(sp_ans))
                if sp.simplify(u - s) != 0:
                    all_match = False
                    break
            except Exception:
                all_match = False
                break
        if all_match:
            return True, "多答案逐项匹配"
        else:
            return False, "多答案中至少一项不匹配"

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
    知识点学习页面。
    左侧选分类 → 右边选知识点 → 展示定义/易错点/例题。
    """
    st.title("📚 知识点学习")
    st.caption("初中数学四大领域核心知识点，点击就能学")

    knowledge_list = db.get("knowledge", [])
    categories = list(dict.fromkeys(k["category"] for k in knowledge_list))  # 去重保序

    # 分类选择
    col1, col2 = st.columns([1, 3])
    with col1:
        category = st.radio("选择领域", categories, index=0, key="knowledge_cat")
    with col2:
        # 该分类下的知识点
        cat_knowledge = [k for k in knowledge_list if k["category"] == category]
        knowledge_names = [k["name"] for k in cat_knowledge]
        selected_name = st.selectbox("选择知识点", knowledge_names, key="knowledge_select")
        selected = next(k for k in cat_knowledge if k["name"] == selected_name)

    st.divider()

    # 核心定义
    st.subheader(f"🎯 {selected['name']}")
    render_mixed(selected["overview"])

    # 易错警示
    st.subheader("⚠️ 易错警示")
    for i, tip in enumerate(selected.get("common_mistakes", []), 1):
        render_mixed(f"**{i}.** {tip}")

    # 经典例题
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
                render_mixed(ex["answer"])
                st.info(f"💡 {ex.get('explanation', '')}")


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
    col1, col2, col3 = st.columns(3)
    with col1:
        categories = list(dict.fromkeys(k["category"] for k in knowledge_list))
        selected_category = st.selectbox("领域", ["全部"] + categories, key="p_cat")
    with col2:
        if selected_category == "全部":
            cat_kids = [k["id"] for k in knowledge_list]
        else:
            cat_kids = [k["id"] for k in knowledge_list if k["category"] == selected_category]
        kid_names = {k["id"]: k["name"] for k in knowledge_list}
        kid_options = [("全部", "all")] + [(kid_names[ki], ki) for ki in cat_kids]
        selected_kid = st.selectbox(
            "知识点",
            [opt[0] for opt in kid_options],
            format_func=lambda x: x,
            key="p_kid",
        )
        selected_kid_val = dict(kid_options)[selected_kid]
    with col3:
        difficulties = ["全部", "简单", "中等", "困难"]
        selected_diff = st.selectbox("难度", difficulties, key="p_diff")

    # --- 筛选题目 ---
    filtered = questions
    if selected_kid_val != "all":
        filtered = [q for q in filtered if q["kid"] == selected_kid_val]
    if selected_diff != "全部":
        filtered = [q for q in filtered if q.get("difficulty") == selected_diff]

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

    col_submit, col_next, _ = st.columns([1, 1, 2])
    submit_pressed = col_submit.button("✅ 提交判题", use_container_width=True)
    next_pressed = col_next.button("➡️ 下一题", use_container_width=True)

    if submit_pressed:
        result = check_answer(question, user_input)
        _show_judgment(question, user_input, result)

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
    """
    st.title("📒 我的错题本")
    st.caption("温故知新，错题重做是最高效的复习方式")

    errors = load_errors()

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
        with st.expander(f"📂 {kn_name}（{len(errs)} 道）", expanded=True):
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

                # 重做区
                new_input = st.text_input(
                    "✏️ 再做一次！",
                    key="redo_" + err["qid"],
                    placeholder="重新输入答案",
                )
                col1, col2 = st.columns(2)
                if col1.button("🔄 重新判题", key="redo_submit_" + err["qid"]):
                    # 找原题目做判题（用 question 字段）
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

                if col2.button("🗑️ 标记已掌握", key="remove_" + err["qid"]):
                    # 从错题本移除
                    updated = [e for e in load_errors() if e.get("qid") != err["qid"]]
                    save_errors(updated)
                    st.success("✅ 已从错题本移除！刷新页面查看最新错题本~")


# ============================================================
# 主入口
# ============================================================

def main():
    # 页面基础配置
    st.set_page_config(
        page_title="初中数学智能题库学习系统",
        page_icon="📐",
        layout="wide",
    )

    db = load_db()

    # --- 侧边栏 ---
    with st.sidebar:
        st.title("📐 初中数学智能题库")
        st.caption("不仅判对错，还帮你找到错因~")
        st.markdown("---")
        page = st.radio(
            "选择模块",
            ["知识点学习 📚", "智能刷题 ✍️", "错题本 📒"],
            index=0,
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("### 📊 学习数据")
        errors = load_errors()
        st.markdown(f"- 📒 错题：**{len(errors)}** 道")
        st.markdown(f"- 📚 知识点：**{len(db.get('knowledge', []))}** 个")
        st.markdown(f"- ✍️  题库：**{len(db.get('questions', []))}** 道")
        st.markdown("---")
        st.caption("💡 支持 LaTeX 公式\n💡 SymPy 智能判题\n💡 Matplotlib 函数绘图")

    # --- 页面路由 ---
    if "知识点学习" in page:
        render_knowledge_page(db)
    elif "智能刷题" in page:
        render_practice_page(db)
    elif "错题本" in page:
        render_error_book_page(db)


if __name__ == "__main__":
    main()
