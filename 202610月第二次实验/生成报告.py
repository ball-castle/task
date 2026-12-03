# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "结果"
TEMPLATE = ROOT.parent / ".work" / "lab_template_review" / "template_reference" / "1-实验报告-reference.docx"
DOCX_OUT = ROOT / "实验报告_模板版.docx"
SOURCE_CODE = ROOT / "实验程序.py"

CLASS_IDS = [1, 2, 3]
CLASS_NAMES = {1: "汽车", 2: "鸟", 3: "猫"}
MODEL_NAMES = {
    "Gaussian Bayes (RGB)": "Gaussian Bayes（RGB）",
    "Fisher": "Fisher 线性判别",
    "SVM linear": "线性 SVM",
    "SVM RBF approx": "RBF 近似 SVM",
}


def load_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def dec(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def set_font(run, name: str = "宋体", size: float = 10.5, bold: bool | None = None) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_paragraph(paragraph, text: str, *, size: float = 10.5, bold: bool = False,
                  align=WD_ALIGN_PARAGRAPH.LEFT, font: str = "宋体") -> None:
    for run in paragraph.runs:
        run.text = ""
    paragraph.alignment = align
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.15
    run = paragraph.add_run(text)
    set_font(run, font, size, bold)


def clear_cell(cell) -> None:
    tc = cell._tc
    for child in list(tc):
        if child.tag != qn("w:tcPr"):
            tc.remove(child)
    tc.add_p()
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP


def add_para(cell, text: str = "", *, bold: bool = False, size: float = 10.5,
             align=WD_ALIGN_PARAGRAPH.LEFT, after: float = 4, font: str = "宋体",
             keep_with_next: bool = False):
    paragraph = cell.add_paragraph()
    paragraph.alignment = align
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.line_spacing = 1.12
    paragraph.paragraph_format.keep_with_next = keep_with_next
    if text:
        run = paragraph.add_run(text)
        set_font(run, font, size, bold)
    return paragraph


def add_heading(cell, text: str):
    return add_para(cell, text, bold=True, size=11, after=3, keep_with_next=True)


def shade(cell, fill: str = "E9EFF5") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=35, start=55, bottom=35, end=55) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    mar = tc_pr.first_child_found_in("w:tcMar")
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tc_pr.append(mar)
    for edge, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = mar.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_table(cell, headers: list[str], rows: list[list[str]], *, weights: list[float] | None = None,
              font_size: float = 8.0):
    table = cell.add_table(rows=1, cols=len(headers))
    table.style = "Normal Table"
    table.autofit = False
    old_borders = table._tbl.tblPr.find(qn("w:tblBorders"))
    if old_borders is not None:
        table._tbl.tblPr.remove(old_borders)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement(f"w:{edge}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), "000000")
        borders.append(border)
    table._tbl.tblPr.append(borders)
    total_width = 6.45
    if weights is None:
        weights = [1.0] * len(headers)
    weight_sum = sum(weights)
    widths = [total_width * weight / weight_sum for weight in weights]
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for idx, tc in enumerate(row.cells):
            tc.width = Inches(widths[idx])
            set_cell_margins(tc)
            tc.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for idx, value in enumerate(headers):
        target = table.rows[0].cells[idx]
        target.width = Inches(widths[idx])
        shade(target)
        p = target.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(value)
        set_font(run, "宋体", font_size, True)
    header_pr = table.rows[0]._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    header_pr.append(repeat)
    for values in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(values):
            cells[idx].width = Inches(widths[idx])
            set_cell_margins(cells[idx])
            cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cells[idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(value))
            set_font(run, "宋体", font_size)
        table.rows[-1]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    add_para(cell, "", size=8, after=1)
    return table


def add_figure(cell, filename: str, caption: str, width: float = 5.75) -> None:
    path = RESULTS / filename
    if not path.exists():
        raise FileNotFoundError(path)
    paragraph = cell.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(1)
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    add_para(cell, caption, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=5)


def add_metric_table(cell, summary_rows: list[dict]) -> None:
    rows = [[
        MODEL_NAMES[row["model"]], pct(row["accuracy"]), pct(row["error_rate"]),
        dec(row["macro_precision"]), dec(row["macro_recall"]), dec(row["macro_f1"]),
    ] for row in summary_rows]
    add_table(cell, ["模型", "准确率", "错误率", "宏精确率", "宏召回率", "宏 F1"], rows,
              weights=[2.5, 1.0, 1.0, 1.15, 1.15, 0.9], font_size=7.8)


def main() -> None:
    summary = json.loads((RESULTS / "实验汇总.json").read_text(encoding="utf-8"))
    model_rows = summary["models"]
    by_model = {row["model"]: row for row in model_rows}
    class_rows = load_csv("各类别指标.csv")
    confusion_rows = load_csv("混淆矩阵.csv")
    svm_rows = load_csv("SVM参数比较.csv")
    bayes_rows = load_csv("Bayes_RGB与灰度.csv")
    prior_rows = load_csv("Fisher先验敏感性.csv")

    doc = Document(TEMPLATE)
    # Preserve the template title and existing course line, geometry, table grid and blank signature fields.
    if len(doc.paragraphs) < 3:
        raise ValueError("Unexpected report template: title/course paragraphs are missing.")

    form = doc.tables[0]
    for row_idx, col_idx, value in (
        (0, 1, ""),
        (0, 3, "11.03"),
        (1, 1, ""),
    ):
        p = form.cell(row_idx, col_idx).paragraphs[0]
        set_paragraph(p, value, size=10.5)

    title_cell = form.cell(2, 1)
    clear_cell(title_cell)
    set_paragraph(title_cell.paragraphs[0], "CIFAR-10 三类图像 Bayes、Fisher 与 SVM 分类",
                  size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    purpose = form.cell(3, 1)
    clear_cell(purpose)
    add_para(purpose,
             "本实验以 CIFAR-10 中的汽车、鸟和猫三类彩色图像为对象，构建三分类器，比较 Bayes 判别、Fisher 线性判别与支持向量机在统一训练/测试划分上的识别表现。每幅 32×32 RGB 图像按数据文件的 R、G、B 通道顺序展开为 3072 维向量，像素缩放到 [0,1]。")
    add_para(purpose,
             "实验重点是把高维像素表示与三类判别模型结合起来：用对角高斯模型估计 Bayes 类条件概率，用共享类内协方差构造 Fisher 判别分数，并通过验证集选择线性 SVM 与 RBF 核近似 SVM 的参数。实验同时考察颜色通道、类别先验和核参数变化对分类结果的影响。")

    principle = form.cell(4, 1)
    clear_cell(principle)
    add_heading(principle, "数据集与预处理")
    add_para(principle,
             "CIFAR-10 官方数据含 10 类 32×32 彩色图像。按官方 Python 版本标签，类别 1、2、3 分别为 automobile、bird、cat。训练部分从五个训练批次读取三类样本，每类 5000 张；官方测试批次每类 1000 张。故主实验使用 15000 张训练图和 3000 张独立测试图，像素保留 RGB 信息并缩放到 [0,1]。")
    add_table(principle, ["类别", "官方标签", "训练数", "测试数"],
              [[CLASS_NAMES[k], str(k), "5000", "1000"] for k in CLASS_IDS],
              weights=[1.4, 1.2, 1.2, 1.2], font_size=8.5)
    add_para(principle,
             "SVM 参数筛选仅使用训练集内部的分层划分：12000 张用于拟合，3000 张用于验证，随机种子为 2026。选定参数后在全部 15000 张训练图上重新拟合，最后只在官方测试集上报告一次性能。测试标签未参与特征处理或参数选择。")
    add_figure(principle, "图1_CIFAR10样本.png", "图 1  CIFAR-10 汽车、鸟和猫的训练样本示例", width=5.55)

    add_heading(principle, "Bayes 判别")
    add_para(principle,
             "设类别为 ωₖ、像素向量为 x。采用每一维条件独立的高斯近似，训练样本估计均值 μₖⱼ 和方差 σ²ₖⱼ；方差设置 10⁻⁵ 下限以保证数值稳定。最小错误率规则等价于选择对数后验分数最大的类别：")
    add_para(principle,
             "gₖ(x)=ln P(ωₖ) − ½ Σⱼ[ln(2πσ²ₖⱼ)+(xⱼ−μₖⱼ)²/σ²ₖⱼ]，  ŷ=argmaxₖ gₖ(x)。",
             size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=5)
    add_para(principle,
             "高阶对照将 RGB 的 3072 维表示与按 0.299R+0.587G+0.114B 转换得到的 1024 维灰度表示进行比较；训练和测试样本划分保持不变，以测试准确率、宏 F1 和类别召回率评估颜色信息带来的变化。")

    add_heading(principle, "Fisher 线性判别")
    add_para(principle,
             "Fisher 判别以共享类内散度衡量各像素维度的类内波动，并以各类均值形成线性判别方向。考虑到 3072 维完整协方差矩阵计算开销较大，本实验使用共享对角协方差：对每类方差按自由度加权合并，并加上 0.001×平均方差的岭项。对应得分为 gₖ(x)=μₖᵀΣw⁻¹x−½μₖᵀΣw⁻¹μₖ+lnP(ωₖ)，选择得分最高的类别。")
    add_para(principle,
             "先验敏感性对照分别令汽车先验为 1/3、0.5、0.7，鸟与猫平分剩余先验；观察三类召回率和总体指标变化，以检验决策边界对类别先验设定的响应。")

    add_heading(principle, "支持向量机与评价指标")
    add_para(principle,
             "线性及 RBF 映射后的 SVM 均采用一对多平方铰链目标 J(W,b)=½(||W||²+||b||²)+CΣᵢₖmax(0,1−yᵢₖ(wₖᵀxᵢ+bₖ))²，其中 yᵢₖ∈{−1,+1}。使用 PyTorch 的 L-BFGS 在 CUDA 上优化。线性模型搜索 C∈{0.01,0.1,1,10}；非线性对照用 RBF 核 K(x,z)=exp(−γ||x−z||²)，以 128 个训练样本构造 Nyström 近似特征，搜索 γ∈{0.0001,0.0005,0.001,0.002} 和 C∈{0.1,1,10}。参数仅按验证宏 F1 选择，准确率作为并列时的次级判据。")
    add_para(principle,
             "评价指标包括准确率 Acc、错误率 1−Acc、宏精确率、宏召回率和宏 F1。宏平均先分别计算汽车、鸟、猫的一对多指标，再对三类等权平均；另报告逐类 Precision、Recall、F1 与混淆矩阵，以呈现类别间的错分结构。")
    add_para(principle,
             "逐类指标按 Pₖ=TPₖ/(TPₖ+FPₖ)、Rₖ=TPₖ/(TPₖ+FNₖ)、F1ₖ=2PₖRₖ/(Pₖ+Rₖ) 计算；宏指标为三类指标的算术平均。准确率为正确分类数除以测试样本总数，错误率为 1−Acc。")

    add_heading(principle, "RBF 核的 Nyström 近似")
    add_para(principle,
             "从训练折选取 m=128 个基样本 B，计算基核矩阵 K(B,B)=UΛUᵀ，并将样本映射为 Z=K(X,B)UΛ⁻¹ᐟ²。映射后使用线性平方铰链分类器，因此可在保留 RBF 非线性特征的同时处理全部训练图像。四个 γ 值分别重新拟合映射；每个 γ 下比较 C=0.1、1、10。")

    add_heading(principle, "实验步骤")
    for step in (
        "1）读取五个训练批次与官方测试批次，按标签筛选汽车、鸟、猫三类，并核对每类训练 5000 张、测试 1000 张。",
        "2）将每幅图像整理为 3072 维 RGB 像素向量并归一化；另生成灰度向量用于 Bayes 特征表示对照。",
        "3）只用训练数据估计对角高斯 Bayes 参数和 Fisher 共享类内方差，形成三类判别得分。",
        "4）对训练集作固定的分层拟合/验证划分，比较线性 SVM 的 C 与 RBF 近似 SVM 的 C、γ。",
        "5）用选定参数在全部训练样本上重新拟合，在官方测试集上计算总体及逐类指标，导出混淆矩阵和图表。",
    ):
        add_para(principle, step, size=10, after=2)
    add_para(principle,
             f"计算环境：{summary['gpu_device']}；PyTorch {summary['torch_version']}，CUDA {summary['cuda_version']}。SVM 参数搜索与 RBF 近似映射在 GPU 上执行。",
             size=9.5, after=4)

    results = form.cell(5, 1)
    clear_cell(results)
    add_para(results, "（写不完时，可另附稿纸。）", size=9.5,
             align=WD_ALIGN_PARAGRAPH.RIGHT, after=3)
    add_heading(results, "测试集总体结果")
    add_para(results,
             "四种分类模型使用相同的 15000 张训练图和 3000 张官方测试图。表 1 汇总总体性能；宏平均指标对三类等权，避免类别数量差异影响比较。")
    add_metric_table(results, model_rows)
    add_para(results, "表 1  四种分类模型在 CIFAR-10 三类官方测试集上的性能",
             size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)

    best = max(model_rows, key=lambda row: (row["accuracy"], row["macro_f1"]))
    linear = by_model["SVM linear"]
    rbf = by_model["SVM RBF approx"]
    delta = rbf["accuracy"] - linear["accuracy"]
    add_para(results,
             f"在本次固定测试集上，{MODEL_NAMES[best['model']]}取得最高准确率 {pct(best['accuracy'])}，宏 F1 为 {dec(best['macro_f1'])}。线性 SVM 与 RBF 近似 SVM 的准确率分别为 {pct(linear['accuracy'])} 和 {pct(rbf['accuracy'])}，两者相差 {pct(abs(delta))}；这一对照反映在当前像素表示与参数范围下，线性边界和非线性映射的测试表现。Bayes 与 Fisher 的指标见表 1。")

    add_heading(results, "类别指标与错分结构")
    per_class_table = []
    for model in model_rows:
        for label in CLASS_IDS:
            row = next(item for item in class_rows
                       if item["model"] == model["model"] and int(item["class_id"]) == label)
            per_class_table.append([
                MODEL_NAMES[model["model"]], CLASS_NAMES[label],
                pct(float(row["precision"])), pct(float(row["recall"])), pct(float(row["f1"])),
            ])
    add_table(results, ["模型", "类别", "Precision", "Recall", "F1"], per_class_table,
              weights=[2.4, 1.0, 1.2, 1.2, 1.0], font_size=7.8)
    add_para(results, "表 2  各模型在汽车、鸟和猫类别上的逐类指标",
             size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)

    matrix_by_model: dict[str, list[list[int]]] = {}
    for name in MODEL_NAMES:
        matrix = [[0] * 3 for _ in range(3)]
        for row in confusion_rows:
            if row["model"] == name:
                i = CLASS_IDS.index(next(k for k, v in CLASS_NAMES.items() if v == row["true_class"]))
                j = CLASS_IDS.index(next(k for k, v in CLASS_NAMES.items() if v == row["predicted_class"]))
                matrix[i][j] = int(row["count"])
        matrix_by_model[name] = matrix
    top_matrix = matrix_by_model[best["model"]]

    error_pairs = []
    for name, matrix in matrix_by_model.items():
        for i, true_label in enumerate(CLASS_IDS):
            for j, predicted_label in enumerate(CLASS_IDS):
                if i != j and matrix[i][j] > 0:
                    error_pairs.append((matrix[i][j], MODEL_NAMES[name], CLASS_NAMES[true_label], CLASS_NAMES[predicted_label]))
    error_pairs.sort(reverse=True)
    if error_pairs:
        error_text = "；".join(f"{m}：{true}→{pred} {count} 张" for count, m, true, pred in error_pairs[:4])
        correct_counts = "、".join(str(top_matrix[i][i]) for i in range(3))
        add_para(results, f"{MODEL_NAMES[best['model']]}对汽车、鸟和猫的正确分类数分别为 {correct_counts} / 1000。各模型较集中的错分为 {error_text}；低分辨率像素外观重叠会模糊类别边界，混淆矩阵见图 2。")
    add_figure(results, "图2_测试集混淆矩阵.png", "图 2  四种模型在固定测试集上的混淆矩阵", width=5.8)
    add_figure(results, "图3_模型性能比较.png", "图 3  总体测试指标与逐类召回率比较", width=5.8)

    rgb = next(row for row in bayes_rows if row["representation"].startswith("RGB"))
    gray = next(row for row in bayes_rows if row["representation"].startswith("灰度"))
    add_para(
        results,
        f"高阶对照一：对角高斯 Bayes 下，RGB（3072 维）与灰度（1024 维）的准确率/宏 F1 分别为 {pct(float(rgb['accuracy']))}/{dec(float(rgb['macro_f1']))} 与 {pct(float(gray['accuracy']))}/{dec(float(gray['macro_f1']))}。汽车、鸟、猫召回率分别为 RGB {pct(float(rgb['recall_1']))}/{pct(float(rgb['recall_2']))}/{pct(float(rgb['recall_3']))}，灰度 {pct(float(gray['recall_1']))}/{pct(float(gray['recall_2']))}/{pct(float(gray['recall_3']))}。保留颜色使准确率提高 {pct(float(rgb['accuracy'])-float(gray['accuracy']))} 个百分点、宏 F1 提高 {dec(float(rgb['macro_f1'])-float(gray['macro_f1']))}。图 4 汇总宏 F1 和 Fisher 先验敏感性。",
    )
    add_figure(results, "图4_高阶实验.png", "图 4  Bayes 特征表示与 Fisher 先验敏感性对照", width=5.7)

    add_heading(results, "高阶对照二：Fisher 类别先验敏感性")
    p_first, p_last = prior_rows[0], prior_rows[-1]
    p_mid = prior_rows[len(prior_rows) // 2]
    add_para(results,
             f"问题：提高汽车先验概率时，Fisher 判别对各类别的识别如何变化？汽车先验依次为 {float(p_first['prior_car']):.3f}、{float(p_mid['prior_car']):.3f} 和 {float(p_last['prior_car']):.3f}，鸟与猫均分余下概率。对应准确率为 {pct(float(p_first['accuracy']))}、{pct(float(p_mid['accuracy']))}、{pct(float(p_last['accuracy']))}；汽车召回为 {pct(float(p_first['recall_1']))}、{pct(float(p_mid['recall_1']))}、{pct(float(p_last['recall_1']))}，鸟召回为 {pct(float(p_first['recall_2']))}、{pct(float(p_mid['recall_2']))}、{pct(float(p_last['recall_2']))}，猫召回为 {pct(float(p_first['recall_3']))}、{pct(float(p_mid['recall_3']))}、{pct(float(p_last['recall_3']))}。图 4 展示了类别召回随先验变化的趋势。")

    add_heading(results, "高阶对照三：SVM 惩罚参数与核宽度")
    best_linear = max([r for r in svm_rows if r["kernel"] == "linear"],
                      key=lambda r: (float(r["validation_macro_f1"]), float(r["validation_accuracy"]), -float(r["C"])))
    best_rbf = max([r for r in svm_rows if r["kernel"] == "RBF-Nystroem"],
                   key=lambda r: (float(r["validation_macro_f1"]), float(r["validation_accuracy"]), -float(r["C"])))
    svm_table = [[
        "线性", dec(float(best_linear["C"]), 3).rstrip("0").rstrip("."), "—",
        pct(float(best_linear["validation_accuracy"])), dec(float(best_linear["validation_macro_f1"])), "选中",
    ], [
        "RBF 近似", dec(float(best_rbf["C"]), 3).rstrip("0").rstrip("."),
        dec(float(best_rbf["gamma"]), 4).rstrip("0").rstrip("."),
        pct(float(best_rbf["validation_accuracy"])), dec(float(best_rbf["validation_macro_f1"])), "选中",
    ]]
    add_table(results, ["核", "C", "γ", "验证准确率", "验证宏 F1", "最终参数"], svm_table,
              weights=[1.3, 0.7, 0.9, 1.1, 1.1, 0.8], font_size=7.6)
    add_para(results,
             f"验证集选择的线性 SVM 参数为 C={best_linear['C']}；RBF 近似 SVM 参数为 C={best_rbf['C']}、γ={best_rbf['gamma']}。对照问题是：在固定内部验证划分下，惩罚参数 C 与核宽度 γ 如何影响验证宏 F1？表 3 列出最终选定参数的验证指标，图 5 展示完整搜索网格。全部搜索记录保存在随附的“结果/SVM参数比较.csv”中。最终测试只使用验证阶段选出的参数，并在完整训练集重拟合。")
    add_para(results, "表 3  SVM 验证集最终选定参数的表现",
             size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=3)
    add_figure(results, "图5_SVM参数选择.png", "图 5  SVM 参数选择结果", width=5.75)

    add_heading(results, "结论")
    add_para(results,
             f"在 CIFAR-10 汽车、鸟和猫三类图像的固定官方测试集上，{MODEL_NAMES[best['model']]}准确率为 {pct(best['accuracy'])}、宏 F1 为 {dec(best['macro_f1'])}。四种模型的统一评价表明，像素级高维分类可由概率判别、线性判别和间隔分类方法形成可比较的基线；RGB/灰度、类别先验与 SVM 参数对照进一步量化了特征表示和决策设定对结果的影响。")
    add_para(results,
             "本实验中的 Bayes 与 Fisher 使用对角协方差；SVM 的线性平方铰链优化和 Nyström RBF 映射在 CUDA 上运行。结论对应本次三类选择、像素表示和官方测试划分。")

    add_heading(results, "数据来源与程序说明")
    add_para(results,
             "CIFAR-10 图像和官方训练/测试批次来自 Toronto 大学 CIFAR-10 官方 Python 数据集；类别名称、标签和图像通道顺序依据官方说明[1]。数据集原始介绍见 Krizhevsky 技术报告[2]。程序与报告整理过程中使用 AI 工具协助；NumPy 用于数据处理、Bayes/Fisher 判别与指标统计，PyTorch 实现一对多平方铰链优化和 CUDA 张量运算[4–5]，RBF 低秩映射采用 Nyström 方法[3]。参数搜索、测试指标、混淆矩阵和图表由附带程序在官方数据上实际运行生成。")
    add_para(results, "参考资料", bold=True, size=10.5, after=2)
    for ref in (
        "[1] CIFAR-10 and CIFAR-100 datasets, University of Toronto. https://cave.cs.toronto.edu/kriz/cifar.html",
        "[2] Krizhevsky, A. Learning Multiple Layers of Features from Tiny Images. Technical Report, 2009.",
        "[3] Williams, C. K. I., Seeger, M. Using the Nyström Method to Speed Up Kernel Machines. NIPS 13, 2000. https://papers.nips.cc/paper_files/paper/2000/hash/19de10adbaa1b2ee13f77f679fa1483a-Abstract.html",
        "[4] PyTorch, torch.optim.LBFGS API. https://docs.pytorch.org/docs/stable/generated/torch.optim.LBFGS.html",
        "[5] PyTorch, CUDA semantics. https://docs.pytorch.org/docs/stable/notes/cuda.html",
    ):
        add_para(results, ref, size=8.5, after=1)

    add_heading(results, "附录：实验程序")
    add_para(results,
             "以下代码与独立文件“实验程序.py”一致，可在安装 requirements.txt 所列依赖后运行。默认读取“数据集/cifar-10-batches-py”，也可通过 --data-dir 指定解压目录。",
             size=9.5, after=3)
    code = SOURCE_CODE.read_text(encoding="utf-8").splitlines()
    for line in code:
        p = results.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(8.8)
        p.paragraph_format.keep_together = True
        run = p.add_run(line if line else " ")
        set_font(run, "Consolas", 7.2)

    doc.core_properties.author = ""
    doc.core_properties.title = "CIFAR-10 三类图像 Bayes、Fisher 与 SVM 分类实验报告"
    doc.core_properties.subject = "模式识别课程上机实验"
    # Match the first filled report's minimum result-row height so the final
    # code page does not create a trailing blank page.
    result_trpr = form.rows[5]._tr.get_or_add_trPr()
    result_height = result_trpr.find(qn("w:trHeight"))
    if result_height is None:
        result_height = OxmlElement("w:trHeight")
        result_trpr.append(result_height)
    result_height.set(qn("w:val"), "13900")
    result_height.set(qn("w:hRule"), "atLeast")
    trailing = doc.paragraphs[-1]
    trailing.paragraph_format.space_before = Pt(0)
    trailing.paragraph_format.space_after = Pt(0)
    trailing.paragraph_format.line_spacing = Pt(1)
    trailing_ppr = trailing._p.get_or_add_pPr()
    trailing_rpr = trailing_ppr.find(qn("w:rPr"))
    if trailing_rpr is None:
        trailing_rpr = OxmlElement("w:rPr")
        trailing_ppr.append(trailing_rpr)
    for tag in ("w:sz", "w:szCs"):
        size_node = trailing_rpr.find(qn(tag))
        if size_node is None:
            size_node = OxmlElement(tag)
            trailing_rpr.append(size_node)
        size_node.set(qn("w:val"), "2")
    doc.save(DOCX_OUT)
    print(f"Created: {DOCX_OUT}")
    print(f"Models: {len(model_rows)}; figures: 5; code lines: {len(code)}")


if __name__ == "__main__":
    main()
