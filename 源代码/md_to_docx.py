"""
将 Markdown 论文转换为 Word (docx) 格式
使用 python-docx + markdown 库实现

特性：
- 中文字体自动设置（宋体/黑体）
- 各级标题样式
- 表格转换
- 代码块保留
- 图片插入（自动从实验结果/目录读取）
- 页眉页脚
- 行距、首行缩进
"""
import os
import re
from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import markdown
from markdown.util import AtomicString


# ============== 路径配置 ==============
BASE_DIR = r'C:\Users\a1442\Desktop\人工智能基础大作业\交付物'
MD_FILE = os.path.join(BASE_DIR, '论文',
    '23软工本2班-2023103010099-杨明宇-基于深度学习的外卖评论情感分析研究.md')
DOCX_FILE = os.path.join(BASE_DIR, '论文',
    '23软工本2班-2023103010099-杨明宇-基于深度学习的外卖评论情感分析研究.docx')
FIG_DIR = os.path.join(BASE_DIR, '实验结果')


# ============== 字体设置 ==============
def set_zh_font(run, font_name='宋体', size=12, bold=False):
    """设置中文字体（同时设置西文和中文）"""
    run.font.name = font_name
    r = run._element
    rPr = r.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.insert(0, rFonts)
    rFonts.set(qn('w:eastAsia'), font_name)
    rFonts.set(qn('w:ascii'), font_name)
    rFonts.set(qn('w:hAnsi'), font_name)
    run.font.size = Pt(size)
    run.bold = bold


# ============== 解析 Markdown ==============
def parse_markdown_to_blocks(md_text):
    """
    将 Markdown 文本解析为结构化块列表
    每块是 (type, content) 形式
    """
    blocks = []
    lines = md_text.split('\n')
    i = 0
    in_code = False
    code_lang = ''
    code_lines = []

    while i < len(lines):
        line = lines[i]

        # 代码块
        if line.strip().startswith('```'):
            if not in_code:
                in_code = True
                code_lang = line.strip()[3:].strip()
                code_lines = []
            else:
                in_code = False
                blocks.append(('code', '\n'.join(code_lines), code_lang))
                code_lines = []
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        # 标题
        m = re.match(r'^(#{1,6})\s+(.*)$', line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            blocks.append(('heading', level, title))
            i += 1
            continue

        # 水平线
        if line.strip() == '---':
            blocks.append(('hr', None))
            i += 1
            continue

        # 表格（多行）
        if '|' in line and i + 1 < len(lines) and re.match(r'^\s*\|[\s\-:|]+\|', lines[i + 1]):
            table_lines = [line]
            i += 1
            while i < len(lines) and '|' in lines[i]:
                table_lines.append(lines[i])
                i += 1
            # 解析表格
            header = [c.strip() for c in table_lines[0].split('|')[1:-1]]
            rows = []
            for tl in table_lines[2:]:
                row = [c.strip() for c in tl.split('|')[1:-1]]
                rows.append(row)
            blocks.append(('table', header, rows))
            continue

        # 列表项
        m = re.match(r'^(\s*)[-*]\s+(.*)$', line)
        if m:
            indent = len(m.group(1))
            content = m.group(2).strip()
            blocks.append(('list', indent, content))
            i += 1
            continue

        # 数字列表
        m = re.match(r'^(\s*)\d+\.\s+(.*)$', line)
        if m:
            indent = len(m.group(1))
            content = m.group(2).strip()
            blocks.append(('list', indent, content))
            i += 1
            continue

        # 空行
        if not line.strip():
            i += 1
            continue

        # 普通段落（合并连续非空行）
        para_lines = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and \
              not re.match(r'^(#{1,6}\s+|```|\s*[-*]\s+|\s*\d+\.\s+|\s*\|)', lines[i]) and \
              lines[i].strip() != '---':
            para_lines.append(lines[i])
            i += 1
        blocks.append(('para', ' '.join(para_lines)))

    return blocks


# ============== 解析内联格式 ==============
def parse_inline(text):
    """
    解析行内格式：粗体、斜体、代码、图片
    返回 [(text, {'bold': bool, 'italic': bool, 'code': bool}), ...]
    """
    segments = []
    # 匹配 **bold**、*italic*、`code`、![alt](url)
    pattern = re.compile(
        r'(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|!\[[^\]]*\]\([^)]+\))'
    )
    last_end = 0
    for m in pattern.finditer(text):
        # 前面的纯文本
        if m.start() > last_end:
            segments.append((text[last_end:m.start()], {}))
        token = m.group(0)
        if token.startswith('**'):
            segments.append((token[2:-2], {'bold': True}))
        elif token.startswith('*'):
            segments.append((token[1:-1], {'italic': True}))
        elif token.startswith('`'):
            segments.append((token[1:-1], {'code': True}))
        elif token.startswith('!['):
            # 图片
            mm = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', token)
            alt, url = mm.group(1), mm.group(2)
            segments.append(('__IMAGE__', {'url': url, 'alt': alt}))
        last_end = m.end()
    if last_end < len(text):
        segments.append((text[last_end:], {}))
    if not segments:
        segments.append((text, {}))
    return segments


# ============== 写入 Word ==============
def add_heading(doc, level, text):
    """添加标题（应用 Word 内置 Heading 样式，让 Word 识别为一/二/三级标题）"""
    # 映射 markdown level 到 Word Heading 样式
    # 论文主标题（一级）→ Heading 1
    # 章节/小节（二级）→ Heading 2
    # 子节（三级）→ Heading 3
    if level <= 1:
        style_name = 'Heading 1'
    elif level == 2:
        style_name = 'Heading 2'
    elif level == 3:
        style_name = 'Heading 3'
    else:
        style_name = 'Heading 4'

    p = doc.add_paragraph(style=style_name)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level <= 1 else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(18 if level <= 2 else 12)
    p.paragraph_format.space_after = Pt(12 if level <= 2 else 6)
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(text)
    if level <= 1:
        set_zh_font(run, '黑体', 18, True)
    elif level == 2:
        set_zh_font(run, '黑体', 16, True)
    elif level == 3:
        set_zh_font(run, '黑体', 14, True)
    elif level == 4:
        set_zh_font(run, '黑体', 13, True)
    else:
        set_zh_font(run, '黑体', 12, True)
    return p


def add_para(doc, text, font_size=12, first_line_indent=True, italic_runs=None):
    """添加段落"""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    if first_line_indent:
        p.paragraph_format.first_line_indent = Cm(0.74)  # 2 个汉字

    segments = parse_inline(text)
    for seg_text, seg_fmt in segments:
        if seg_text == '__IMAGE__':
            # 跳过图片（图片单独插入）
            continue
        run = p.add_run(seg_text)
        set_zh_font(run, '宋体', font_size)
        if seg_fmt.get('bold'):
            run.bold = True
        if seg_fmt.get('italic'):
            run.italic = True
        if seg_fmt.get('code'):
            run.font.name = 'Consolas'
            set_zh_font(run, '宋体', font_size)
    return p


def add_code_block(doc, code_text, lang='python'):
    """添加代码块（等宽字体）"""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(6)
    lines = code_text.split('\n')
    for i, line in enumerate(lines):
        if i > 0:
            p.add_run('\n')
        run = p.add_run(line if line else ' ')
        run.font.name = 'Consolas'
        r = run._element
        rPr = r.get_or_add_rPr()
        rFonts = OxmlElement('w:rFonts')
        rFonts.set(qn('w:ascii'), 'Consolas')
        rFonts.set(qn('w:hAnsi'), 'Consolas')
        rFonts.set(qn('w:eastAsia'), '宋体')
        rPr.insert(0, rFonts)
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    return p


def add_table(doc, header, rows):
    """添加表格（三线表）"""
    table = doc.add_table(rows=1 + len(rows), cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Light Grid Accent 1'  # 占位，后面覆盖

    # 表头
    hdr = table.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ''
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        set_zh_font(run, '黑体', 11, True)
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    # 数据行
    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            if c_idx < len(cells):
                cells[c_idx].text = ''
                p = cells[c_idx].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(val)
                set_zh_font(run, '宋体', 10)
                cells[c_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    return table


def add_image_placeholder(doc, caption, fig_num):
    """添加图片占位符（带图注）"""
    # 实际图片需手动插入
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(f'【图{fig_num}：{caption}】')
    set_zh_font(run, '黑体', 11, True)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    # 提示
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(12)
    run2 = p2.add_run('（请在 Word 中插入对应图片：实验结果/目录）')
    set_zh_font(run2, '楷体', 10)
    run2.font.color.rgb = RGBColor(0x99, 0x99, 0x99)
    run2.italic = True


# 图文件路径（已禁用：本版论文无图片）
FIG_FILES = {}
_inserted_figs = set()


def _insert_fig(doc, fig_num):
    """空实现：不再插入图片"""
    pass


def setup_page(doc):
    """页面设置：A4 + 标准边距"""
    for section in doc.sections:
        section.page_height = Cm(29.7)  # A4
        section.page_width = Cm(21.0)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(3.18)
        section.right_margin = Cm(3.18)


def add_header_footer(doc):
    """页眉页脚：已禁用（按用户要求去除）"""
    # 模板没有页眉页脚，按用户要求清空
    pass


# ============== 主流程 ==============
def convert():
    print(f'[INFO] 读取 Markdown: {MD_FILE}')
    with open(MD_FILE, 'r', encoding='utf-8') as f:
        md_text = f.read()

    print('[INFO] 解析 Markdown 结构...')
    blocks = parse_markdown_to_blocks(md_text)
    print(f'  共 {len(blocks)} 个块')

    # 创建 Word 文档
    doc = Document()
    setup_page(doc)
    add_header_footer(doc)

    # 设置默认样式
    style = doc.styles['Normal']
    style.font.name = '宋体'
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    style.font.size = Pt(12)

    # 计数器
    fig_counter = 0
    table_counter = 0
    in_intro = False
    # 注意：本版论文已删除所有图片，下方图处理逻辑全部禁用
    fig_after_section = {}  # 4.2/4.3/4.4 不再自动插入图片
    fig_after_para = {}
    paragraphs_seen = set()  # 已匹配过的 para，避免重复插入
    for block in blocks:
        btype = block[0]

        if btype == 'heading':
            level, title = block[1], block[2]
            # 跳过第一个一级标题（论文题目）
            if level == 1 and '基于' in title and '研究' in title and not in_intro:
                # 用作论文题目
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(24)
                p.paragraph_format.space_after = Pt(18)
                run = p.add_run(title)
                set_zh_font(run, '黑体', 22, True)
                in_intro = True
                continue

            # "目  录"标题：分页后输出
            if title.strip() == '目  录':
                from docx.enum.text import WD_BREAK
                p_break = doc.add_paragraph()
                run_break = p_break.add_run()
                run_break.add_break(WD_BREAK.PAGE)
                add_heading(doc, level, title)
                continue

            # "参考文献"标题：分页后输出（不区分级别）
            if title.strip() == '参考文献':
                from docx.enum.text import WD_BREAK
                p_break = doc.add_paragraph()
                run_break = p_break.add_run()
                run_break.add_break(WD_BREAK.PAGE)
                add_heading(doc, level, title)
                continue

            # "第X章 XXX"标题：分页后输出（章节起始）
            if title.strip().startswith('第') and '章' in title and level <= 2:
                from docx.enum.text import WD_BREAK
                p_break = doc.add_paragraph()
                run_break = p_break.add_run()
                run_break.add_break(WD_BREAK.PAGE)
                add_heading(doc, level, title)
                continue

            add_heading(doc, level, title)

            # 在 4.x 节标题后插入图片
            for sec, fig_num in fig_after_section.items():
                if title.strip().startswith(sec) and fig_num not in {img_fig for img_fig in [1, 3, 4]}:
                    pass  # 跳过，下面统一处理
            # 简化：直接在标题后插入
            for sec, fig_num in fig_after_section.items():
                if title.strip().startswith(sec):
                    _insert_fig(doc, fig_num)
                    break

        elif btype == 'para':
            text = block[1].strip()
            if not text:
                continue
            # 本版论文无图片、无表格，所有段落都直接添加为正文
            add_para(doc, text)

        elif btype == 'table':
            header, rows = block[1], block[2]
            if rows:
                add_table(doc, header, rows)
                # 表后空行
                doc.add_paragraph()

        elif btype == 'code':
            code_text = block[1]
            if code_text.strip():
                add_code_block(doc, code_text, block[2])

        elif btype == 'list':
            indent, content = block[1], block[2]
            # 目录条目用专门样式（一级加粗、二级正常）
            is_toc = (content.startswith('第') and '章' in content) or \
                     (content.startswith('参考文献')) or \
                     (len(content) < 30 and any(c.isdigit() for c in content[:6]))

            if is_toc:
                # 目录样式：一级加粗、二级缩进
                p = doc.add_paragraph()
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.space_after = Pt(2)
                if indent == 0:
                    # 一级章节（无缩进）
                    p.paragraph_format.left_indent = Cm(0)
                    run = p.add_run(content)
                    set_zh_font(run, '黑体', 12, True)
                else:
                    # 二级章节（缩进）
                    p.paragraph_format.left_indent = Cm(0.74)
                    run = p.add_run(content)
                    set_zh_font(run, '宋体', 11)
            else:
                # 普通列表
                p = doc.add_paragraph(style='List Bullet')
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.left_indent = Cm(0.74 + indent * 0.5)
                p.paragraph_format.first_line_indent = Cm(-0.5)
                p.paragraph_format.space_after = Pt(3)
                segments = parse_inline(content)
                for seg_text, seg_fmt in segments:
                    if seg_text == '__IMAGE__':
                        continue
                    run = p.add_run(seg_text)
                    set_zh_font(run, '宋体', 12)
                    if seg_fmt.get('bold'):
                        run.bold = True

        elif btype == 'hr':
            # 跳过水平线
            pass

    # 保存
    print(f'[INFO] 保存 Word: {DOCX_FILE}')
    doc.save(DOCX_FILE)
    size = os.path.getsize(DOCX_FILE)
    print(f'[OK] 转换完成！文件大小: {size/1024:.1f} KB')


if __name__ == '__main__':
    convert()
