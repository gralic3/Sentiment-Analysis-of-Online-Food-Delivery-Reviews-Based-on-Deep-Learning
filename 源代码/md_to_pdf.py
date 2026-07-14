"""
将 Markdown 论文转换为 PDF
使用 fpdf2 + 中文字体

特性：
- 中文字体：标题用黑体、正文用宋体
- 各级标题样式
- 表格转换
- 代码块
- 图片嵌入
- A4 纸张
"""
import os
import re
from fpdf import FPDF


# ============== 路径配置 ==============
BASE_DIR = r'C:\Users\a1442\Desktop\人工智能基础大作业\交付物'
MD_FILE = os.path.join(BASE_DIR, '论文',
    '23软工本2班-2023103010099-杨明宇-基于深度学习的外卖评论情感分析研究.md')
PDF_FILE = os.path.join(BASE_DIR, '论文',
    '23软工本2班-2023103010099-杨明宇-基于深度学习的外卖评论情感分析研究.pdf')
FIG_DIR = os.path.join(BASE_DIR, '实验结果')
FONT_DIR = r'C:\Windows\Fonts'


# 字体路径
# 使用 msyh.ttc（微软雅黑）作为主字体：含完整中英文+数字+符号字形
FONT_SONG = os.path.join(FONT_DIR, 'msyh.ttc')     # 微软雅黑（正文，含中英文）
FONT_HEI = os.path.join(FONT_DIR, 'msyhbd.ttc')    # 微软雅黑 Bold（标题）
FONT_KAI = os.path.join(FONT_DIR, 'simkai.ttf')    # 楷体（图注）
FONT_FANG = os.path.join(FONT_DIR, 'simfang.ttf')  # 仿宋（备用）
FONT_ARIAL = os.path.join(FONT_DIR, 'arial.ttf')   # Arial（英文/数字）
FONT_BACKUP = os.path.join(FONT_DIR, 'NotoSansSC-VF.ttf')  # Noto 思源黑体（备选）


class ThesisPDF(FPDF):
    """论文 PDF 生成器"""

    def __init__(self):
        super().__init__(orientation='P', unit='mm', format='A4')
        self.set_auto_page_break(auto=True, margin=20)
        # 注册中文字体
        self.add_font('Song', '', FONT_SONG, uni=True)
        self.add_font('Hei', '', FONT_HEI, uni=True)
        self.add_font('Kai', '', FONT_KAI, uni=True)
        self.add_font('Arial', '', FONT_ARIAL, uni=True)
        # 字符间距
        self.set_margins(left=25, top=25, right=25)
        self.line_height = 6.5  # 1.5 倍行距

    def set_zh_font(self, family='Song', style='', size=11):
        """设置中文字体（自动处理中文+英文混排）
        中文部分用 Song/Hei，英文/数字部分用 Arial
        fpdf2 暂不支持自动混排，所以我们用一个简单策略：
        - 中文文本用中文族字体（Song/Hei/Kai）
        - 纯英文/数字文本用 Arial
        在输出时根据文本自动判断
        """
        # 简化：默认用中文族字体
        self.set_font(family, style, size)

    def header(self):
        """页眉：已禁用（按用户要求去除）"""
        # 之前显示学校+课程名，按要求改为空
        self.set_y(15)  # 正文起始位置
        self.set_text_color(0, 0, 0)

    def footer(self):
        """页脚：已禁用（按用户要求去除）"""
        pass

    def add_title(self, text):
        """论文主标题"""
        self.set_font('Hei', '', 22)
        self.multi_cell(0, 12, text, align='C')
        self.ln(8)

    def add_subtitle(self, text):
        """副标题（班级学号姓名）"""
        self.set_font('Song', '', 12)
        self.multi_cell(0, 7, text, align='C')
        self.ln(10)

    def add_h1(self, text):
        """一级标题"""
        self.set_font('Hei', '', 16)
        self.ln(4)
        self.multi_cell(0, 9, text, align='C')
        self.ln(3)

    def add_h2(self, text):
        """二级标题"""
        self.set_font('Hei', '', 14)
        self.ln(3)
        self.multi_cell(0, 8, text)
        self.ln(2)

    def add_toc_item(self, text, level=0):
        """目录条目（每行一项，缩进根据层级）

        level=0: 第一章/第二章（一级），加粗
        level=1: X.Y 二级，正常
        """
        # 去掉末尾的 Tab + 页码（如果有）
        # 用 '..........' 模拟省略号
        # 直接用目录项文字，去掉 Tab 和后面的数字
        clean_text = re.sub(r'\t+\d+\s*$', '', text).strip()
        clean_text = re.sub(r'\s+\d+\s*$', '', clean_text).strip()

        if level == 0:
            # 一级条目：黑体加粗
            self.set_font('Hei', '', 12)
            self.ln(2)
        else:
            # 二级条目：宋体
            self.set_font('Song', '', 11)
            self.ln(1)

        # 缩进
        x_start = self.l_margin + (level * 8)
        self.set_x(x_start)
        # 实际宽度
        w = self.w - self.r_margin - x_start
        self.multi_cell(w, 6.5, clean_text)
        self.ln(0.5)

    def add_h3(self, text):
        """三级标题"""
        self.set_font('Hei', '', 12)
        self.ln(2)
        self.multi_cell(0, 7, text)
        self.ln(1)

    def add_h4(self, text):
        """四级标题"""
        self.set_font('Hei', '', 11)
        self.ln(1.5)
        self.multi_cell(0, 6.5, text)
        self.ln(0.5)

    def add_para(self, text, indent=True, font='Song', size=11):
        """正文段落"""
        self.set_font(font, '', size)
        self.set_text_color(0, 0, 0)
        # 处理粗体 **xxx**
        # fpdf2 不支持 inline 格式，需要逐段处理
        # 简化处理：直接 multi_cell
        if indent:
            # 首行缩进 2 个字符（≈ 11pt × 2 = 22pt ≈ 7.5mm）
            self.set_x(self.l_margin + 7.5)
        self.multi_cell(self.w - self.l_margin - self.r_margin - 7.5 if indent
                        else self.w - self.l_margin - self.r_margin,
                        self.line_height, text)
        self.ln(1.5)

    def add_code(self, code_text):
        """代码块（用宋体 + 灰色背景）"""
        self.set_font('Song', '', 8.5)
        self.set_text_color(40, 40, 40)
        self.set_fill_color(245, 245, 245)
        # 简化：每行单独输出
        for line in code_text.split('\n'):
            self.set_x(self.l_margin + 5)
            self.cell(self.w - self.l_margin - self.r_margin - 5,
                      4, line if line else ' ', fill=True, new_x='LMARGIN',
                      new_y='NEXT')
        self.ln(2)
        self.set_text_color(0, 0, 0)

    def add_table(self, header, rows):
        """表格（简化版）"""
        col_w = (self.w - self.l_margin - self.r_margin) / len(header)
        col_w = min(col_w, 35)  # 最大列宽

        # 表头
        self.set_font('Hei', '', 10)
        self.set_fill_color(220, 230, 240)
        for h in header:
            # 简单 wrap
            self.cell(col_w, 8, str(h), border=1, align='C', fill=True)
        self.ln()

        # 数据行
        self.set_font('Song', '', 9.5)
        for row in rows:
            # 行高自适应
            max_lines = 1
            for val in row:
                if not val:
                    val = ''
                lines = len(str(val)) // 8 + 1
                max_lines = max(max_lines, lines)
            row_h = 6 * max_lines
            for val in row:
                self.cell(col_w, row_h, str(val) if val else '',
                          border=1, align='C')
            self.ln()
        self.ln(3)

    def add_image_with_caption(self, img_path, caption):
        """插入图片 + 图注"""
        if not os.path.exists(img_path):
            return
        # 计算图片宽度（A4 内宽 160mm 左右）
        img_w = 130
        try:
            # 计算居中 x
            x = (self.w - img_w) / 2
            self.image(img_path, x=x, w=img_w)
        except Exception as e:
            self.set_font('Song', '', 10)
            self.multi_cell(0, 6, f'[图片插入失败: {e}]', align='C')
        # 图注
        self.set_font('Hei', '', 10)
        self.multi_cell(0, 5.5, caption, align='C')
        self.ln(4)


# ============== 解析 Markdown ==============
def parse_blocks(md_text):
    """解析 Markdown 为块列表"""
    blocks = []
    lines = md_text.split('\n')
    i = 0
    in_code = False
    code_lines = []
    code_lang = ''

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
            blocks.append(('h', len(m.group(1)), m.group(2).strip()))
            i += 1
            continue

        # 水平线
        if line.strip() == '---':
            blocks.append(('hr',))
            i += 1
            continue

        # 表格
        if '|' in line and i + 1 < len(lines) and re.match(r'^\s*\|[\s\-:|]+\|',
                                                            lines[i + 1]):
            table_lines = [line]
            i += 1
            while i < len(lines) and '|' in lines[i]:
                table_lines.append(lines[i])
                i += 1
            header = [c.strip() for c in table_lines[0].split('|')[1:-1]]
            rows = []
            for tl in table_lines[2:]:
                row = [c.strip() for c in tl.split('|')[1:-1]]
                rows.append(row)
            blocks.append(('table', header, rows))
            continue

        # 列表
        m = re.match(r'^(\s*)[-*]\s+(.*)$', line)
        if m:
            indent_spaces = len(m.group(1))
            level = 0 if indent_spaces == 0 else 1
            blocks.append(('list', m.group(2).strip(), level))
            i += 1
            continue

        # 空行
        if not line.strip():
            i += 1
            continue

        # 段落
        para_lines = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and \
              not re.match(r'^(#{1,6}\s+|```|\s*[-*]\s+|\s*\d+\.\s+|\s*\|)', lines[i]) and \
              lines[i].strip() != '---':
            para_lines.append(lines[i])
            i += 1
        # 合并段落
        text = ' '.join(para_lines)
        # 处理粗体
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        # 处理行内代码
        text = re.sub(r'`([^`]+)`', r'\1', text)
        blocks.append(('p', text))

    return blocks


# ============== 主流程 ==============
def convert():
    print(f'[INFO] 读取: {MD_FILE}')
    with open(MD_FILE, 'r', encoding='utf-8') as f:
        md_text = f.read()

    blocks = parse_blocks(md_text)
    print(f'[INFO] 共 {len(blocks)} 个块')

    pdf = ThesisPDF()
    pdf.add_page()

    fig_counter = 0
    in_intro = False
    inserted_figs = set()

    # 本版论文无图片，禁用图插入
    fig_files = {}
    inserted_figs = set()

    def insert_fig(num):
        pass

    section_figs = {}  # 本版论文无图，禁用

    for block in blocks:
        btype = block[0]

        if btype == 'h':
            level = block[1]
            text = block[2]

            # 论文主标题
            if level == 1 and not in_intro and '基于' in text and '研究' in text:
                pdf.add_title(text)
                in_intro = True
                continue

            # "目  录"标题：分页后输出
            if text.strip() == '目  录':
                pdf.add_page()
                pdf.add_h2(text)
                continue

            # "参考文献"标题：分页后输出（不区分级别）
            if text.strip() == '参考文献':
                pdf.add_page()
                pdf.add_h2(text)
                continue

            # "第一章 绪论"等章节标题：分页后输出
            if text.strip().startswith('第') and '章' in text:
                pdf.add_page()
                if level == 1:
                    pdf.add_h1(text)
                else:
                    pdf.add_h2(text)
                continue

            # 普通标题
            if level == 1:
                pdf.add_h1(text)
            elif level == 2:
                pdf.add_h2(text)
            elif level == 3:
                pdf.add_h3(text)
            else:
                pdf.add_h4(text)

        elif btype == 'p':
            text = block[1].strip()
            if not text:
                continue
            # 普通段落
            pdf.add_para(text, indent=True)

        elif btype == 'table':
            pdf.add_table(block[1], block[2])

        elif btype == 'code':
            pdf.add_code(block[1])

        elif btype == 'list':
            text = block[1]
            level = block[2] if len(block) > 2 else 0
            # 目录条目用专门样式（一级加粗、二级正常）
            pdf.add_toc_item(text, level=level)

    # 保存
    print(f'[INFO] 保存 PDF: {PDF_FILE}')
    pdf.output(PDF_FILE)
    size = os.path.getsize(PDF_FILE)
    print(f'[OK] 完成！文件大小: {size/1024:.1f} KB')


if __name__ == '__main__':
    convert()
