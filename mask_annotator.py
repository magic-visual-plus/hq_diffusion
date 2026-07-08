#!/usr/bin/env python3
"""
Defect Mask Annotator — 缺陷Mask标注桌面工具
用于工业产品图片的缺陷区域标注，输出 mask_regions.json 供inpainting管线使用。

使用方法:
    python mask_annotator.py
    python mask_annotator.py /path/to/image/folder
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw as PILImageDraw
import json
import os
import sys
from pathlib import Path


# ═══════════════════════════════════════════════════════════════
# DESIGN CONSTANTS
# ═══════════════════════════════════════════════════════════════
CLR = {
    "bg_deep":       "#0B1929",
    "bg_panel":      "#132238",
    "bg_header":     "#0F1D33",
    "bg_card":       "#162841",
    "bg_input":      "#1A3050",
    "bg_hover":      "#1E3A5C",
    "border":        "#1E3A5F",
    "border_light":  "#2A4A6F",
    "text_primary":  "#F1F5F9",
    "text_secondary":"#94A3B8",
    "text_muted":    "#64748B",
    "accent_cyan":   "#38BDF8",
    "accent_red":    "#EF4444",
    "accent_amber":  "#FBBF24",
    "success":       "#22C55E",
    "danger":        "#DC2626",
    "canvas_bg":     "#0A1628",
}

DEFECT_TYPES = {
    "scratch": {
        "name_cn": "划伤",
        "name_en": "Scratch",
        "color": "#38BDF8",
        "tk_color": "#38BDF8",
    },
    "machining_anomaly": {
        "name_cn": "加工异常",
        "name_en": "Machining",
        "color": "#EF4444",
        "tk_color": "#EF4444",
    },
    "dent": {
        "name_cn": "磕碰伤",
        "name_en": "Dent",
        "color": "#F97316",
        "tk_color": "#F97316",
    },
    "foreign_body": {
        "name_cn": "异物",
        "name_en": "ForeignBody",
        "color": "#A855F7",
        "tk_color": "#A855F7",
    },
    "slag_hole": {
        "name_cn": "渣孔",
        "name_en": "SlagHole",
        "color": "#EAB308",
        "tk_color": "#EAB308",
    },
    "burr_flash": {
        "name_cn": "飞边毛刺",
        "name_en": "BurrFlash",
        "color": "#EC4899",
        "tk_color": "#EC4899",
    },
    "dirt": {
        "name_cn": "脏污",
        "name_en": "Dirt",
        "color": "#78716C",
        "tk_color": "#78716C",
    },
    "tool_mark": {
        "name_cn": "刀痕",
        "name_en": "ToolMark",
        "color": "#14B8A6",
        "tk_color": "#14B8A6",
    },
    "chatter": {
        "name_cn": "振刀纹",
        "name_en": "Chatter",
        "color": "#6366F1",
        "tk_color": "#6366F1",
    },
    "black_skin": {
        "name_cn": "黑皮",
        "name_en": "BlackSkin",
        "color": "#57534E",
        "tk_color": "#57534E",
    },
    "burr": {
        "name_cn": "毛刺",
        "name_en": "Burr",
        "color": "#F43F5E",
        "tk_color": "#F43F5E",
    },
    "dot": {
        "name_cn": "点",
        "name_en": "Dot",
        "color": "#8B5CF6",
        "tk_color": "#8B5CF6",
    },
    "fk02_r": {
        "name_cn": "FK02_R",
        "name_en": "FK02_R",
        "color": "#06B6D4",
        "tk_color": "#06B6D4",
    },
    "blowhole": {
        "name_cn": "气孔",
        "name_en": "Blowhole",
        "color": "#84CC16",
        "tk_color": "#84CC16",
    },
    "broken_tool": {
        "name_cn": "断刀",
        "name_en": "BrokenTool",
        "color": "#DC2626",
        "tk_color": "#DC2626",
    },
    "stack_code": {
        "name_cn": "叠码",
        "name_en": "StackCode",
        "color": "#0EA5E9",
        "tk_color": "#0EA5E9",
    },
    "bad_thread": {
        "name_cn": "烂牙",
        "name_en": "BadThread",
        "color": "#D946EF",
        "tk_color": "#D946EF",
    },
    "qr_damage": {
        "name_cn": "二维码破损",
        "name_en": "QRDamage",
        "color": "#64748B",
        "tk_color": "#64748B",
    },
    "char_damage": {
        "name_cn": "字符破损",
        "name_en": "CharDamage",
        "color": "#475569",
        "tk_color": "#475569",
    },
}

# Auto-assigned color palette for user-added defect types
_USER_DEFECT_COLORS = [
    "#FB923C", "#A78BFA", "#34D399", "#FBBF24", "#F472B6",
    "#818CF8", "#FB7185", "#2DD4BF", "#A3E635", "#C084FC",
]

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


# ═══════════════════════════════════════════════════════════════
# SCROLLABLE MASK LIST (Canvas-based)
# ═══════════════════════════════════════════════════════════════
class MaskItemFrame(ttk.Frame):
    """A single mask entry in the mask list."""

    def __init__(self, parent, index, mask_data, on_select, on_delete, **kw):
        super().__init__(parent, style="MaskItem.TFrame", **kw)
        self.index = index
        self.mask_data = mask_data
        self.on_select = on_select
        self.on_delete = on_delete
        self.selected = False
        self._building()

    def _building(self):
        defect = self.mask_data["defect"]
        rx, ry, rw, rh = self.mask_data["region"]
        info = DEFECT_TYPES.get(defect, {})
        color = info.get("color", "#888")
        name = info.get("name_cn", defect)

        # Color strip
        self.color_strip = tk.Frame(self, bg=color, width=4, highlightthickness=0)
        self.color_strip.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 0))

        # Info
        info_frame = ttk.Frame(self, style="MaskItem.TFrame")
        info_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 6), pady=(6, 6))

        self.name_lbl = tk.Label(
            info_frame, text=name, font=("TkDefaultFont", 11, "bold"),
            fg=CLR["text_primary"], bg=CLR["bg_card"], anchor=tk.W
        )
        self.name_lbl.pack(fill=tk.X)

        self.coord_lbl = tk.Label(
            info_frame, text=f"({rx}, {ry})  {rw}\u00d7{rh}", font=("TkFixedFont", 10),
            fg=CLR["text_muted"], bg=CLR["bg_card"], anchor=tk.W
        )
        self.coord_lbl.pack(fill=tk.X)

        # Delete button
        self.del_btn = tk.Label(
            self, text="\u00d7", font=("TkDefaultFont", 15, "bold"),
            fg=CLR["text_muted"], bg=CLR["bg_card"], cursor="hand2",
            padx=8, pady=2
        )
        self.del_btn.pack(side=tk.RIGHT, padx=(0, 4), pady=(6, 6))
        self.del_btn.bind("<Button-1>", lambda e: self.on_delete(self.index))
        self.del_btn.bind("<Enter>", lambda e: self.del_btn.configure(fg=CLR["danger"]))
        self.del_btn.bind("<Leave>", lambda e: self.del_btn.configure(fg=CLR["text_muted"]))

        # Bind click to select
        for w in [self, info_frame, self.name_lbl, self.coord_lbl, self.color_strip]:
            w.bind("<Button-1>", lambda e: self.on_select(self.index))
            w.bind("<Enter>", lambda e: self._hover_enter())
            w.bind("<Leave>", lambda e: self._hover_leave())

        self._apply_style()

    def _apply_style(self):
        bg = CLR["bg_card"]
        if self.selected:
            bg = self._blend(CLR["accent_cyan"], CLR["bg_card"], 0.08)
        elif self._hovered:
            bg = CLR["bg_hover"]
        for w in [self, self.name_lbl, self.coord_lbl, self.color_strip, self.del_btn]:
            try:
                w.configure(bg=bg)
            except tk.TclError:
                pass
        self.configure(style="MaskItem.TFrame")

    _hovered = False

    def _hover_enter(self):
        self._hovered = True
        self._apply_style()

    def _hover_leave(self):
        self._hovered = False
        self._apply_style()

    def set_selected(self, val):
        self.selected = val
        self._apply_style()

    @staticmethod
    def _blend(hex1, hex2, ratio):
        r1, g1, b1 = int(hex1[1:3], 16), int(hex1[3:5], 16), int(hex1[5:7], 16)
        r2, g2, b2 = int(hex2[1:3], 16), int(hex2[3:5], 16), int(hex2[5:7], 16)
        r = int(r1 * ratio + r2 * (1 - ratio))
        g = int(g1 * ratio + g2 * (1 - ratio))
        b = int(b1 * ratio + b2 * (1 - ratio))
        return f"#{r:02x}{g:02x}{b:02x}"


class ScrollableMaskList(ttk.Frame):
    """Scrollable list of MaskItemFrame entries."""

    def __init__(self, parent, **kw):
        super().__init__(parent, style="MaskList.TFrame", **kw)
        self.mask_items = []
        self.on_select_cb = None
        self.on_delete_cb = None

        self.canvas = tk.Canvas(self, bg=CLR["bg_panel"], highlightthickness=0,
                                bd=0, borderwidth=0)
        self.scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, style="MaskList.TFrame")

        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas_window = self.canvas.create_window((0, 0), window=self.inner, anchor=tk.NW,
                                                       tags="inner_window")

        self.canvas.configure(yscrollcommand=self._on_scroll)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)

        self._empty_label = None
        self._show_empty("在当前图片上拖拽绘制 mask\n按 Delete 删除选中")

    def _on_canvas_resize(self, event):
        self.canvas.itemconfig(self.canvas_window, width=event.width)

    def _on_scroll(self, *args):
        self.scrollbar.set(*args)
        self.canvas.yview(*args)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _show_empty(self, msg):
        self._clear_items()
        self._empty_label = tk.Label(
            self.inner, text=msg, font=("TkDefaultFont", 11),
            fg=CLR["text_muted"], bg=CLR["bg_panel"], justify=tk.CENTER
        )
        self._empty_label.pack(expand=True, pady=28)

    def _clear_items(self):
        for item in self.mask_items:
            item.destroy()
        self.mask_items.clear()
        if self._empty_label:
            self._empty_label.destroy()
            self._empty_label = None

    def populate(self, masks, selected_index):
        self._clear_items()
        if not masks:
            self._show_empty("在当前图片上拖拽绘制 mask\n按 Delete 删除选中")
            return

        for i, m in enumerate(masks):
            item = MaskItemFrame(
                self.inner, i, m,
                on_select=self._handle_select,
                on_delete=self._handle_delete,
            )
            if i == selected_index:
                item.set_selected(True)
            item.pack(fill=tk.X, padx=2, pady=1)
            self.mask_items.append(item)

    def _handle_select(self, index):
        for i, item in enumerate(self.mask_items):
            item.set_selected(i == index)
        if self.on_select_cb:
            self.on_select_cb(index)

    def _handle_delete(self, index):
        if self.on_delete_cb:
            self.on_delete_cb(index)

    def set_callbacks(self, on_select, on_delete):
        self.on_select_cb = on_select
        self.on_delete_cb = on_delete


# ═══════════════════════════════════════════════════════════════
# DEFECT TYPE PILL BUTTONS
# ═══════════════════════════════════════════════════════════════
class DefectPill(tk.Frame):
    """A toggle pill button for selecting a defect type."""

    def __init__(self, parent, defect_key, active=False, on_click=None, **kw):
        super().__init__(parent, bg=CLR["bg_card"], cursor="hand2",
                         highlightthickness=2, highlightbackground=CLR["border"],
                         highlightcolor=CLR["border"], **kw)
        self.defect_key = defect_key
        self.active = active
        self.on_click = on_click
        self.info = DEFECT_TYPES.get(defect_key, {})
        self.color = self.info.get("color", "#888")

        self.dot = tk.Frame(self, bg=self.color, width=12, height=12)
        self.dot.pack(side=tk.LEFT, padx=(10, 8), pady=(8, 8))
        self.dot.pack_propagate(False)

        text_frame = tk.Frame(self, bg=CLR["bg_card"])
        text_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=(6, 6))

        self.name_lbl = tk.Label(text_frame, text=self.info.get("name_cn", defect_key),
                                 font=("TkDefaultFont", 11, "bold"),
                                 fg=CLR["text_primary"], bg=CLR["bg_card"], anchor=tk.W)
        self.name_lbl.pack(fill=tk.X)

        self.sub_lbl = tk.Label(text_frame, text=self.info.get("name_en", ""),
                                font=("TkDefaultFont", 9),
                                fg=CLR["text_muted"], bg=CLR["bg_card"], anchor=tk.W)
        self.sub_lbl.pack(fill=tk.X)

        self._apply_state()

        # Bindings
        for w in [self, self.dot, text_frame, self.name_lbl, self.sub_lbl]:
            w.bind("<Button-1>", lambda e: self._click())
            w.bind("<Enter>", lambda e: self._hover(True))
            w.bind("<Leave>", lambda e: self._hover(False))

    def _click(self):
        if self.on_click:
            self.on_click(self.defect_key)

    def _hover(self, entering):
        if not self.active:
            c = CLR["bg_hover"] if entering else CLR["bg_card"]
            b = CLR["border_light"] if entering else CLR["border"]
        else:
            b = self.color
            c = self._blend(self.color, CLR["bg_card"], 0.08) if not entering else self._blend(self.color, CLR["bg_card"], 0.14)
        self._set_colors(c, b)

    def set_active(self, val):
        self.active = val
        self._apply_state()

    def _apply_state(self):
        if self.active:
            b = self.color
            c = self._blend(self.color, CLR["bg_card"], 0.08)
        else:
            b = CLR["border"]
            c = CLR["bg_card"]
        self._set_colors(c, b)

    def _set_colors(self, bg, border):
        self.configure(bg=bg, highlightbackground=border, highlightcolor=border)
        self.dot.configure(bg=self.color)
        for w in [self.name_lbl, self.sub_lbl]:
            try:
                w.configure(bg=bg)
            except tk.TclError:
                pass
        # Walk children frames
        for child in self.winfo_children():
            if isinstance(child, tk.Frame):
                try:
                    child.configure(bg=bg)
                except tk.TclError:
                    pass

    @staticmethod
    def _blend(hex1, hex2, ratio):
        r1, g1, b1 = int(hex1[1:3], 16), int(hex1[3:5], 16), int(hex1[5:7], 16)
        r2, g2, b2 = int(hex2[1:3], 16), int(hex2[3:5], 16), int(hex2[5:7], 16)
        r = int(r1 * ratio + r2 * (1 - ratio))
        g = int(g1 * ratio + g2 * (1 - ratio))
        b = int(b1 * ratio + b2 * (1 - ratio))
        return f"#{r:02x}{g:02x}{b:02x}"


# ═══════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════
class MaskAnnotator:
    """Main application window."""

    def __init__(self, root, initial_folder=None):
        self.root = root
        self.root.title("Defect Mask Annotator — 缺陷Mask标注工具")
        self.root.geometry("1400x850")
        self.root.minsize(1024, 600)
        self.root.configure(bg=CLR["bg_deep"])

        # ── State ──────────────────────────────────────────
        self.folder_path = None
        self.image_files = []          # list of Path
        self.current_index = -1
        self.annotations = {}          # {filename: [{region:[x,y,w,h], defect:str}]}
        self.current_masks = []        # masks for current image
        self.selected_mask_index = -1

        self.original_image = None     # PIL Image (full resolution)
        self.display_image = None      # PIL Image (resized for display)
        self.tk_image = None           # ImageTk.PhotoImage reference
        self.zoom_level = 1.0

        self.active_defect = "scratch"

        # Drawing state
        self.selecting = False
        self.sel_start_x = None
        self.sel_start_y = None
        self.sel_cur_x = None
        self.sel_cur_y = None
        self.select_rect_id = None

        # ── Build UI ───────────────────────────────────────
        self._setup_ttk_theme()
        self._build_menu()
        self._build_toolbar()
        self._build_main()
        self._build_statusbar()
        self._bind_keys()

        # ── Load initial folder ────────────────────────────
        if initial_folder and os.path.isdir(initial_folder):
            self._load_folder(initial_folder)

    # ═══════════════════════════════════════════════════════
    # TTK THEME
    # ═══════════════════════════════════════════════════════
    def _setup_ttk_theme(self):
        self.style = ttk.Style()
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        # Base
        self.style.configure(".", background=CLR["bg_deep"], foreground=CLR["text_primary"],
                             fieldbackground=CLR["bg_input"], borderwidth=0,
                             font=("TkDefaultFont", 10))

        # Frame
        self.style.configure("TFrame", background=CLR["bg_deep"])
        self.style.configure("Panel.TFrame", background=CLR["bg_panel"])
        self.style.configure("Toolbar.TFrame", background=CLR["bg_header"])
        self.style.configure("Card.TFrame", background=CLR["bg_card"])
        self.style.configure("MaskList.TFrame", background=CLR["bg_panel"])
        self.style.configure("MaskItem.TFrame", background=CLR["bg_card"])

        # Label
        self.style.configure("TLabel", background=CLR["bg_deep"], foreground=CLR["text_primary"])
        self.style.configure("Panel.TLabel", background=CLR["bg_panel"], foreground=CLR["text_primary"])
        self.style.configure("Muted.TLabel", background=CLR["bg_deep"], foreground=CLR["text_muted"])
        self.style.configure("Section.TLabel", font=("TkDefaultFont", 9, "bold"),
                             foreground=CLR["text_muted"])

        # Button
        self.style.configure("TButton", background=CLR["bg_input"],
                             foreground=CLR["text_primary"], borderwidth=1,
                             relief="flat", padding=(12, 6))
        self.style.map("TButton",
                       background=[("active", CLR["bg_hover"]), ("disabled", CLR["bg_card"])],
                       foreground=[("disabled", CLR["text_muted"])])

        # Primary button
        self.style.configure("Primary.TButton", background=CLR["accent_cyan"],
                             foreground="#0B1929", font=("TkDefaultFont", 10, "bold"))
        self.style.map("Primary.TButton",
                       background=[("active", "#7DD3FC"), ("disabled", CLR["bg_card"])],
                       foreground=[("disabled", CLR["text_muted"])])

        # Success button
        self.style.configure("Success.TButton", background=CLR["success"],
                             foreground="#FFFFFF", font=("TkDefaultFont", 10, "bold"))
        self.style.map("Success.TButton",
                       background=[("active", "#4ADE80"), ("disabled", "#1A3A2A")],
                       foreground=[("disabled", CLR["text_muted"])])

        # Danger button
        self.style.configure("Danger.TButton", background="transparent",
                             foreground=CLR["danger"])
        self.style.map("Danger.TButton",
                       background=[("active", CLR["danger"])],
                       foreground=[("active", "#FFFFFF"), ("disabled", CLR["text_muted"])])

        # Scrollbar
        self.style.configure("TScrollbar", background=CLR["bg_input"],
                             troughcolor=CLR["bg_deep"], borderwidth=0, arrowsize=14)
        self.style.map("TScrollbar", background=[("active", CLR["bg_hover"])])

        # Separator
        self.style.configure("TSeparator", background=CLR["border"])

    # ═══════════════════════════════════════════════════════
    # MENU
    # ═══════════════════════════════════════════════════════
    def _build_menu(self):
        menubar = tk.Menu(self.root, bg=CLR["bg_header"], fg=CLR["text_primary"],
                          activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                          relief=tk.FLAT, bd=0, font=("TkDefaultFont", 10))

        file_menu = tk.Menu(menubar, tearoff=0, bg=CLR["bg_card"], fg=CLR["text_primary"],
                            activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                            font=("TkDefaultFont", 10))
        file_menu.add_command(label="打开文件夹... (Ctrl+O)", command=self._open_folder, accelerator="Ctrl+O")
        file_menu.add_separator()
        file_menu.add_command(label="保存 mask_regions.json (Ctrl+S)", command=self._save_json, accelerator="Ctrl+S")
        file_menu.add_command(label="导出 JSON 下载...", command=self._export_json)
        file_menu.add_separator()
        file_menu.add_command(label="退出 (Alt+F4)", command=self.root.quit)
        menubar.add_cascade(label="文件", menu=file_menu)

        edit_menu = tk.Menu(menubar, tearoff=0, bg=CLR["bg_card"], fg=CLR["text_primary"],
                            activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                            font=("TkDefaultFont", 10))
        edit_menu.add_command(label="删除选中 Mask (Delete)", command=self._delete_selected,
                              accelerator="Delete")
        edit_menu.add_command(label="清除全部 Mask", command=self._clear_all_masks)
        menubar.add_cascade(label="编辑", menu=edit_menu)

        nav_menu = tk.Menu(menubar, tearoff=0, bg=CLR["bg_card"], fg=CLR["text_primary"],
                           activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                           font=("TkDefaultFont", 10))
        nav_menu.add_command(label="上一张 (←)", command=self._prev_image, accelerator="\u2190")
        nav_menu.add_command(label="下一张 (→)", command=self._next_image, accelerator="\u2192")
        nav_menu.add_separator()
        nav_menu.add_command(label="放大 (+)", command=self._zoom_in)
        nav_menu.add_command(label="缩小 (-)", command=self._zoom_out)
        nav_menu.add_command(label="适应窗口 (0)", command=self._fit_view, accelerator="0")
        menubar.add_cascade(label="导航", menu=nav_menu)

        help_menu = tk.Menu(menubar, tearoff=0, bg=CLR["bg_card"], fg=CLR["text_primary"],
                            activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                            font=("TkDefaultFont", 10))
        help_menu.add_command(label="关于", command=self._show_about)
        menubar.add_cascade(label="帮助", menu=help_menu)

        self.root.config(menu=menubar)

    # ═══════════════════════════════════════════════════════
    # TOOLBAR
    # ═══════════════════════════════════════════════════════
    def _build_toolbar(self):
        bar = ttk.Frame(self.root, style="Toolbar.TFrame")
        bar.pack(fill=tk.X, side=tk.TOP, padx=0, pady=0)
        bar_inner = tk.Frame(bar, bg=CLR["bg_header"])
        bar_inner.pack(fill=tk.X, padx=12, pady=(8, 8))

        # Open folder
        self.btn_open = ttk.Button(bar_inner, text="打开文件夹", command=self._open_folder,
                                   style="Primary.TButton")
        self.btn_open.pack(side=tk.LEFT, padx=(0, 12))

        # Separator
        ttk.Separator(bar_inner, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        # Navigation group
        nav_frame = tk.Frame(bar_inner, bg=CLR["bg_card"], highlightbackground=CLR["border"],
                             highlightthickness=1)
        nav_frame.pack(side=tk.LEFT, padx=6)

        self.btn_prev = tk.Button(nav_frame, text="\u25c0", font=("TkDefaultFont", 10, "bold"),
                                  bg=CLR["bg_card"], fg=CLR["accent_cyan"], bd=0,
                                  activebackground=CLR["bg_hover"], activeforeground="#7DD3FC",
                                  cursor="hand2", relief=tk.FLAT, padx=8, pady=3,
                                  command=self._prev_image, state=tk.DISABLED)
        self.btn_prev.pack(side=tk.LEFT)

        self.lbl_counter = tk.Label(nav_frame, text="— / —", font=("TkFixedFont", 11),
                                    bg=CLR["bg_card"], fg=CLR["text_primary"], padx=10, pady=3)
        self.lbl_counter.pack(side=tk.LEFT)

        self.btn_next = tk.Button(nav_frame, text="\u25b6", font=("TkDefaultFont", 10, "bold"),
                                  bg=CLR["bg_card"], fg=CLR["accent_cyan"], bd=0,
                                  activebackground=CLR["bg_hover"], activeforeground="#7DD3FC",
                                  cursor="hand2", relief=tk.FLAT, padx=8, pady=3,
                                  command=self._next_image, state=tk.DISABLED)
        self.btn_next.pack(side=tk.LEFT)

        # Zoom group
        zoom_frame = tk.Frame(bar_inner, bg=CLR["bg_card"], highlightbackground=CLR["border"],
                              highlightthickness=1)
        zoom_frame.pack(side=tk.LEFT, padx=6)

        self.btn_zoom_out = tk.Button(zoom_frame, text="\u2212", font=("TkDefaultFont", 11),
                                      bg=CLR["bg_card"], fg=CLR["text_secondary"], bd=0,
                                      activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                                      cursor="hand2", relief=tk.FLAT, padx=6, pady=3,
                                      command=self._zoom_out)
        self.btn_zoom_out.pack(side=tk.LEFT)

        self.lbl_zoom = tk.Label(zoom_frame, text="100%", font=("TkFixedFont", 10),
                                 bg=CLR["bg_card"], fg=CLR["text_primary"], padx=6, pady=3)
        self.lbl_zoom.pack(side=tk.LEFT)

        self.btn_zoom_in = tk.Button(zoom_frame, text="+", font=("TkDefaultFont", 11),
                                     bg=CLR["bg_card"], fg=CLR["text_secondary"], bd=0,
                                     activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                                     cursor="hand2", relief=tk.FLAT, padx=6, pady=3,
                                     command=self._zoom_in)
        self.btn_zoom_in.pack(side=tk.LEFT)

        self.btn_fit = tk.Button(zoom_frame, text="\u2290", font=("TkDefaultFont", 10),
                                 bg=CLR["bg_card"], fg=CLR["text_secondary"], bd=0,
                                 activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                                 cursor="hand2", relief=tk.FLAT, padx=6, pady=3,
                                 command=self._fit_view)
        self.btn_fit.pack(side=tk.LEFT)

        # Hint
        self.lbl_hint = tk.Label(bar_inner, text="\u2190 \u2192 切换  |  拖拽框选  |  滚轮缩放  |  1-9 切换类型  |  Del 删除",
                                 font=("TkDefaultFont", 9), bg=CLR["bg_header"], fg=CLR["text_muted"])
        self.lbl_hint.pack(side=tk.RIGHT)

    # ═══════════════════════════════════════════════════════
    # MAIN CONTENT AREA
    # ═══════════════════════════════════════════════════════
    def _build_main(self):
        main_frame = tk.Frame(self.root, bg=CLR["bg_deep"])
        main_frame.pack(fill=tk.BOTH, expand=True, side=tk.TOP)

        # ── LEFT: Canvas area ─────────────────────────────
        canvas_outer = tk.Frame(main_frame, bg=CLR["canvas_bg"])
        canvas_outer.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Scrollbars for canvas
        self.h_scrollbar = tk.Scrollbar(canvas_outer, orient=tk.HORIZONTAL,
                                        bg=CLR["bg_input"], troughcolor=CLR["bg_deep"],
                                        activebackground=CLR["bg_hover"])
        self.v_scrollbar = tk.Scrollbar(canvas_outer, orient=tk.VERTICAL,
                                        bg=CLR["bg_input"], troughcolor=CLR["bg_deep"],
                                        activebackground=CLR["bg_hover"])

        self.canvas = tk.Canvas(canvas_outer, bg=CLR["canvas_bg"],
                                highlightthickness=0, bd=0, cursor="crosshair",
                                xscrollcommand=self.h_scrollbar.set,
                                yscrollcommand=self.v_scrollbar.set)
        self.h_scrollbar.config(command=self.canvas.xview)
        self.v_scrollbar.config(command=self.canvas.yview)

        self.v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Canvas bindings
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        # Empty state
        self._show_canvas_empty()

        # ── RIGHT: Side panel ─────────────────────────────
        self.panel = tk.Frame(main_frame, bg=CLR["bg_panel"], width=320)
        self.panel.pack(side=tk.RIGHT, fill=tk.Y, padx=0, pady=0)
        self.panel.pack_propagate(False)

        self._build_defect_selector()
        self._build_mask_list_panel()
        self._build_info_panel()
        self._build_actions_panel()

    def _show_canvas_empty(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w > 10 and h > 10:
            cx, cy = w // 2, h // 2
            self.canvas.create_oval(cx - 40, cy - 40, cx + 40, cy + 40,
                                    outline=CLR["border_light"], width=2, dash=(6, 4))
            self.canvas.create_text(cx, cy + 65, text="打开文件夹以开始标注",
                                    fill=CLR["text_muted"], font=("TkDefaultFont", 12))

    # ── Defect type selector ──────────────────────────────
    def _build_defect_selector(self):
        self._defect_sec = tk.Frame(self.panel, bg=CLR["bg_panel"])
        self._defect_sec.pack(fill=tk.X, padx=14, pady=(12, 4))

        header = tk.Frame(self._defect_sec, bg=CLR["bg_panel"])
        header.pack(fill=tk.X)

        lbl = tk.Label(header, text="缺陷类型 · 点击选择后拖拽框选", font=("TkDefaultFont", 8, "bold"),
                       fg=CLR["text_muted"], bg=CLR["bg_panel"], anchor=tk.W)
        lbl.pack(side=tk.LEFT, pady=(0, 4))

        btn_add = tk.Label(header, text="+ 添加类型", font=("TkDefaultFont", 9),
                           fg=CLR["accent_cyan"], bg=CLR["bg_panel"], cursor="hand2")
        btn_add.pack(side=tk.RIGHT, pady=(0, 4))
        btn_add.bind("<Button-1>", lambda e: self._add_defect_type_dialog())
        btn_add.bind("<Enter>", lambda e: btn_add.configure(fg="#7DD3FC"))
        btn_add.bind("<Leave>", lambda e: btn_add.configure(fg=CLR["accent_cyan"]))

        # Scrollable pills area
        self._pills_canvas = tk.Canvas(self._defect_sec, bg=CLR["bg_panel"],
                                        highlightthickness=0, bd=0, height=130)
        self._pills_canvas.pack(fill=tk.X, pady=(2, 0))

        self._pills_inner = tk.Frame(self._pills_canvas, bg=CLR["bg_panel"])
        self._pills_canvas_window = self._pills_canvas.create_window((0, 0), window=self._pills_inner, anchor=tk.NW)

        self._pills_inner.bind("<Configure>", lambda e: self._pills_canvas.configure(scrollregion=self._pills_canvas.bbox("all")))
        self._pills_canvas.bind("<Configure>", self._on_pills_canvas_resize)
        self._pills_canvas.bind("<MouseWheel>", lambda e: self._pills_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"))

        self.defect_pills = {}
        self._cols = 3
        self._populate_defect_pills()

        ttk.Separator(self.panel, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=14, pady=(10, 0))

    def _on_defect_click(self, key):
        self.active_defect = key
        for k, pill in self.defect_pills.items():
            pill.set_active(k == key)

    def _on_defect_by_index(self, idx):
        """Select defect type by index (0-based) for keyboard shortcuts."""
        keys = list(DEFECT_TYPES.keys())
        if 0 <= idx < len(keys):
            self._on_defect_click(keys[idx])

    def _on_pills_canvas_resize(self, event):
        self._pills_canvas.itemconfig(self._pills_canvas_window, width=event.width)

    def _populate_defect_pills(self):
        """Rebuild all defect pills in a grid layout."""
        for pill in self.defect_pills.values():
            pill.destroy()
        self.defect_pills.clear()

        keys = list(DEFECT_TYPES.keys())
        for i, key in enumerate(keys):
            info = DEFECT_TYPES[key]
            row, col = divmod(i, self._cols)
            pill = DefectPill(self._pills_inner, key, active=(key == self.active_defect),
                              on_click=self._on_defect_click)
            padx = (0 if col == 0 else 2, 0 if col == self._cols - 1 else 2)
            pill.grid(row=row, column=col, sticky="ew", padx=padx, pady=1)
            self._pills_inner.columnconfigure(col, weight=1, uniform="defect_col")
            self.defect_pills[key] = pill

    def _add_defect_type_dialog(self):
        """Open a dialog to add a custom defect type."""
        dialog = tk.Toplevel(self.root)
        dialog.title("添加缺陷类型")
        dialog.geometry("380x260")
        dialog.configure(bg=CLR["bg_card"])
        dialog.transient(self.root)
        dialog.grab_set()

        # Center on parent
        dialog.update_idletasks()
        px = self.root.winfo_rootx() + (self.root.winfo_width() - 380) // 2
        py = self.root.winfo_rooty() + (self.root.winfo_height() - 260) // 2
        dialog.geometry(f"+{px}+{py}")

        # Title
        tk.Label(dialog, text="添加自定义缺陷类型", font=("TkDefaultFont", 12, "bold"),
                 fg=CLR["text_primary"], bg=CLR["bg_card"]).pack(pady=(14, 10))

        # Chinese name
        row1 = tk.Frame(dialog, bg=CLR["bg_card"])
        row1.pack(fill=tk.X, padx=20, pady=4)
        tk.Label(row1, text="中文名称", font=("TkDefaultFont", 10),
                 fg=CLR["text_secondary"], bg=CLR["bg_card"], width=10, anchor=tk.W).pack(side=tk.LEFT)
        cn_entry = tk.Entry(row1, font=("TkDefaultFont", 11),
                            bg=CLR["bg_input"], fg=CLR["text_primary"],
                            insertbackground=CLR["text_primary"],
                            relief=tk.FLAT, bd=0, highlightthickness=1,
                            highlightbackground=CLR["border"],
                            highlightcolor=CLR["accent_cyan"])
        cn_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=3)
        cn_entry.focus_set()

        # English key
        row2 = tk.Frame(dialog, bg=CLR["bg_card"])
        row2.pack(fill=tk.X, padx=20, pady=4)
        tk.Label(row2, text="英文标识", font=("TkDefaultFont", 10),
                 fg=CLR["text_secondary"], bg=CLR["bg_card"], width=10, anchor=tk.W).pack(side=tk.LEFT)
        en_entry = tk.Entry(row2, font=("TkDefaultFont", 11),
                            bg=CLR["bg_input"], fg=CLR["text_primary"],
                            insertbackground=CLR["text_primary"],
                            relief=tk.FLAT, bd=0, highlightthickness=1,
                            highlightbackground=CLR["border"],
                            highlightcolor=CLR["accent_cyan"])
        en_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=3)
        en_entry.insert(0, "custom_defect")

        # Auto-fill English key when Chinese name changes
        def _on_cn_change(*args):
            if cn_entry.get() and en_entry.get() in ("", "custom_defect"):
                en_entry.delete(0, tk.END)
                en_entry.insert(0, cn_entry.get())
        cn_entry.bind("<KeyRelease>", _on_cn_change)

        # Buttons
        btn_frame = tk.Frame(dialog, bg=CLR["bg_card"])
        btn_frame.pack(fill=tk.X, padx=20, pady=(14, 10))

        def _do_add():
            name_cn = cn_entry.get().strip()
            name_en = en_entry.get().strip()
            if not name_cn:
                messagebox.showwarning("输入不完整", "请输入中文名称", parent=dialog)
                return
            if not name_en:
                name_en = name_cn

            # Generate a safe key
            import re
            key = re.sub(r'[^a-zA-Z0-9_]', '_', name_en).lower()
            if not key or key[0].isdigit():
                key = "defect_" + key
            # Avoid duplicate keys
            orig_key = key
            idx = 1
            while key in DEFECT_TYPES:
                key = f"{orig_key}_{idx}"
                idx += 1

            # Pick next available color
            used_colors = {info["color"] for info in DEFECT_TYPES.values()}
            color = next((c for c in _USER_DEFECT_COLORS if c not in used_colors), "#94A3B8")

            DEFECT_TYPES[key] = {
                "name_cn": name_cn,
                "name_en": name_en,
                "color": color,
                "tk_color": color,
            }
            self._populate_defect_pills()
            # Auto-select the new type
            self.active_defect = key
            for k, pill in self.defect_pills.items():
                pill.set_active(k == key)
            dialog.destroy()

        cancel_btn = tk.Button(btn_frame, text="取消", font=("TkDefaultFont", 10),
                               bg=CLR["bg_input"], fg=CLR["text_secondary"], bd=0,
                               activebackground=CLR["bg_hover"], activeforeground=CLR["text_primary"],
                               cursor="hand2", relief=tk.FLAT, padx=16, pady=4,
                               command=dialog.destroy)
        cancel_btn.pack(side=tk.RIGHT, padx=(8, 0))

        add_btn = tk.Button(btn_frame, text="添加", font=("TkDefaultFont", 10, "bold"),
                            bg=CLR["accent_cyan"], fg="#0B1929", bd=0,
                            activebackground="#7DD3FC", activeforeground="#0B1929",
                            cursor="hand2", relief=tk.FLAT, padx=20, pady=4,
                            command=_do_add)
        add_btn.pack(side=tk.RIGHT)

        dialog.bind("<Return>", lambda e: _do_add())
        dialog.bind("<Escape>", lambda e: dialog.destroy())

    # ── Mask list ─────────────────────────────────────────
    def _build_mask_list_panel(self):
        sec = tk.Frame(self.panel, bg=CLR["bg_panel"])
        sec.pack(fill=tk.BOTH, expand=True, padx=14, pady=(8, 4))

        header = tk.Frame(sec, bg=CLR["bg_panel"])
        header.pack(fill=tk.X)

        self.lbl_mask_count = tk.Label(header, text="Masks · 0", font=("TkDefaultFont", 8, "bold"),
                                       fg=CLR["text_muted"], bg=CLR["bg_panel"], anchor=tk.W)
        self.lbl_mask_count.pack(side=tk.LEFT)

        btn_clear = tk.Label(header, text="清除全部", font=("TkDefaultFont", 9),
                             fg=CLR["text_muted"], bg=CLR["bg_panel"], cursor="hand2")
        btn_clear.pack(side=tk.RIGHT)
        btn_clear.bind("<Button-1>", lambda e: self._clear_all_masks())
        btn_clear.bind("<Enter>", lambda e: btn_clear.configure(fg=CLR["danger"]))
        btn_clear.bind("<Leave>", lambda e: btn_clear.configure(fg=CLR["text_muted"]))

        self.mask_list = ScrollableMaskList(sec)
        self.mask_list.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.mask_list.set_callbacks(on_select=self._on_mask_select, on_delete=self._on_mask_delete)

        ttk.Separator(self.panel, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=14, pady=4)

    # ── Info panel ────────────────────────────────────────
    def _build_info_panel(self):
        sec = tk.Frame(self.panel, bg=CLR["bg_panel"])
        sec.pack(fill=tk.X, padx=14, pady=(4, 4))

        lbl = tk.Label(sec, text="光标信息", font=("TkDefaultFont", 8, "bold"),
                       fg=CLR["text_muted"], bg=CLR["bg_panel"], anchor=tk.W)
        lbl.pack(fill=tk.X, pady=(0, 6))

        grid = tk.Frame(sec, bg=CLR["bg_panel"])
        grid.pack(fill=tk.X)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        cells = [
            ("坐标", "mouse_xy", "—, —"),
            ("RGB", "mouse_rgb", "—, —, —"),
            ("选框尺寸", "sel_size", "—"),
            ("图片尺寸", "img_size", "—"),
        ]
        self.info_labels = {}
        for idx, (label, key, default) in enumerate(cells):
            row, col = idx // 2, idx % 2
            cell = tk.Frame(grid, bg=CLR["bg_card"], highlightbackground=CLR["border"],
                            highlightthickness=1)
            cell.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else 3, 0 if col == 0 else 0), pady=(0, 3))

            tk.Label(cell, text=label, font=("TkDefaultFont", 8),
                     fg=CLR["text_muted"], bg=CLR["bg_card"], anchor=tk.W).pack(fill=tk.X, padx=8, pady=(4, 0))

            val = tk.Label(cell, text=default, font=("TkFixedFont", 11),
                           fg=CLR["text_primary"], bg=CLR["bg_card"], anchor=tk.W)
            val.pack(fill=tk.X, padx=8, pady=(0, 4))
            self.info_labels[key] = val

        ttk.Separator(self.panel, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=14, pady=4)

    # ── Actions ───────────────────────────────────────────
    def _build_actions_panel(self):
        sec = tk.Frame(self.panel, bg=CLR["bg_panel"])
        sec.pack(fill=tk.X, padx=14, pady=(6, 12))

        self.btn_save = ttk.Button(sec, text="保存 mask_regions.json",
                                   command=self._save_json, style="Success.TButton")
        self.btn_save.pack(fill=tk.X, pady=(0, 6))

        self.btn_export = ttk.Button(sec, text="导出 JSON 下载...", command=self._export_json)
        self.btn_export.pack(fill=tk.X, pady=(0, 6))

        self.btn_del = ttk.Button(sec, text="删除选中 Mask (Delete)",
                                  command=self._delete_selected, style="Danger.TButton")
        self.btn_del.pack(fill=tk.X)

    # ═══════════════════════════════════════════════════════
    # STATUSBAR
    # ═══════════════════════════════════════════════════════
    def _build_statusbar(self):
        bar = tk.Frame(self.root, bg=CLR["bg_header"], height=28)
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        bar.pack_propagate(False)

        self.lbl_status = tk.Label(bar, text="就绪 — 请打开文件夹 (Ctrl+O)", font=("TkDefaultFont", 9),
                                   fg=CLR["text_secondary"], bg=CLR["bg_header"], anchor=tk.W, padx=12)
        self.lbl_status.pack(fill=tk.BOTH, expand=True)

        self.lbl_status_right = tk.Label(bar, text="", font=("TkDefaultFont", 9),
                                         fg=CLR["text_muted"], bg=CLR["bg_header"], anchor=tk.E, padx=12)
        self.lbl_status_right.pack(side=tk.RIGHT)

    # ═══════════════════════════════════════════════════════
    # KEY BINDINGS
    # ═══════════════════════════════════════════════════════
    def _bind_keys(self):
        self.root.bind("<Control-o>", lambda e: self._open_folder())
        self.root.bind("<Control-s>", lambda e: self._save_json())
        self.root.bind("<Left>", lambda e: self._prev_image())
        self.root.bind("<Right>", lambda e: self._next_image())
        self.root.bind("<Delete>", lambda e: self._delete_selected())
        self.root.bind("<BackSpace>", lambda e: self._delete_selected())
        self.root.bind("<Escape>", lambda e: self._cancel_selection())
        self.root.bind("<plus>", lambda e: self._zoom_in())
        self.root.bind("<minus>", lambda e: self._zoom_out())
        self.root.bind("<equal>", lambda e: self._zoom_in())
        self.root.bind("<KP_Add>", lambda e: self._zoom_in())
        self.root.bind("<KP_Subtract>", lambda e: self._zoom_out())
        self.root.bind("0", lambda e: self._fit_view())
        # Number keys 1-9 → first 9 defect types
        for i in range(1, 10):
            self.root.bind(str(i), lambda e, idx=i: self._on_defect_by_index(idx - 1))
        self.root.bind("<Control-plus>", lambda e: self._zoom_in())
        self.root.bind("<Control-minus>", lambda e: self._zoom_out())
        self.root.bind("<Control-equal>", lambda e: self._zoom_in())

    # ═══════════════════════════════════════════════════════
    # FOLDER / IMAGE LOADING
    # ═══════════════════════════════════════════════════════

    def _open_folder(self):
        path = filedialog.askdirectory(title="选择图片文件夹")
        if not path:
            return
        self._load_folder(path)

    def _load_folder(self, path):
        self.folder_path = path
        self.annotations = {}

        # Load existing mask_regions.json
        json_path = os.path.join(path, "mask_regions.json")
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for item in data:
                    self.annotations[item["image"]] = item.get("masks", [])
                self._set_status(f"已加载 mask_regions.json ({len(self.annotations)} 张有标注)", "ok")
            except Exception as e:
                self._set_status(f"加载 JSON 失败: {e}", "warn")
        else:
            self._set_status("未找到 mask_regions.json，将创建新文件", "warn")

        # Scan for image files
        self.image_files = []
        for f in sorted(os.listdir(path)):
            if Path(f).suffix.lower() in IMG_EXTENSIONS:
                self.image_files.append(Path(f))

        if not self.image_files:
            self._set_status("文件夹中没有图片文件", "err")
            return

        self._set_status_right(f"共 {len(self.image_files)} 张图片")
        self.current_index = 0
        self._load_current_image()
        self._update_nav()

    def _load_current_image(self):
        if self.current_index < 0 or self.current_index >= len(self.image_files):
            self.original_image = None
            self.display_image = None
            self.tk_image = None
            self.current_masks = []
            self._update_mask_list()
            self._update_canvas_display()
            return

        fname = self.image_files[self.current_index].name
        path = os.path.join(self.folder_path, fname)

        try:
            self.original_image = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("加载错误", f"无法加载图片:\n{path}\n\n{e}")
            return

        # Load masks for this image
        saved = self.annotations.get(fname, [])
        self.current_masks = [{"region": list(m["region"]), "defect": m["defect"]} for m in saved]
        self.selected_mask_index = -1

        self.info_labels["img_size"].configure(text=f"{self.original_image.width} \u00d7 {self.original_image.height}")

        self._fit_view()
        self._update_mask_list()
        self._update_canvas_display()
        self._update_nav()

    # ═══════════════════════════════════════════════════════
    # NAVIGATION
    # ═══════════════════════════════════════════════════════
    def _prev_image(self):
        if self.current_index > 0:
            self._save_current_annotation()
            self.current_index -= 1
            self._load_current_image()

    def _next_image(self):
        if self.current_index < len(self.image_files) - 1:
            self._save_current_annotation()
            self.current_index += 1
            self._load_current_image()

    def _update_nav(self):
        has = len(self.image_files) > 0
        prev_state = tk.NORMAL if (has and self.current_index > 0) else tk.DISABLED
        next_state = tk.NORMAL if (has and self.current_index < len(self.image_files) - 1) else tk.DISABLED
        self.btn_prev.configure(state=prev_state)
        self.btn_next.configure(state=next_state)
        self.lbl_counter.configure(
            text=f"{self.current_index + 1} / {len(self.image_files)}" if has else "— / —"
        )

    def _save_current_annotation(self):
        if self.current_index < 0 or self.current_index >= len(self.image_files):
            return
        fname = self.image_files[self.current_index].name
        if self.current_masks:
            self.annotations[fname] = [
                {"region": list(m["region"]), "defect": m["defect"]}
                for m in self.current_masks
            ]
        else:
            self.annotations.pop(fname, None)
        self._auto_save()

    def _auto_save(self):
        if self.folder_path:
            self._write_json(silent=True)

    # ═══════════════════════════════════════════════════════
    # ZOOM
    # ═══════════════════════════════════════════════════════
    ZOOM_STEPS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

    def _zoom_in(self):
        if not self.original_image:
            return
        cur = self.zoom_level
        for s in self.ZOOM_STEPS:
            if s > cur + 0.005:
                self.zoom_level = s
                break
        else:
            self.zoom_level = min(cur * 1.3, 5.0)
        self._update_canvas_display()

    def _zoom_out(self):
        if not self.original_image:
            return
        cur = self.zoom_level
        for s in reversed(self.ZOOM_STEPS):
            if s < cur - 0.005:
                self.zoom_level = s
                break
        else:
            self.zoom_level = max(cur / 1.3, 0.1)
        self._update_canvas_display()

    def _fit_view(self):
        if not self.original_image:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 50 or ch < 50:
            self.root.update_idletasks()
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
        if cw < 50:
            cw = 800
        if ch < 50:
            ch = 600
        scale_x = (cw - 20) / self.original_image.width
        scale_y = (ch - 20) / self.original_image.height
        self.zoom_level = max(0.1, min(scale_x, scale_y, 1.0))
        self._update_canvas_display()

    # ═══════════════════════════════════════════════════════
    # CANVAS DISPLAY
    # ═══════════════════════════════════════════════════════
    def _update_canvas_display(self):
        self.canvas.delete("all")

        if not self.original_image:
            self._show_canvas_empty()
            return

        img_w = self.original_image.width
        img_h = self.original_image.height
        disp_w = max(1, int(img_w * self.zoom_level))
        disp_h = max(1, int(img_h * self.zoom_level))

        # Resize for display
        if self.zoom_level == 1.0:
            self.display_image = self.original_image.copy()
        else:
            self.display_image = self.original_image.resize((disp_w, disp_h), Image.LANCZOS)

        self.tk_image = ImageTk.PhotoImage(self.display_image)

        # Center the image on canvas
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        ox = max(0, (cw - disp_w) // 2)
        oy = max(0, (ch - disp_h) // 2)

        self.img_on_canvas = self.canvas.create_image(ox, oy, anchor=tk.NW, image=self.tk_image)

        # Configure scrollregion
        scroll_w = max(cw, disp_w + ox * 2)
        scroll_h = max(ch, disp_h + oy * 2)
        self.canvas.configure(scrollregion=(0, 0, scroll_w, scroll_h))

        # Store for coordinate conversion
        self._disp_offset = (ox, oy)
        self._disp_size = (disp_w, disp_h)
        self._orig_size = (img_w, img_h)

        # Redraw masks
        self._draw_all_masks()

        # Update zoom label
        self.lbl_zoom.configure(text=f"{int(self.zoom_level * 100)}%")

    def _canvas_to_orig(self, cx, cy):
        """Convert canvas coordinates to original image coordinates."""
        ox, oy = self._disp_offset
        dw, dh = self._disp_size
        ow, oh = self._orig_size

        ix = (cx - ox) * ow / dw
        iy = (cy - oy) * oh / dh
        return int(round(ix)), int(round(iy))

    def _orig_to_canvas(self, ix, iy):
        """Convert original image coordinates to canvas display coordinates."""
        ox, oy = self._disp_offset
        dw, dh = self._disp_size
        ow, oh = self._orig_size

        cx = ix * dw / ow + ox
        cy = iy * dh / oh + oy
        return cx, cy

    def _draw_all_masks(self):
        for i, m in enumerate(self.current_masks):
            rx, ry, rw, rh = m["region"]
            defect = m["defect"]
            color = DEFECT_TYPES.get(defect, {}).get("color", "#888")
            is_sel = (i == self.selected_mask_index)
            self._draw_mask_rect(rx, ry, rw, rh, color, is_sel)

    def _draw_mask_rect(self, rx, ry, rw, rh, color, selected=False):
        cx1, cy1 = self._orig_to_canvas(rx, ry)
        cx2, cy2 = self._orig_to_canvas(rx + rw, ry + rh)
        w = max(1, cx2 - cx1)
        h = max(1, cy2 - cy1)

        # Fill (semi-transparent — tkinter uses stipple)
        fill_id = self.canvas.create_rectangle(cx1, cy1, cx2, cy2,
                                               fill="", outline="", tags="mask")
        # Outline
        outline_id = self.canvas.create_rectangle(cx1, cy1, cx2, cy2,
                                                  fill="", outline=color,
                                                  width=2 if selected else 1.5,
                                                  tags="mask")

        # Corner handles
        hs = 4 if selected else 2
        corners = [(cx1, cy1), (cx2, cy1), (cx1, cy2), (cx2, cy2)]
        for cxn, cyn in corners:
            self.canvas.create_rectangle(cxn - hs, cyn - hs, cxn + hs, cyn + hs,
                                         fill=color, outline="", tags="mask")

        # Label
        info = DEFECT_TYPES.get(
            next((m["defect"] for m in self.current_masks
                  if m["region"] == [rx, ry, rw, rh]), "scratch"),
            DEFECT_TYPES.get("scratch", {}))
        name = info.get("name_cn", "")
        text = f"{name} {rw}\u00d7{rh}"
        label_y = max(cy1 + 18, 0)
        self.canvas.create_text(cx1 + 6, label_y, text=text, anchor=tk.W,
                                fill=color, font=("TkFixedFont", 9), tags="mask")

    # ═══════════════════════════════════════════════════════
    # CANVAS MOUSE EVENTS
    # ═══════════════════════════════════════════════════════
    def _on_canvas_press(self, event):
        if not self.original_image:
            return
        self.selecting = True
        self.sel_start_x = self.canvas.canvasx(event.x)
        self.sel_start_y = self.canvas.canvasy(event.y)
        self.sel_cur_x = self.sel_start_x
        self.sel_cur_y = self.sel_start_y

        # Deselect mask
        self.selected_mask_index = -1
        self._update_mask_list()

    def _on_canvas_drag(self, event):
        if not self.selecting:
            return
        self.sel_cur_x = self.canvas.canvasx(event.x)
        self.sel_cur_y = self.canvas.canvasy(event.y)

        # Redraw with selection rectangle
        self._update_canvas_display()

        # Draw the active selection rectangle
        rx = min(self.sel_start_x, self.sel_cur_x)
        ry = min(self.sel_start_y, self.sel_cur_y)
        rw = abs(self.sel_cur_x - self.sel_start_x)
        rh = abs(self.sel_cur_y - self.sel_start_y)

        defect_color = DEFECT_TYPES.get(self.active_defect, {}).get("color", "#FBBF24")

        self.select_rect_id = self.canvas.create_rectangle(
            rx, ry, rx + rw, ry + rh,
            fill="", outline=defect_color, width=1.5, dash=(6, 3), tags="selecting"
        )

        # Show size in canvas
        ox_start, oy_start = self._canvas_to_orig(self.sel_start_x, self.sel_start_y)
        ox_cur, oy_cur = self._canvas_to_orig(self.sel_cur_x, self.sel_cur_y)
        ow = abs(ox_cur - ox_start)
        oh = abs(oy_cur - oy_start)
        self.info_labels["sel_size"].configure(text=f"{ow} \u00d7 {oh}")

    def _on_canvas_release(self, event):
        if not self.selecting:
            return
        self.selecting = False

        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)

        ox_start, oy_start = self._canvas_to_orig(self.sel_start_x, self.sel_start_y)
        ox_end, oy_end = self._canvas_to_orig(cx, cy)

        fx = min(ox_start, ox_end)
        fy = min(oy_start, oy_end)
        fw = abs(ox_end - ox_start)
        fh = abs(oy_end - oy_start)

        # Ignore tiny selections
        if fw < 5 and fh < 5:
            self.sel_start_x = self.sel_start_y = self.sel_cur_x = self.sel_cur_y = None
            self.info_labels["sel_size"].configure(text="—")
            self._update_canvas_display()
            return

        # Clamp to image bounds
        ow, oh = self._orig_size
        fx = max(0, fx)
        fy = max(0, fy)
        if fx + fw > ow:
            fw = ow - fx
        if fy + fh > oh:
            fh = oh - fy

        # Add mask
        self.current_masks.append({
            "region": [fx, fy, fw, fh],
            "defect": self.active_defect,
        })
        self.selected_mask_index = len(self.current_masks) - 1

        self._save_current_annotation()
        self._update_mask_list()
        self._update_canvas_display()

        self.sel_start_x = self.sel_start_y = self.sel_cur_x = self.sel_cur_y = None
        self.info_labels["sel_size"].configure(text="—")

    def _on_canvas_motion(self, event):
        if not self.original_image:
            return

        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        ox, oy = self._canvas_to_orig(cx, cy)
        ow, oh = self._orig_size

        if 0 <= ox < ow and 0 <= oy < oh:
            self.info_labels["mouse_xy"].configure(text=f"{ox}, {oy}")
            # Get pixel color
            try:
                pixel = self.original_image.getpixel((ox, oy))
                self.info_labels["mouse_rgb"].configure(text=f"{pixel[0]}, {pixel[1]}, {pixel[2]}")
            except (IndexError, TypeError):
                self.info_labels["mouse_rgb"].configure(text="—, —, —")
        else:
            self.info_labels["mouse_xy"].configure(text="—, —")

    def _on_canvas_wheel(self, event):
        if not self.original_image:
            return
        # Ctrl+wheel = zoom, otherwise scroll vertically
        if event.state & 0x4:  # Ctrl key
            if event.delta > 0:
                self._zoom_in()
            else:
                self._zoom_out()
        else:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_canvas_configure(self, event):
        if self.original_image:
            self._update_canvas_display()

    def _cancel_selection(self):
        if self.selecting:
            self.selecting = False
            self.sel_start_x = self.sel_start_y = self.sel_cur_x = self.sel_cur_y = None
            self.info_labels["sel_size"].configure(text="—")
            self._update_canvas_display()
        else:
            self.selected_mask_index = -1
            self._update_mask_list()
            self._update_canvas_display()

    # ═══════════════════════════════════════════════════════
    # MASK MANAGEMENT
    # ═══════════════════════════════════════════════════════
    def _on_mask_select(self, index):
        self.selected_mask_index = index
        self._update_canvas_display()
        self._update_mask_list()

    def _on_mask_delete(self, index):
        if 0 <= index < len(self.current_masks):
            del self.current_masks[index]
            if self.selected_mask_index >= len(self.current_masks):
                self.selected_mask_index = len(self.current_masks) - 1
            self._save_current_annotation()
            self._update_mask_list()
            self._update_canvas_display()

    def _delete_selected(self):
        if self.selected_mask_index >= 0 and self.selected_mask_index < len(self.current_masks):
            self._on_mask_delete(self.selected_mask_index)

    def _clear_all_masks(self):
        if not self.current_masks:
            return
        if messagebox.askyesno("确认", f"确定要清除当前图片的全部 {len(self.current_masks)} 个mask吗？"):
            self.current_masks.clear()
            self.selected_mask_index = -1
            self._save_current_annotation()
            self._update_mask_list()
            self._update_canvas_display()

    def _update_mask_list(self):
        self.mask_list.populate(self.current_masks, self.selected_mask_index)
        self.lbl_mask_count.configure(text=f"Masks \u00b7 {len(self.current_masks)}")

        del_state = tk.NORMAL if self.selected_mask_index >= 0 else tk.DISABLED
        self.btn_del.configure(state=del_state)

    # ═══════════════════════════════════════════════════════
    # SAVE / EXPORT
    # ═══════════════════════════════════════════════════════
    def _save_json(self):
        self._save_current_annotation()
        self._write_json()

    def _write_json(self, silent=False):
        if not self.folder_path:
            return

        data = []
        for image_name, masks in self.annotations.items():
            if masks:
                data.append({"image": image_name, "masks": masks})

        data.sort(key=lambda x: x["image"])

        json_path = os.path.join(self.folder_path, "mask_regions.json")
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            total_masks = sum(len(d["masks"]) for d in data)
            msg = f"mask_regions.json 已保存 ({len(data)} 张图片, {total_masks} 个mask)"
            if not silent:
                self._set_status(msg, "ok")
            self._set_status_right(os.path.basename(self.folder_path))
        except Exception as e:
            msg = f"保存失败: {e}"
            if not silent:
                self._set_status(msg, "err")

    def _export_json(self):
        self._save_current_annotation()

        data = []
        for image_name, masks in self.annotations.items():
            if masks:
                data.append({"image": image_name, "masks": masks})
        data.sort(key=lambda x: x["image"])

        out_path = filedialog.asksaveasfilename(
            title="导出 mask_regions.json",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialfile="mask_regions.json"
        )
        if not out_path:
            return

        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            total_masks = sum(len(d["masks"]) for d in data)
            self._set_status(f"已导出到 {out_path} ({len(data)} 张图片, {total_masks} 个mask)", "ok")
        except Exception as e:
            self._set_status(f"导出失败: {e}", "err")

    # ═══════════════════════════════════════════════════════
    # STATUS / MISC
    # ═══════════════════════════════════════════════════════
    def _set_status(self, msg, level="info"):
        colors = {"ok": CLR["success"], "warn": CLR["accent_amber"], "err": CLR["danger"],
                  "info": CLR["text_secondary"]}
        self.lbl_status.configure(text=msg, fg=colors.get(level, CLR["text_secondary"]))

    def _set_status_right(self, msg):
        self.lbl_status_right.configure(text=msg)

    def _show_about(self):
        messagebox.showinfo(
            "关于 Defect Mask Annotator",
            "缺陷Mask标注工具 v1.0\n\n"
            "用于工业产品图片的缺陷区域标注。\n"
            "输出 mask_regions.json 供 Stable Diffusion Inpainting 管线使用。\n\n"
            "键盘快捷键:\n"
            "  ← →     切换图片\n"
            "  1 - 9    切换缺陷类型（前9种）\n"
            "  Delete   删除选中的Mask\n"
            "  Esc      取消选择 / 取消绘制\n"
            "  Ctrl+S   保存\n"
            "  Ctrl+O   打开文件夹\n"
            "  +/-      缩放\n"
            "  0        适应窗口\n"
            "  滚轮     垂直滚动\n"
            "  Ctrl+滚轮 缩放\n"
            "  点击【+ 添加类型】自定义缺陷"
        )


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════
def main():
    root = tk.Tk()

    # Set icon if available
    try:
        # Try to set a reasonable default icon
        root.iconbitmap(default="")
    except Exception:
        pass

    initial_folder = sys.argv[1] if len(sys.argv) > 1 else None

    app = MaskAnnotator(root, initial_folder=initial_folder)
    root.mainloop()


if __name__ == "__main__":
    main()
