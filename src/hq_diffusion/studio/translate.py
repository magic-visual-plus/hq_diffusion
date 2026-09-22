"""Offline glossary plus optional local Marian Chinese-to-English translation."""

import re
from pathlib import Path

GLOSSARY = {
    "划伤": "scratch",
    "划痕": "scratch",
    "刮伤": "scratch",
    "裂纹": "crack",
    "裂缝": "crack",
    "气孔": "pore",
    "针孔": "pinhole",
    "孔洞": "hole",
    "凹坑": "pit",
    "凹陷": "dent",
    "毛刺": "burr",
    "锈蚀": "rust",
    "生锈": "rust",
    "腐蚀": "corrosion",
    "加工异常": "machining anomaly",
    "污渍": "stain",
    "油污": "oil stain",
    "夹杂": "inclusion",
    "缺口": "notch",
    "剥落": "surface peeling",
    "磨损": "wear",
    "焊接缺陷": "welding defect",
}


def build_prompt(english):
    return (
        f"One single {english.strip()} defect at the center of the selected area, "
        "realistic industrial surface inspection photograph, "
        "matching the surrounding material, texture and lighting, localized damage"
    )


class DefectTranslator:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.loaded_path = None

    def translate(self, name, model_dir, allow_download, progress):
        name = name.strip()
        if not name or len(name) > 200:
            raise ValueError("请输入 1–200 个字符的缺陷名称。")
        if name in GLOSSARY:
            english, source = GLOSSARY[name], "本地缺陷词典"
        elif not re.search(r"[\u3400-\u9fff]", name):
            english, source = name, "直接使用输入的名称"
        else:
            model_dir = Path(model_dir).expanduser().resolve()
            if self.loaded_path != str(model_dir):
                from transformers import MarianMTModel, MarianTokenizer

                if (model_dir / "config.json").is_file():
                    progress("正在加载本地中英翻译模型…", 10)
                    source_path, local_only = str(model_dir), True
                else:
                    if not allow_download:
                        raise ValueError(
                            "这个名称不在内置词典中。请允许首次下载翻译模型，或直接输入英文。"
                        )
                    if model_dir.exists() and any(model_dir.iterdir()):
                        raise ValueError("翻译模型目录不完整，请选择完整模型目录或一个空目录。")
                    progress("首次使用：正在下载中英翻译模型（只下载模型，不上传文本）…", 5)
                    source_path, local_only = "Helsinki-NLP/opus-mt-zh-en", False
                tokenizer = MarianTokenizer.from_pretrained(
                    source_path, local_files_only=local_only
                )
                model = MarianMTModel.from_pretrained(source_path, local_files_only=local_only)
                model.eval().requires_grad_(False)
                if not local_only:
                    model_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(model_dir, safe_serialization=True)
                    tokenizer.save_pretrained(model_dir)
                self.model, self.tokenizer, self.loaded_path = model, tokenizer, str(model_dir)
            import torch

            progress("正在本机翻译缺陷名称…", 65)
            tokens = self.tokenizer(name, return_tensors="pt", truncation=True, max_length=128)
            with torch.inference_mode():
                ids = self.model.generate(**tokens, max_new_tokens=96, num_beams=4)
            english = self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()
            if not english or re.search(r"[\u3400-\u9fff]", english):
                raise ValueError("未得到有效英文翻译，请修改描述或直接填写英文提示词。")
            source = "本地中英翻译模型"
        return {"name": name, "english": english, "prompt": build_prompt(english), "source": source}
