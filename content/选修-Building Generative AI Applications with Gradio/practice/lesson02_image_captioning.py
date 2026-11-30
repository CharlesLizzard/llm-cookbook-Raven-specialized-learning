"""第 2 课实战：图片总结应用（Image Captioning App）— Gradio 5 + 阿里云百炼 Qwen-VL 版"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import gradio as gr
import requests
from dotenv import find_dotenv, load_dotenv
from openai import OpenAI
from PIL import Image

# 1. 加载项目根目录 .env 配置（优先沿当前文件向上查找，兼容从任意工作目录启动）
def _load_project_env() -> None:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / ".env"
        if candidate.is_file():
            load_dotenv(candidate, override=True)
            return
    load_dotenv(find_dotenv(), override=True)


_load_project_env()

API_KEY = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen3-vl-plus")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)


def pil_to_base64_data_url(pil_image: Image.Image) -> str:
    """将 PIL 图片编码为 OpenAI Vision 兼容的 data URL。"""
    buf = io.BytesIO()
    pil_image.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def load_image_from_url(image_url: str) -> Image.Image:
    """从网络 URL 下载图片并转为 PIL.Image。"""
    resp = requests.get(image_url, timeout=15)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content))


def caption_with_vlm(image_url_or_data: str, prompt: str) -> str:
    """调用百炼多模态模型生成图片描述。"""
    resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url_or_data},
                    },
                ],
            }
        ],
        temperature=0.2,
        max_tokens=512,
    )
    return (resp.choices[0].message.content or "").strip()


def captioner(
    image: Image.Image | None,
    image_url: str,
    prompt: str,
) -> tuple[str, Image.Image | None]:
    """Gradio 回调：支持本地上传图片或输入图片 URL，返回描述文本与预览图。"""
    clean_url = (image_url or "").strip()
    clean_prompt = (prompt or "").strip() or "请用简洁准确的中文描述这张图片的内容，并给出一个10字以内的标题。"

    if image is not None and clean_url:
        return "⚠️ 请只选择一种输入方式：上传图片或填写图片 URL（不要同时输入）。", None

    if image is not None:
        data_url = pil_to_base64_data_url(image)
        result = caption_with_vlm(data_url, clean_prompt)
        return result, image

    if clean_url:
        try:
            preview = load_image_from_url(clean_url)
        except Exception as exc:
            return f"❌ 无法加载该 URL 的图片：{exc}", None
        result = caption_with_vlm(clean_url, clean_prompt)
        return result, preview

    return "请先上传一张图片，或输入有效的图片 URL。", None


def build_demo() -> gr.Interface:
    """构建 Gradio 5 图片总结应用界面。"""
    course_dir = Path(__file__).resolve().parent.parent
    sample_img = course_dir / "images" / "ch06_animal.png"
    examples = [[str(sample_img), "", "请用一句话描述这张图片，并提炼一个简短标题。"]] if sample_img.exists() else None

    return gr.Interface(
        fn=captioner,
        inputs=[
            gr.Image(label="上传图片（Image Upload）", type="pil"),
            gr.Textbox(
                label="或输入图片 URL（Image URL）",
                placeholder="https://example.com/demo.jpg",
            ),
            gr.Textbox(
                label="提示词（Prompt，可选）",
                value="请用简洁准确的中文描述这张图片的内容，并给出一个10字以内的标题。",
                lines=2,
            ),
        ],
        outputs=[
            gr.Textbox(label="图片描述结果（Caption）", lines=5),
            gr.Image(label="当前分析的图片（Preview）", type="pil"),
        ],
        title="🖼️ 第 2 课：图片总结应用（Image Captioning App）",
        description=f"基于 Gradio {gr.__version__} 与阿里云百炼视觉模型 `{VISION_MODEL}` 构建。",
        examples=examples,
        flagging_mode="never",  # Gradio 5 推荐参数（替代旧版 allow_flagging）
    )


if __name__ == "__main__":
    gr.close_all()
    demo = build_demo()
    demo.launch(server_name="127.0.0.1", share=False)
