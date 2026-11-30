#!/usr/bin/env python
# encoding: utf-8
"""
llm-cookbook 学习环境一键验证脚本
检查项：
1. Python 版本与 .venv 虚拟环境路径
2. 核心依赖包导入
3. 阿里云百炼（通义千问）对话 + Embedding 接口连通性
4. DeepSeek 官方对话接口连通性
5. 必修二 utils_zh.py 冒烟测试
"""

import os
import sys
import importlib
from pathlib import Path
from dotenv import load_dotenv, find_dotenv


def mask_key(key: str | None) -> str:
    if not key:
        return "<未配置>"
    if len(key) <= 10:
        return "****"
    return f"{key[:6]}****{key[-4:]}"


def check_python():
    print("=== 1. Python 环境检查 ===")
    print(f"Python 版本: {sys.version.split()[0]}")
    print(f"当前解释器: {sys.executable}")
    ok = sys.version_info[:2] == (3, 12) and ".venv" in sys.executable
    print(f"状态: {'[PASS]' if ok else '[WARN] 建议通过 .venv (Python 3.12) 运行'}\n")
    return ok


def check_packages():
    print("=== 2. 核心依赖包检查 ===")
    packages = [
        "openai",
        "dotenv",
        "langchain",
        "langchain_openai",
        "langchain_community",
        "chromadb",
        "llama_index",
        "gradio",
        "pypdf",
        "notebook",
        "ipykernel",
    ]
    all_ok = True
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg} ({ver})")
        except Exception as exc:
            all_ok = False
            print(f"  [FAIL] {pkg}: {exc}")
    print()
    return all_ok


def check_qwen_chat():
    from openai import OpenAI

    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
    model = os.getenv("DEFAULT_MODEL", "qwen-plus")
    print("=== 3. 阿里云百炼（Qwen）对话接口测试 ===")
    print(f"Base URL: {base_url} | Model: {model} | Key: {mask_key(api_key)}")
    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "请仅回复：OK"}],
            temperature=0,
            max_tokens=16,
        )
        content = resp.choices[0].message.content.strip()
        print(f"  [PASS] 回复: {content}\n")
        return True
    except Exception as exc:
        print(f"  [FAIL] {exc}\n")
        return False


def check_qwen_embedding():
    from openai import OpenAI

    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
    emb_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
    print("=== 4. 阿里云百炼（Qwen）向量 Embedding 接口测试 ===")
    print(f"Base URL: {base_url} | Model: {emb_model}")
    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.embeddings.create(model=emb_model, input="吴恩达大模型应用开发课程")
        dim = len(resp.data[0].embedding)
        print(f"  [PASS] 向量维度: {dim}\n")
        return True
    except Exception as exc:
        print(f"  [FAIL] {exc}\n")
        return False


def check_deepseek_chat():
    from openai import OpenAI

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    print("=== 5. DeepSeek 官方对话接口测试 ===")
    print(f"Base URL: {base_url} | Model: {model} | Key: {mask_key(api_key)}")
    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "请仅回复：OK"}],
            temperature=0,
            max_tokens=16,
        )
        content = resp.choices[0].message.content.strip()
        print(f"  [PASS] 回复: {content}\n")
        return True
    except Exception as exc:
        print(f"  [FAIL] {exc}\n")
        return False


def check_utils_zh():
    print("=== 6. 必修二 utils_zh.py 冒烟测试 ===")
    course2_dir = Path(__file__).resolve().parent / "content" / "必修二-Building Systems with the ChatGPT API"
    orig_cwd = os.getcwd()
    try:
        os.chdir(course2_dir)
        sys.path.insert(0, str(course2_dir))
        import utils_zh

        reply = utils_zh.get_completion_from_messages(
            [{"role": "user", "content": "请仅回复：UTILS_OK"}],
            max_tokens=16,
        )
        print(f"  [PASS] utils_zh 回复: {reply.strip()}\n")
        return True
    except Exception as exc:
        print(f"  [FAIL] {exc}\n")
        return False
    finally:
        os.chdir(orig_cwd)


def main():
    env_path = find_dotenv()
    load_dotenv(env_path, override=True)
    print(f"加载环境变量文件: {env_path}\n")

    results = {
        "python_venv": check_python(),
        "packages": check_packages(),
        "qwen_chat": check_qwen_chat(),
        "qwen_embedding": check_qwen_embedding(),
        "deepseek_chat": check_deepseek_chat(),
        "utils_zh": check_utils_zh(),
    }

    print("=== 总结 ===")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
