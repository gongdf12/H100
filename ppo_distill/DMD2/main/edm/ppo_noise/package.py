#!/usr/bin/env python3
"""
Python包依赖检查与安装脚本
用法: python3 check_and_install.py
"""

import subprocess
import sys
import pkg_resources
from typing import List, Tuple

# 定义需要检查/安装的包列表
# 格式: (包名, 安装指令或版本号)
PACKAGES = [
    ("anyio", "anyio"),
    ("open_clip_torch", "open_clip_torch"),
    ("image-reward", "image-reward"),
    ("diffusers", "diffusers"),
    ("peft", "peft"),
    ("wandb", "wandb"),
    ("lmdb", "lmdb"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate==0.23.0"),
    ("datasets", "datasets"),
    ("evaluate", "evaluate"),
    ("scipy", "scipy"),
    ("opencv-python", "opencv-python"),
    ("matplotlib", "matplotlib"),
    ("imageio", "imageio"),
    ("piq", "piq==0.7.0"),
    ("safetensors", "safetensors"),
    ("gradio", "gradio"),
    ("huggingface-hub", "huggingface-hub==0.22.0"),
    ("clean-fid", "clean-fid"),
]

def is_package_installed(package_name: str) -> bool:
    """检查指定的包是否已安装"""
    try:
        # 使用pkg_resources检查包是否存在
        dist = pkg_resources.get_distribution(package_name)
        print(f"✅ 已安装: {dist.key} ({dist.version})")
        return True
    except pkg_resources.DistributionNotFound:
        print(f"❌ 未安装: {package_name}")
        return False
    except Exception as e:
        # 处理其他可能异常，例如版本解析问题
        print(f"⚠️  检查 {package_name} 时出现意外: {e}")
        return False

def install_package(install_spec: str) -> bool:
    """使用pip安装包"""
    try:
        print(f"正在安装: {install_spec}")
        # 使用subprocess运行pip install命令
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", install_spec],
            check=True,
            capture_output=True,
            text=True
        )
        print(f"  成功安装: {install_spec}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  安装失败 {install_spec}:")
        if e.stderr:
            print(f"  错误信息: {e.stderr[:500]}")  # 只显示前500个字符
        return False
    except Exception as e:
        print(f"  安装过程中出现意外错误 {install_spec}: {e}")
        return False

def main():
    print("=" * 60)
    print("开始检查Python包依赖")
    print("=" * 60)
    
    # 首先检查pip是否可用
    try:
        subprocess.run([sys.executable, "-m", "pip", "--version"], 
                      check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("错误: 无法找到pip，请确保pip已安装并可用")
        return
    
    # 分离已安装和未安装的包
    installed = []
    to_install = []
    
    for package_name, install_spec in PACKAGES:
        # 从安装规范中提取基础包名（用于检查）
        # 例如 "torch==2.0.1" -> "torch"
        base_name = package_name
        
        if is_package_installed(base_name):
            installed.append((base_name, install_spec))
        else:
            to_install.append((base_name, install_spec))
    
    print(f"\n📊 检查完成: 已安装 {len(installed)} 个，待安装 {len(to_install)} 个")
    
    if not to_install:
        print("🎉 所有依赖包已安装!")
        return
    
    print(f"\n准备安装 {len(to_install)} 个包:")
    for _, install_spec in to_install:
        print(f"  - {install_spec}")
    
    # 询问用户是否继续
    response = input("\n是否继续安装? (y/n): ").strip().lower()
    if response not in ('y', 'yes', '是'):
        print("安装已取消")
        return
    
    # 安装缺失的包
    print("\n" + "=" * 60)
    print("开始安装缺失的包")
    print("=" * 60)
    
    success_count = 0
    fail_count = 0
    failed_packages = []
    
    for package_name, install_spec in to_install:
        if install_package(install_spec):
            success_count += 1
        else:
            fail_count += 1
            failed_packages.append((package_name, install_spec))
    
    # 输出安装结果摘要
    print("\n" + "=" * 60)
    print("安装结果摘要")
    print("=" * 60)
    print(f"✅ 成功安装: {success_count} 个")
    print(f"❌ 安装失败: {fail_count} 个")
    
    if failed_packages:
        print("\n安装失败的包:")
        for package_name, install_spec in failed_packages:
            print(f"  - {package_name} ({install_spec})")
        
        print("\n💡 建议:")
        print("1. 检查网络连接")
        print("2. 尝试手动安装: pip install <包名>")
        print("3. 某些包可能需要系统依赖库")
        print("4. 对于Git仓库，确保git已安装并可访问GitHub")
    
    # 最终验证
    if fail_count == 0:
        print("\n🎉 所有包已成功安装!")
    else:
        print(f"\n⚠️  有 {fail_count} 个包安装失败，可能需要手动处理")

if __name__ == "__main__":
    main()