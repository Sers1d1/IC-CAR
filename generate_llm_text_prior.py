"""
离线生成 LLM 文本先验缓存文件
支持多种 LLM 模型：BERT, GPT, T5 等

使用方法：
    python generate_llm_text_prior.py \
        --dataset_file hico \
        --llm_model bert-base-uncased \
        --output_path cache/llm_text_prior_hico.pkl \
        --embed_dim 512
"""
import argparse
import torch
import pickle
import json
import os
from tqdm import tqdm
import sys
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.hico_categories import HICO_INTERACTIONS
from datasets.swig_v1_categories import SWIG_INTERACTIONS


def get_args_parser():
    parser = argparse.ArgumentParser('生成 LLM 文本先验缓存')
    parser.add_argument('--dataset_file', default='hico', choices=['hico', 'swig'],
                        help='数据集名称')
    parser.add_argument('--llm_model', default='bert-base-uncased', type=str,
                        help='LLM 模型名称（如 bert-base-uncased, gpt2, t5-small）')
    parser.add_argument('--output_path', default='cache/llm_text_prior.pkl', type=str,
                        help='输出缓存文件路径')
    parser.add_argument('--embed_dim', default=512, type=int,
                        help='输出特征维度（需要与模型 embed_dim 匹配）')
    parser.add_argument('--device', default='cuda', type=str,
                        help='设备（cuda/cpu）')
    parser.add_argument('--batch_size', default=32, type=int,
                        help='批处理大小')
    parser.add_argument('--format', default='pkl', choices=['pkl', 'json'],
                        help='输出格式（pkl 或 json）')
    return parser


def load_llm_model(model_name, device):
    """加载 LLM 模型"""
    try:
        from transformers import AutoTokenizer, AutoModel
        print(f"正在加载 LLM 模型: {model_name}...")

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # 🔧 修复：为 GPT-2 等模型设置 pad_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token  # 使用 eos_token 作为 pad_token
            print(f"⚠️  设置 pad_token = eos_token ('{tokenizer.eos_token}')")

        model = AutoModel.from_pretrained(
            model_name,
            use_safetensors=False  # 使用传统的 .bin 格式
        )

        model = model.to(device)
        model.eval()
        print(f"✓ LLM 模型加载成功")
        return tokenizer, model
    except ImportError:
        raise ImportError("请先安装 transformers: pip install transformers")
    except Exception as e:
        raise RuntimeError(f"LLM 模型加载失败: {e}")


def encode_with_llm(prompts, tokenizer, model, device, batch_size=32):
    """使用 LLM 批量编码文本"""
    all_features = []
    
    for i in tqdm(range(0, len(prompts), batch_size), desc="编码文本"):
        batch_prompts = prompts[i:i+batch_size]
        
        with torch.no_grad():
            inputs = tokenizer(batch_prompts, return_tensors='pt', padding=True, 
                             truncation=True, max_length=77)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            
            # 提取特征
            if hasattr(outputs, 'last_hidden_state'):
                # BERT 风格：使用 [CLS] token
                features = outputs.last_hidden_state[:, 0, :]
            elif hasattr(outputs, 'pooler_output'):
                features = outputs.pooler_output
            else:
                # 其他模型：平均池化
                features = outputs.last_hidden_state.mean(dim=1)
            
            # 归一化
            features = features / features.norm(dim=-1, keepdim=True)
            all_features.append(features.cpu())
    
    return torch.cat(all_features, dim=0)


def build_prompt(hoi_name, stage):
    """构建 prompt"""
    if stage == "spatial":
        return f"spatial relation between human and object in interaction: {hoi_name}"
    elif stage == "contact":
        return f"type of contact between human and object when performing: {hoi_name}"
    elif stage == "action":
        return f"the human-object interaction action: {hoi_name}"
    return f"human-object interaction: {hoi_name}"


def generate_hoi_interactions(dataset_file):
    """获取所有 HOI 交互"""
    if dataset_file == 'hico':
        interactions = []
        for hoi in HICO_INTERACTIONS:
            hoi_name = " ".join([hoi["action"], hoi["object"]])
            interactions.append(hoi_name)
        return interactions
    elif dataset_file == 'swig':
        interactions = []
        for hoi in SWIG_INTERACTIONS:
            hoi_name = hoi["name"]
            interactions.append(hoi_name)
        return interactions
    else:
        raise ValueError(f"未知数据集: {dataset_file}")


def main(args):
    print("=" * 60)
    print("生成 LLM 文本先验缓存")
    print("=" * 60)
    print(f"数据集: {args.dataset_file}")
    print(f"LLM 模型: {args.llm_model}")
    print(f"输出路径: {args.output_path}")
    print(f"设备: {args.device}")
    print("=" * 60)
    
    # 创建输出目录
    os.makedirs(os.path.dirname(args.output_path) if os.path.dirname(args.output_path) else '.', exist_ok=True)
    
    # 加载 LLM 模型
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tokenizer, model = load_llm_model(args.llm_model, device)
    
    # 获取所有 HOI 交互
    print("\n获取 HOI 交互列表...")
    hoi_interactions = generate_hoi_interactions(args.dataset_file)
    print(f"✓ 找到 {len(hoi_interactions)} 个 HOI 交互")
    
    # 生成三阶段的文本先验
    stages = ["spatial", "contact", "action"]
    cache = {}
    
    for stage in stages:
        print(f"\n生成 Stage '{stage}' 的文本先验...")
        prompts = [build_prompt(hoi_name, stage) for hoi_name in hoi_interactions]
        
        # 使用 LLM 编码
        features = encode_with_llm(prompts, tokenizer, model, device, args.batch_size)
        
        # 存储到缓存
        for i, hoi_name in enumerate(hoi_interactions):
            if hoi_name not in cache:
                cache[hoi_name] = {}
            # 转换为列表（便于 JSON 序列化）或保持 tensor（PKL）
            if args.format == 'json':
                cache[hoi_name][stage] = features[i].numpy().tolist()
            else:
                cache[hoi_name][stage] = features[i]
        
        print(f"✓ Stage '{stage}' 完成")
    
    # 保存缓存
    print(f"\n保存缓存到: {args.output_path}")
    if args.format == 'pkl':
        with open(args.output_path, 'wb') as f:
            pickle.dump(cache, f)
    else:
        with open(args.output_path, 'w') as f:
            json.dump(cache, f, indent=2)
    
    print("=" * 60)
    print(f"✓ 成功生成 LLM 文本先验缓存！")
    print(f"  包含 {len(cache)} 个 HOI，每个有 3 个阶段")
    print(f"  文件大小: {os.path.getsize(args.output_path) / 1024 / 1024:.2f} MB")
    print("=" * 60)
    print("\n使用方法：")
    print(f"  在训练时添加参数: --llm_cache_path {args.output_path}")
    print("=" * 60)


if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)

