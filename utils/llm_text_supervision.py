import torch
import os
import json
import pickle
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()


class LLMTextPriorProvider:
    def __init__(self, model, llm_cache_path=None, use_llm=False, llm_model_name=None):
        """
        Args:
            model: HOI detection model (用于 CLIP text encoder fallback)
            llm_cache_path: 预生成的 LLM 文本先验缓存文件路径（.pkl 或 .json）
            use_llm: 是否使用真正的 LLM（而不是 CLIP text encoder）
            llm_model_name: LLM 模型名称（如 'bert-base-uncased', 'gpt2', 't5-small'）
        """
        self.model = model
        self.use_llm = use_llm
        self.llm_cache_path = llm_cache_path
        self.llm_cache = None
        self.projection = None  # 自动投影层（如果需要）
        self.cached_dim = None  # 缓存特征的原始维度
        
        # 如果提供了缓存路径，尝试加载
        if llm_cache_path and os.path.exists(llm_cache_path):
            print(f"[LLMTextPriorProvider] 加载 LLM 文本先验缓存: {llm_cache_path}")
            self._load_cache(llm_cache_path)
            # 检测缓存特征维度并创建投影层（如果需要）
            self._setup_projection()
        elif use_llm and llm_model_name:
            # 使用真正的 LLM（需要安装 transformers）
            try:
                from transformers import AutoTokenizer, AutoModel
                self.llm_tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
                self.llm_model = AutoModel.from_pretrained(llm_model_name)
                self.llm_model.eval()
                print(f"[LLMTextPriorProvider] 使用 LLM: {llm_model_name}")
            except ImportError:
                print("[LLMTextPriorProvider] 警告: transformers 未安装，回退到 CLIP text encoder")
                self.use_llm = False
            except Exception as e:
                print(f"[LLMTextPriorProvider] 警告: LLM 加载失败 ({e})，回退到 CLIP text encoder")
                self.use_llm = False
        else:
            print("[LLMTextPriorProvider] 使用 CLIP text encoder（默认）")
    
    def _load_cache(self, cache_path):
        """加载预生成的 LLM 文本先验缓存"""
        try:
            if cache_path.endswith('.pkl'):
                with open(cache_path, 'rb') as f:
                    raw_cache = pickle.load(f)
                
                # 检测缓存格式：新格式(优化) vs 旧格式(嵌套dict)
                if "hoi_names" in raw_cache:
                    # 新格式: {hoi_names: list, spatial: [N,512], contact: [N,512], action: [N,512]}
                    print("[LLMTextPriorProvider] 检测到优化格式缓存，转换为旧格式接口...")
                    hoi_names = raw_cache["hoi_names"]
                    spatial_feats = raw_cache["spatial"].float()  # float16 → float32
                    contact_feats = raw_cache["contact"].float()
                    action_feats = raw_cache["action"].float()
                    
                    # 转换为旧格式: {hoi_name: {stage: Tensor[512]}}
                    # 使用clone()确保每个tensor独立,避免view导致的梯度问题
                    self.llm_cache = {}
                    for i, hoi_name in enumerate(hoi_names):
                        self.llm_cache[hoi_name] = {
                            "spatial": spatial_feats[i].clone(),
                            "contact": contact_feats[i].clone(),
                            "action": action_feats[i].clone()
                        }
                    print(f"  ✓ 转换完成: {len(hoi_names)} 个HOI")
                else:
                    # 旧格式: {hoi_name: {stage: Tensor[512]}}
                    self.llm_cache = raw_cache
                    
            elif cache_path.endswith('.json'):
                with open(cache_path, 'r') as f:
                    self.llm_cache = json.load(f)
                    # 转换为 tensor
                    for key in self.llm_cache:
                        if isinstance(self.llm_cache[key], dict):
                            for stage in self.llm_cache[key]:
                                if isinstance(self.llm_cache[key][stage], list):
                                    self.llm_cache[key][stage] = torch.tensor(self.llm_cache[key][stage])
            
            # Validate cache structure
            if not isinstance(self.llm_cache, dict) or len(self.llm_cache) == 0:
                raise ValueError("Loaded cache is empty!")
            
            # Check first entry structure
            first_key = next(iter(self.llm_cache))
            first_entry = self.llm_cache[first_key]
            if not isinstance(first_entry, dict):
                raise ValueError(f"Cache entry '{first_key}' is not a dict! Got {type(first_entry)}")
            
            required_stages = ["spatial", "contact", "action"]
            missing_stages = [s for s in required_stages if s not in first_entry]
            if missing_stages:
                raise ValueError(f"Cache entry '{first_key}' missing stages: {missing_stages}. Has: {list(first_entry.keys())}")
            
            # Check feature dimensions
            sample_feat = first_entry["spatial"]
            if isinstance(sample_feat, torch.Tensor):
                feat_dim = sample_feat.shape[-1]
            elif isinstance(sample_feat, list):
                feat_dim = len(sample_feat)
            else:
                raise ValueError(f"Unexpected feature type: {type(sample_feat)}")
            
            print(f"[LLMTextPriorProvider] ✓ 成功加载缓存:")
            print(f"  - HOI数量: {len(self.llm_cache)}")
            print(f"  - 阶段: {required_stages}")
            print(f"  - 特征维度: {feat_dim}")
            print(f"  - 示例HOI: {first_key}")
            
        except Exception as e:
            print(f"[LLMTextPriorProvider] ✗ 缓存加载失败: {e}")
            raise RuntimeError(f"Failed to load LLM cache from {cache_path}: {e}")
    
    def _setup_projection(self):
        """检测缓存特征维度，如需要则创建可训练的投影层"""
        if not self.llm_cache:
            return
        
        # 检测第一个缓存特征的维度
        for hoi_name, stages_dict in self.llm_cache.items():
            for stage, feat in stages_dict.items():
                if isinstance(feat, torch.Tensor):
                    self.cached_dim = feat.shape[-1]
                elif isinstance(feat, list):
                    self.cached_dim = len(feat)
                break
            if self.cached_dim is not None:
                break
        
        if self.cached_dim is None:
            print("[LLMTextPriorProvider] 警告: 无法检测缓存特征维度")
            return
        
        target_dim = self.model.embed_dim
        if self.cached_dim != target_dim:
            # 维度不匹配时报错，要求用户重新生成匹配维度的缓存
            error_msg = (
                f"\n{'='*60}\n"
                f"错误: 缓存特征维度 ({self.cached_dim}) != 模型 embed_dim ({target_dim})\n"
                f"\n"
                f"解决方法:\n"
                f"1. 重新生成缓存，指定正确的 embed_dim:\n"
                f"   python generate_llm_text_prior.py \\\n"
                f"     --dataset_file hico \\\n"
                f"     --llm_model <your_model> \\\n"
                f"     --embed_dim {target_dim} \\\n"
                f"     --output_path cache/llm_text_prior_hico.pkl\n"
                f"\n"
                f"2. 或者修改训练脚本，使用 --embed_dim {self.cached_dim}\n"
                f"{'='*60}\n"
            )
            raise ValueError(error_msg)
        else:
            print(f"[LLMTextPriorProvider] ✓ 缓存维度与模型匹配 ({self.cached_dim})")
    
    def get_projection_params(self):
        """返回投影层的可训练参数（供优化器使用）"""
        if self.projection is not None:
            return list(self.projection.parameters())
        return []
    
    def _encode_with_llm(self, prompts):
        """使用真正的 LLM 编码文本"""
        if not self.use_llm or not hasattr(self, 'llm_model'):
            return None
        
        device = next(self.llm_model.parameters()).device
        with torch.no_grad():
            # 使用 LLM 的 tokenizer 和 encoder
            inputs = self.llm_tokenizer(prompts, return_tensors='pt', padding=True, truncation=True, max_length=77)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = self.llm_model(**inputs)
            # 使用 [CLS] token 或平均池化
            if hasattr(outputs, 'last_hidden_state'):
                # BERT 风格：使用 [CLS] token
                features = outputs.last_hidden_state[:, 0, :]
            elif hasattr(outputs, 'pooler_output'):
                features = outputs.pooler_output
            else:
                # 其他模型：平均池化
                features = outputs.last_hidden_state.mean(dim=1)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    @torch.no_grad()
    def encode_prompts(self, prompts):
        """编码文本 prompt，优先使用 LLM"""
        # 如果使用 LLM，尝试用 LLM 编码
        if self.use_llm and hasattr(self, 'llm_model'):
            llm_features = self._encode_with_llm(prompts)
            if llm_features is not None:
                return llm_features
        
        # 否则使用 CLIP text encoder（默认）
        sot = _tokenizer.encoder["<|startoftext|>"]
        eot = _tokenizer.encoder["<|endoftext|>"]
        tokens = []
        device = next(self.model.parameters()).device
        for p in prompts:
            ids = _tokenizer.encode(p)
            tok = torch.as_tensor([sot] + ids + [eot], dtype=torch.long, device=device)
            tokens.append(tok)
        # model.encode_text expects a list of token sequences; we use auxiliary interface for plain descriptions
        text_features = self.model.encode_text(tokens, is_auxiliary_text=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features

    def get_text_features(self, hoi_name: str, stage: str) -> torch.Tensor:
        """获取单个 HOI 的文本先验特征，优先使用缓存"""
        # 检查缓存
        if self.llm_cache and hoi_name in self.llm_cache and stage in self.llm_cache[hoi_name]:
            cached_feat = self.llm_cache[hoi_name][stage]
            device = next(self.model.parameters()).device
            if isinstance(cached_feat, torch.Tensor):
                return cached_feat.to(device)
            else:
                return torch.tensor(cached_feat, device=device, dtype=torch.float32)
        
        # 否则动态生成
        prompt = self._build_prompt(hoi_name, stage)
        with torch.no_grad():
            feat = self.encode_prompts([prompt])[0]
        return feat

    def _build_prompt(self, hoi_name: str, stage: str) -> str:
        # hoi_name example: "ride bicycle"
        if stage == "spatial":
            return f"spatial relation between human and object in interaction: {hoi_name}"
        if stage == "contact":
            return f"type of contact between human and object when performing: {hoi_name}"
        if stage == "action":
            return f"the human-object interaction action: {hoi_name}"
        return f"human-object interaction: {hoi_name}"

    @torch.no_grad()
    def build_batch_stage_targets(self, targets, stage: str, hoi_descriptions: dict = None) -> torch.Tensor:
        # targets: list of per-image dicts each containing key "hois" with texts
        # Aggregate per image by averaging all HOI prompts of the stage
        device = next(self.model.parameters()).device
        per_image_feats = []
        
        for t in targets:
            hoi_names = []
            for hoi in t.get("hois", []):
                action_text, object_text = hoi["text"]
                # WORKAROUND: Try both formats (with and without underscore replacement)
                # This handles old cache files that used underscores
                hoi_name_spaces = " ".join([action_text.replace("_", " "), object_text])
                hoi_name_underscores = " ".join([action_text, object_text])
                hoi_names.append((hoi_name_spaces, hoi_name_underscores))
            
            if len(hoi_names) == 0:
                # No HOIs in this image - use zero vector (will be masked in criterion)
                per_image_feats.append(torch.zeros(self.model.embed_dim, device=device))
                continue
            
            # For each HOI, MUST use cached feature (no fallback to CLIP encoder)
            feats = []
            for hoi_name_spaces, hoi_name_underscores in hoi_names:
                if self.llm_cache is None:
                    raise RuntimeError(f"LLM cache not loaded! Cannot get text features for '{hoi_name_spaces}'. Please check llm_cache_path.")
                
                # Try both formats
                hoi_name = None
                if hoi_name_spaces in self.llm_cache:
                    hoi_name = hoi_name_spaces
                elif hoi_name_underscores in self.llm_cache:
                    hoi_name = hoi_name_underscores
                else:
                    available_keys = list(self.llm_cache.keys())[:5]
                    raise KeyError(f"HOI '{hoi_name_spaces}' (or '{hoi_name_underscores}') not found in LLM cache! Cache has {len(self.llm_cache)} HOIs. First 5 keys: {available_keys}")
                
                if stage not in self.llm_cache[hoi_name]:
                    raise KeyError(f"Stage '{stage}' not found for HOI '{hoi_name}' in cache! Available stages: {list(self.llm_cache[hoi_name].keys())}")
                
                cached_feat = self.llm_cache[hoi_name][stage]
                if isinstance(cached_feat, torch.Tensor):
                    feats.append(cached_feat.to(device))
                else:
                    feats.append(torch.tensor(cached_feat, device=device, dtype=torch.float32))

            if len(feats) == 0:
                per_image_feats.append(torch.zeros(self.model.embed_dim, device=device))
            else:
                stacked = torch.stack(feats, dim=0)
                per_image_feats.append(stacked.mean(dim=0))
        
        return torch.stack(per_image_feats, dim=0)
    
    @torch.no_grad()
    def build_batch_targets(self, targets) -> dict:
        """
        Build text supervision targets for all three I-CoT stages in a batch.
        
        Args:
            targets: list of per-image dicts, each containing key "hois" with texts
        
        Returns:
            dict with keys:
                - 'spatial': [B, embed_dim=512] aggregated spatial stage targets
                - 'contact': [B, embed_dim=512] aggregated contact stage targets
                - 'action': [B, embed_dim=512] aggregated interaction stage targets
        """
        return {
            'spatial': self.build_batch_stage_targets(targets, 'spatial'),  # [B, 512]
            'contact': self.build_batch_stage_targets(targets, 'contact'),  # [B, 512]
            'action': self.build_batch_stage_targets(targets, 'action'),    # [B, 512]
        }
    
    def is_available(self) -> bool:
        """检查 LLM 文本先验是否可用"""
        return self.llm_cache is not None and len(self.llm_cache) > 0


