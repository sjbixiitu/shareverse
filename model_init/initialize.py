import torch
from safetensors.torch import load_file, save_file
import os

class ModelParamModifier:
    def __init__(self, base_model_path):
        """
        Initialize model parameter modifier
        :param base_model_path: Base path of model shards (pass any single shard, auto parse 3 shards)
        """
        # Parse paths of three shards (core: auto generate 00001, 00002, 00003 shard paths)
        self.base_dir = os.path.dirname(base_model_path)
        self.file_prefix = "diffusion_pytorch_model-"
        self.file_suffix = "-of-00003.safetensors"
        self.model_shards = [
            os.path.join(self.base_dir, f"{self.file_prefix}00001{self.file_suffix}"),
            os.path.join(self.base_dir, f"{self.file_prefix}00002{self.file_suffix}"),
            os.path.join(self.base_dir, f"{self.file_prefix}00003{self.file_suffix}")
        ]
        # Final save target path (fixed to 00001 shard)
        self.save_target_path = self.model_shards[0]
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.target_state_dict = None  # Target state_dict to save (initialized based on 00001)
        self.full_src_state_dict = {}  # Merged full original model params from all shards for cross-shard lookup
        
        # Param template for single cross_view_modules module (param name: shape)
        self.cross_view_param_template = {
            "attn1.norm_k.bias": torch.Size([64]),
            "attn1.norm_k.weight": torch.Size([64]),
            "attn1.norm_q.bias": torch.Size([64]),
            "attn1.norm_q.weight": torch.Size([64]),
            "attn1.to_k.bias": torch.Size([3072]),
            "attn1.to_k.weight": torch.Size([3072, 3072]),
            "attn1.to_out.0.bias": torch.Size([3072]),
            "attn1.to_out.0.weight": torch.Size([3072, 3072]),
            "attn1.to_q.bias": torch.Size([3072]),
            "attn1.to_q.weight": torch.Size([3072, 3072]),
            "attn1.to_v.bias": torch.Size([3072]),
            "attn1.to_v.weight": torch.Size([3072, 3072]),
            "norm1.linear.bias": torch.Size([9216]),
            "norm1.linear.weight": torch.Size([9216, 512]),
            "norm1.norm.bias": torch.Size([3072]),
            "norm1.norm.weight": torch.Size([3072]),
            "projector.bias": torch.Size([3072]),
            "projector.weight": torch.Size([3072,3072]),
        }
        # Param template for single camera_modules module (param name: shape)
        self.camera_param_template = {
            "raymap_proj.weight": torch.Size([3072, 24, 2, 2]),
            "raymap_proj.bias": torch.Size([3072]),
        }
        # New: Suffix marks for params requiring zero initialization
        self.zero_init_suffixes = [
            "raymap_proj.weight",
            "raymap_proj.bias",
            "projector.bias",
            "projector.weight"
        ]
        # New: Suffix marks for special params that need to clip first half
        self.half_clip_suffixes = [
            "norm1.linear.bias",
            "norm1.linear.weight",
        ]

    def load_all_shards(self):
        """
        Load all three model shards, complete two core operations:
        1. Merge all shard params into full_src_state_dict (for cross-shard lookup)
        2. Initialize target state_dict (based on 00001 shard, content to save finally)
        """
        print("Start loading all model shards...")
        
        # Step 1: Load 00001 shard as target state_dict (base for final saving)
        print(f"📌 Loading target shard (00001): {self.model_shards[0]}")
        self.target_state_dict = load_file(self.model_shards[0], device="cpu")
        self.target_state_dict = {k: v.to(self.device) for k, v in self.target_state_dict.items()}
        
        # Step 2: Load all shards and merge into full original param dict
        for shard_path in self.model_shards:
            if not os.path.exists(shard_path):
                raise FileNotFoundError(f"❌ Model shard not found: {shard_path}")
            
            print(f"Loading shard: {shard_path}")
            shard_state_dict = load_file(shard_path, device="cpu")
            shard_state_dict = {k: v.to(self.device) for k, v in shard_state_dict.items()}
            
            # Merge into full original param dict (avoid key conflict, prompt and keep first loaded value if duplicate)
            for k, v in shard_state_dict.items():
                if k not in self.full_src_state_dict:
                    self.full_src_state_dict[k] = v
                else:
                    print(f"ℹ️ Warning: Parameter {k} duplicated across multiple shards, keep first loaded value")
        
        print(f"✅ All shards loaded successfully")
        print(f"   - Total full original params: {len(self.full_src_state_dict)}")
        print(f"   - Initial param count of target shard (00001): {len(self.target_state_dict)}")

    def generate_new_params(self):
        new_params = {}

        for idx in range(21):
            for sub_name, shape in self.cross_view_param_template.items():
                full_name = f"cross_view_modules.{idx}.{sub_name}"
                new_params[full_name] = shape

        for idx in range(21):
            for sub_name, shape in self.camera_param_template.items():
                full_name = f"camera_modules.{idx}.{sub_name}"
                new_params[full_name] = shape
        return new_params

    def add_new_params(self):
        new_params = self.generate_new_params()
        print(f"\nStart adding {len(new_params)} new parameters...")

        # Add new params and process by rules
        for param_name, param_shape in new_params.items():
            if param_name not in self.target_state_dict:
                # Step 1: Judge if param needs zero initialization
                if any(suffix in param_name for suffix in self.zero_init_suffixes):
                    init_tensor = torch.zeros(param_shape, device=self.device, dtype=torch.bfloat16)
                    self.target_state_dict[param_name] = init_tensor
                    print(f"✅ Added parameter: {param_name}, shape: {param_shape}, init: zeros")
                
                # Step 2: Copy other params from full original params (cross-shard)
                else:
                    # Parse index and sub param name of cross_view/camera_modules
                    if "cross_view_modules." in param_name:
                        # Extract idx: cross_view_modules.{idx}.{sub_name}
                        idx_str = param_name.split("cross_view_modules.")[1].split(".")[0]
                        idx = int(idx_str)
                        # Corresponding transformer_blocks index: idx * 2
                        transformer_idx = idx * 2
                        # Extract sub param name (remove cross_view_modules.{idx}.)
                        sub_name = param_name.split(f"cross_view_modules.{idx}.")[1]
                        # Build source param name in original model
                        src_param_name = f"transformer_blocks.{transformer_idx}.{sub_name}"
                    
                    else:
                        # Non cross_view params (no extra logic in this scene, skip directly)
                        continue
                    
                    # Check if param exists in full original params (auto cross-shard lookup)
                    if src_param_name not in self.full_src_state_dict:
                        raise KeyError(f"❌ Parameter {src_param_name} not found in all shards, cannot copy")
                    
                    # Get corresponding tensor from full original params (cross-shard lookup completed)
                    src_tensor = self.full_src_state_dict[src_param_name]

                    # Process special params: clip first half data
                    if any(suffix in sub_name for suffix in self.half_clip_suffixes):
                        if len(src_tensor.shape) == 1:
                            # 1D tensor (bias): take first 9216 elements
                            init_tensor = src_tensor[:9216].to(dtype=torch.bfloat16)
                        elif len(src_tensor.shape) == 2:
                            # 2D tensor (weight): take first 9216 rows
                            init_tensor = src_tensor[:9216, :].to(dtype=torch.bfloat16)
                        else:
                            raise ValueError(f"❌ Unsupported tensor dimension {len(src_tensor.shape)} for param {param_name}")
                        self.target_state_dict[param_name] = init_tensor
                        print(f"✅ Added parameter: {param_name}, shape: {param_shape}, source: {src_param_name} (clip first half)")
                    
                    # Normal params: copy full data directly
                    else:
                        # Ensure shape match to avoid copy error
                        if src_tensor.shape != param_shape:
                            raise ValueError(f"❌ Shape mismatch: source param {src_param_name} shape {src_tensor.shape} vs target {param_shape}")
                        init_tensor = src_tensor.to(dtype=torch.bfloat16)
                        self.target_state_dict[param_name] = init_tensor
                        print(f"✅ Added parameter: {param_name}, shape: {param_shape}, source: {src_param_name} (full copy)")
            else:
                print(f"ℹ️ Parameter {param_name} already exists, skip")

    def save_model(self):
        """Save modified model weights to 00001 shard (fixed target)"""
        print(f"\nStart saving modified file to: {self.save_target_path}")
        # Move tensor back to CPU before saving (avoid CUDA tensor serialization error)
        state_dict_cpu = {k: v.to("cpu") for k, v in self.target_state_dict.items()}
        save_file(state_dict_cpu, self.save_target_path)
        print(f"📁 File saved successfully! Total modified params count: {len(self.target_state_dict)}")

    def run(self):
        """Execute full pipeline: load all shards -> add params -> save to 00001 -> verify"""
        self.load_all_shards()
        self.add_new_params()
        self.save_model()


if __name__ == "__main__":
    # Instantiate and run (pass any single shard path, auto parse three shards)
    model_shard_path = "/path/to/your/CogVideoX-5b-I2V/transformer/diffusion_pytorch_model-00001-of-00003.safetensors"
    modifier = ModelParamModifier(model_shard_path)
    modifier.run()