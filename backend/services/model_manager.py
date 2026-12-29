import gc
import threading
import torch
from typing import Any, Optional
from backend.config import ANIMATED_MODELS, HF_TOKEN, MODEL_REGISTRY, SEARCH_MODELS, VIDEO_MODELS


class ModelManager:
    """Thread-safe, VRAM-aware lazy model loader for RTX 3060 (12GB VRAM).
    Ensures only one heavy diffusion/VLM model occupies VRAM at a time.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_key: Optional[str] = None
        self._active_pipe: Any = None
        self._siglip_model: Any = None
        self._siglip_processor: Any = None

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    def get_system_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "cuda_available": torch.cuda.is_available(),
            "device": self.device,
            "gpu_name": None,
            "vram_total_gb": 0.0,
            "vram_used_gb": 0.0,
            "active_model": self._active_key,
            "hf_token_configured": bool(HF_TOKEN),
            "models": MODEL_REGISTRY,
            "animated_models": ANIMATED_MODELS,
            "video_models": VIDEO_MODELS,
        }
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_total_gb"] = round(props.total_memory / (1024**3), 2)
            info["vram_used_gb"] = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
        return info

    def unload_heavy_model(self) -> None:
        """Release currently loaded heavy diffusion or VLM model from VRAM."""
        if self._active_pipe is not None:
            del self._active_pipe
            self._active_pipe = None
            self._active_key = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    def get_diffusion_pipeline(self, model_key: str) -> Any:
        with self._lock:
            if self._active_key == model_key and self._active_pipe is not None:
                return self._active_pipe

            self.unload_heavy_model()

            if model_key not in MODEL_REGISTRY:
                raise ValueError(f"Unknown model key: {model_key}")

            cfg = MODEL_REGISTRY[model_key]
            model_id = str(cfg["id"])
            dtype = torch.float16 if self.device == "cuda" else torch.float32

            if model_key == "sdxl-ip-adapter":
                from diffusers import AutoPipelineForText2Image
                from transformers import CLIPVisionModelWithProjection

                image_encoder = CLIPVisionModelWithProjection.from_pretrained(
                    "h94/IP-Adapter",
                    subfolder="models/image_encoder",
                    torch_dtype=dtype,
                )
                pipe = AutoPipelineForText2Image.from_pretrained(
                    model_id,
                    image_encoder=image_encoder,
                    torch_dtype=dtype,
                    variant="fp16" if dtype == torch.float16 else None,
                    use_safetensors=True,
                )
                pipe.load_ip_adapter(
                    "h94/IP-Adapter",
                    subfolder="sdxl_models",
                    weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
                )
                if self.device == "cuda":
                    pipe.enable_model_cpu_offload()
                self._active_pipe = pipe

            elif model_key == "sdxl-turbo":
                from diffusers import AutoPipelineForText2Image, AutoPipelineForImage2Image

                t2i = AutoPipelineForText2Image.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    variant="fp16" if dtype == torch.float16 else None,
                    use_safetensors=True,
                )
                if self.device == "cuda":
                    t2i.enable_model_cpu_offload()
                i2i = AutoPipelineForImage2Image.from_pipe(t2i)
                self._active_pipe = {"t2i": t2i, "i2i": i2i}

            elif model_key == "instruct-pix2pix":
                from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler

                pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    safety_checker=None,
                )
                pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
                if self.device == "cuda":
                    pipe.enable_model_cpu_offload()
                self._active_pipe = pipe

            elif model_key == "flux-kontext":
                if not HF_TOKEN:
                    raise RuntimeError(
                        "FLUX.1-Kontext-dev là model gated trên HuggingFace. "
                        "Vui lòng thêm HF_TOKEN vào file .env hoặc chọn model khác (SDXL-Turbo / InstructPix2Pix)."
                    )
                try:
                    from diffusers import FluxKontextPipeline  # type: ignore[attr-defined]
                    from transformers import BitsAndBytesConfig as TransformersBnB
                except ImportError as exc:
                    raise RuntimeError(
                        "Cần nâng cấp diffusers >= 0.34.0 để dùng FluxKontextPipeline: "
                        "pip install -U diffusers bitsandbytes"
                    ) from exc

                bnb_config = TransformersBnB(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
                pipe = FluxKontextPipeline.from_pretrained(
                    model_id,
                    torch_dtype=torch.bfloat16,
                    quantization_config=bnb_config,
                    token=HF_TOKEN,
                )
                if self.device == "cuda":
                    pipe.enable_model_cpu_offload()
                self._active_pipe = pipe

            self._active_key = model_key
            return self._active_pipe

    def get_animated_pipeline(self, model_key: str = "animatediff-lightning-8step") -> Any:
        """Load AnimateDiff-Lightning + DreamShaper-8 for smooth offline animated stickers."""
        cache_key = f"animated:{model_key}"
        with self._lock:
            if self._active_key == cache_key and self._active_pipe is not None:
                return self._active_pipe

            self.unload_heavy_model()

            if model_key not in ANIMATED_MODELS:
                raise ValueError(f"Unknown animated model key: {model_key}")

            cfg = ANIMATED_MODELS[model_key]
            dtype = torch.float16 if self.device == "cuda" else torch.float32

            from diffusers import AnimateDiffPipeline, EulerDiscreteScheduler, MotionAdapter
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            adapter_cfg_path = hf_hub_download(
                repo_id=cfg["adapter_config_repo"],
                filename="config.json",
            )
            ckpt_path = hf_hub_download(
                repo_id=cfg["lightning_repo"],
                filename=cfg["lightning_filename"],
            )

            import json
            from pathlib import Path
            adapter_cfg = json.loads(Path(adapter_cfg_path).read_text(encoding="utf-8"))
            adapter = MotionAdapter.from_config(adapter_cfg)
            adapter.load_state_dict(load_file(ckpt_path, device="cpu"))
            adapter = adapter.to(dtype=dtype)

            pipe = AnimateDiffPipeline.from_pretrained(
                cfg["base_id"],
                motion_adapter=adapter,
                torch_dtype=dtype,
                variant="fp16" if dtype == torch.float16 else None,
                use_safetensors=True,
            )
            pipe.scheduler = EulerDiscreteScheduler.from_config(
                pipe.scheduler.config,
                timestep_spacing="trailing",
                beta_schedule="linear",
            )
            # Memory & frame-stability optimizations for RTX 3060 12GB
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            if self.device == "cuda":
                pipe.enable_model_cpu_offload()

            self._active_pipe = pipe
            self._active_key = cache_key
            return self._active_pipe

    def get_animated_v2v_pipeline(self, model_key: str = "animatediff-lightning-8step") -> Any:
        """Load AnimateDiffVideoToVideoPipeline reusing the same cached Lightning weights
        for Image-to-GIF / Image-to-Animation without downloading any extra model.
        """
        cache_key = f"animated_v2v:{model_key}"
        with self._lock:
            if self._active_key == cache_key and self._active_pipe is not None:
                return self._active_pipe

            self.unload_heavy_model()

            if model_key not in ANIMATED_MODELS:
                raise ValueError(f"Unknown animated model key: {model_key}")

            cfg = ANIMATED_MODELS[model_key]
            dtype = torch.float16 if self.device == "cuda" else torch.float32

            import json
            from pathlib import Path
            from diffusers import AnimateDiffVideoToVideoPipeline, EulerDiscreteScheduler, MotionAdapter
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            adapter_cfg_path = hf_hub_download(
                repo_id=cfg["adapter_config_repo"],
                filename="config.json",
            )
            ckpt_path = hf_hub_download(
                repo_id=cfg["lightning_repo"],
                filename=cfg["lightning_filename"],
            )
            adapter_cfg = json.loads(Path(adapter_cfg_path).read_text(encoding="utf-8"))
            adapter = MotionAdapter.from_config(adapter_cfg)
            adapter.load_state_dict(load_file(ckpt_path, device="cpu"))
            adapter = adapter.to(dtype=dtype)

            pipe = AnimateDiffVideoToVideoPipeline.from_pretrained(
                cfg["base_id"],
                motion_adapter=adapter,
                torch_dtype=dtype,
                variant="fp16" if dtype == torch.float16 else None,
                use_safetensors=True,
            )
            pipe.scheduler = EulerDiscreteScheduler.from_config(
                pipe.scheduler.config,
                timestep_spacing="trailing",
                beta_schedule="linear",
            )
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            if self.device == "cuda":
                pipe.enable_model_cpu_offload()

            self._active_pipe = pipe
            self._active_key = cache_key
            return self._active_pipe

    def get_svd_pipeline(self, model_key: str = "svd-xt") -> Any:
        """Load Stable Video Diffusion XT (fp16) with CPU offload for 12GB VRAM."""
        cache_key = f"video:{model_key}"
        with self._lock:
            if self._active_key == cache_key and self._active_pipe is not None:
                return self._active_pipe

            self.unload_heavy_model()

            if model_key not in VIDEO_MODELS:
                raise ValueError(f"Unknown video model key: {model_key}")

            from diffusers import StableVideoDiffusionPipeline

            cfg = VIDEO_MODELS[model_key]
            model_id = str(cfg["id"])
            dtype = torch.float16 if self.device == "cuda" else torch.float32

            pipe = StableVideoDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
                variant="fp16" if dtype == torch.float16 else None,
            )
            if self.device == "cuda":
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to(self.device)

            self._active_pipe = pipe
            self._active_key = cache_key
            return self._active_pipe

    def get_vlm(self):
        """Load Qwen2.5-VL-3B-Instruct for analyzing reference images & generating search keywords."""
        with self._lock:
            if self._active_key == "vlm" and self._active_pipe is not None:
                return self._active_pipe

            self.unload_heavy_model()
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

            model_id = SEARCH_MODELS["vlm"]
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map="auto" if self.device == "cuda" else None,
            )
            processor = AutoProcessor.from_pretrained(model_id)
            self._active_pipe = {"model": model, "processor": processor}
            self._active_key = "vlm"
            return self._active_pipe

    def get_siglip(self):
        """Load lightweight SigLIP model (~600MB) for fast visual similarity comparison."""
        with self._lock:
            if self._siglip_model is not None and self._siglip_processor is not None:
                return self._siglip_model, self._siglip_processor

            from transformers import AutoModel, AutoProcessor

            model_id = SEARCH_MODELS["siglip"]
            self._siglip_processor = AutoProcessor.from_pretrained(model_id)
            self._siglip_model = AutoModel.from_pretrained(model_id).to(self.device)
            self._siglip_model.eval()
            return self._siglip_model, self._siglip_processor


model_manager = ModelManager()
