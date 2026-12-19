"""Обертка для инференса Qwen3-1.7B на CUDA."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

MODEL_ID = "Qwen/Qwen3-1.7B"
CONTEXT_WINDOW = 32_768
_MIB = 1024 ** 2


@dataclass(frozen=True)
class VRAMUsage:
    """Текущее использование памяти CUDA в МиБ."""

    allocated_mb: float | int
    reserved_mb: float | int
    total_mb: float | int


@dataclass(frozen=True)
class RequestDebugInfo:
    """Статистика токенов, времени и видеопамяти для одного запроса генерации."""

    input_tokens: int
    output_tokens: int
    processing_time_seconds: float | int
    generation_time_seconds: float | int
    vram_usage: VRAMUsage


class Qwen3Model:
    """Загрузка Qwen3-1.7B в FP16, int8 или NF4 и запуск модели целиком на CUDA."""

    def __init__(self, quantization: str) -> None:
        quantization = quantization.strip().upper() if isinstance(quantization, str) else ""
        if quantization not in {"FP16", "INT8", "NF4"}:
            raise ValueError("quantization must be one of: 'FP16', 'int8', 'NF4'")

        try:
            import torch
        except ImportError as exc:
            raise ImportError("Install PyTorch with CUDA support to use Qwen3Model") from exc

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen3Model requires an available CUDA GPU")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise ImportError(
                "Install transformers, accelerate, and bitsandbytes to load Qwen3Model"
            ) from exc

        self._torch = torch
        self._device = torch.device("cuda:0")
        self.quantization = quantization
        self.context_window = CONTEXT_WINDOW

        model_kwargs: dict[str, Any] = {
            "dtype": torch.float16,
            "device_map": {"": 0},
            "use_kernels": False,
        }
        if quantization == "INT8":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quantization == "NF4":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs)
        self.model.eval()

    def get_vram_usage(self) -> VRAMUsage:
        """Возвращает объем выделенной, зарезервированной и общей памяти CUDA в МиБ."""
        properties = self._torch.cuda.get_device_properties(self._device)
        return VRAMUsage(
            allocated_mb=self._torch.cuda.memory_allocated(self._device) / _MIB,
            reserved_mb=self._torch.cuda.memory_reserved(self._device) / _MIB,
            total_mb=properties.total_memory / _MIB,
        )

    def _encode_prompt(self, prompt: str) -> Any:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )

    def count_prompt_tokens(self, prompt: str) -> int:
        """Возвращает число токенов запроса с учетом chat template модели."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        encoded = self._encode_prompt(prompt)
        return encoded["input_ids"].shape[-1]

    def generate(
            self,
            prompt: str,
            max_new_tokens: int = 1024,
            **generation_kwargs: Any,
    ) -> tuple[str, RequestDebugInfo]:
        """Генерирует текст и возвращает его вместе с отладочной статистикой запроса.

        Время обработки включает токенизацию, передачу входных данных и декодирование;
        время генерации измеряется отдельно с синхронизацией CUDA.
        """
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be a positive integer")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")

        request_started = time.perf_counter()
        encoded = self._encode_prompt(prompt)
        input_tokens = encoded["input_ids"].shape[-1]
        if input_tokens > self.context_window:
            raise ValueError(
                f"Prompt has {input_tokens} tokens; context limit is {self.context_window}"
            )
        if input_tokens + max_new_tokens > self.context_window:
            raise ValueError(
                "input tokens plus max_new_tokens must not exceed the context limit "
                f"of {self.context_window}"
            )

        encoded = {name: tensor.to(self._device) for name, tensor in encoded.items()}
        self._torch.cuda.synchronize(self._device)
        generation_kwargs.setdefault("do_sample", True)
        generation_kwargs.setdefault("temperature", 0.6)
        generation_kwargs.setdefault("top_p", 0.95)
        generation_kwargs.setdefault("top_k", 20)

        generation_started = time.perf_counter()
        with self._torch.inference_mode():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                **generation_kwargs,
            )
        self._torch.cuda.synchronize(self._device)
        generation_time = time.perf_counter() - generation_started

        response_ids = output_ids[0, input_tokens:]
        response = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        processing_time = max(0.0, time.perf_counter() - request_started - generation_time)
        debug_info = RequestDebugInfo(
            input_tokens=input_tokens,
            output_tokens=response_ids.numel(),
            processing_time_seconds=processing_time,
            generation_time_seconds=generation_time,
            vram_usage=self.get_vram_usage(),
        )
        return response, debug_info
