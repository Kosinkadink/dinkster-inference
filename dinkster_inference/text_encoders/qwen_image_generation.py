"""Qwen-image generation compatibility outside the synced encoder."""

from . import qwen_image, qwen_vl


class QwenImageTokenizer(qwen_image.QwenImageTokenizer):
    def tokenize_with_weights(self, text, return_word_ids=False, llama_template=None,
                              images=None, prevent_empty_text=False, image=None, **kwargs):
        images = list(images) if images is not None else []
        if image is not None and not images:
            images = [image]
        images = [member[i:i + 1] for member in images for i in range(member.shape[0])]
        if llama_template is None and len(images) > 1:
            marker = "<|vision_start|><|image_pad|><|vision_end|>"
            llama_template = self.llama_template_images.replace(marker, marker * len(images), 1)
        tokens = super().tokenize_with_weights(
            text, return_word_ids=return_word_ids, llama_template=llama_template,
            images=images, prevent_empty_text=prevent_empty_text, **kwargs,
        )
        bound = sum(
            isinstance(token[0], dict) and token[0].get("type") == "image"
            for row in tokens["qwen25_7b"] for token in row
        )
        if bound < len(images):
            raise ValueError(
                f"Qwen image prompt binds {bound} image slots for {len(images)} supplied frames; "
                "provide an image slot for every frame."
            )
        return tokens


def te(dtype_llama=None, llama_quantization_metadata=None, lm_head=False):
    class QwenImageTEModel(qwen_image.te(dtype_llama, llama_quantization_metadata)):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            if lm_head:
                model_options = {**model_options, "qwen25_7b_model_config": {
                    **model_options.get("qwen25_7b_model_config", {}), "lm_head": True,
                }}
            super().__init__(device=device, dtype=dtype, model_options=model_options)
            config = self.qwen25_7b.transformer.model.config
            if not hasattr(config, "stop_tokens"):
                config.stop_tokens = [151643, 151645]

        def generate(self, tokens, do_sample=True, max_length=256, temperature=1.0,
                     top_k=50, top_p=0.95, min_p=0.0, repetition_penalty=1.0,
                     seed=None, presence_penalty=0.0, mtp=True):
            if isinstance(tokens, dict):
                tokens = next(iter(tokens.values()))
            model = self.qwen25_7b
            tokens_only = [[token[0] for token in row] for row in tokens]
            embeds, _, _, embeds_info = model.process_tokens(tokens_only, model.execution_device)
            position_ids = qwen_vl.qwen2vl_mrope_position_ids(
                embeds_info, embeds.shape[1], embeds.device,
            )
            return model.transformer.generate(
                embeds, do_sample, max_length, temperature, top_k, top_p, min_p,
                repetition_penalty, seed, presence_penalty=presence_penalty,
                position_ids=position_ids,
            )

    return QwenImageTEModel
