"""Qwen-image generation compatibility outside the synced encoder."""

from . import qwen_image


class QwenImageTokenizer(qwen_image.QwenImageTokenizer):
    def tokenize_with_weights(self, text, return_word_ids=False, llama_template=None,
                              images=None, prevent_empty_text=False, image=None, **kwargs):
        images = list(images) if images is not None else []
        if image is not None and not images:
            images = [image[i:i + 1] for i in range(image.shape[0])]
        if llama_template is None and len(images) > 1:
            marker = "<|vision_start|><|image_pad|><|vision_end|>"
            llama_template = self.llama_template_images.replace(marker, marker * len(images), 1)
        return super().tokenize_with_weights(
            text, return_word_ids=return_word_ids, llama_template=llama_template,
            images=images, prevent_empty_text=prevent_empty_text, **kwargs,
        )


def te(dtype_llama=None, llama_quantization_metadata=None):
    class QwenImageTEModel(qwen_image.te(dtype_llama, llama_quantization_metadata)):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            super().__init__(device=device, dtype=dtype, model_options=model_options)
            config = self.qwen25_7b.transformer.model.config
            if not hasattr(config, "stop_tokens"):
                config.stop_tokens = [151643, 151645]

    return QwenImageTEModel
