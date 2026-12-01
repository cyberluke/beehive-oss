from __future__ import annotations

from .base import ModelBase, TextModel, gguf, logger


@ModelBase.register("AionInstructForCausalLM")
@ModelBase.example("microsoft/Aion-1.0-Instruct-2.3B")
class AionModel(TextModel):
    """Microsoft Aion Instruct: Qwen3-style dense decoder with hybrid sliding/full attention."""

    model_arch = gguf.MODEL_ARCH.AION

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        layer_types = list(self.hparams["layer_types"])
        if len(layer_types) != self.block_count:
            raise ValueError(
                f"aion: layer_types has {len(layer_types)} entries but the model has {self.block_count} layers"
            )

        self.gguf_writer.add_sliding_window(self.hparams["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in layer_types])
        logger.info(
            f"gguf: sliding window pattern = {layer_types.count('sliding_attention')} of {len(layer_types)} layers"
        )
