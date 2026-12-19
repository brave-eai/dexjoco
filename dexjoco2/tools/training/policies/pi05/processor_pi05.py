"""Check the π0.5 prompt length to prevent truncation of the robot state."""

from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors as make_native_processors
from lerobot.processor import ProcessorStepRegistry, TokenizerProcessorStep


@ProcessorStepRegistry.register(name="dexjoco_pi05_tokenizer")
class CheckedTokenizer(TokenizerProcessorStep):
    def _tokenize_text(self, text):
        rows = self.input_tokenizer(text, padding=False, truncation=False)["input_ids"]
        length = max(map(len, rows)) if isinstance(text, list) else len(rows)
        if length > self.max_length:
            raise ValueError(f"PI05 prompt requires {length} tokens, tokenizer_max_length={self.max_length}")
        return super()._tokenize_text(text)


def make_pi05_pre_post_processors(config, dataset_stats=None):
    pre, post = make_native_processors(config, dataset_stats=dataset_stats)
    index = next(i for i, step in enumerate(pre.steps) if isinstance(step, TokenizerProcessorStep))
    step = pre.steps[index]
    pre.steps[index] = CheckedTokenizer(tokenizer=step.input_tokenizer, max_length=step.max_length,
                                        padding_side=step.padding_side, padding=step.padding)
    return pre, post


# LeRobot looks up the processor factory by the registered policy name.
make_pi05_dex_pre_post_processors = make_pi05_pre_post_processors
