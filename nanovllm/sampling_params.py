from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    truncate_prompt_tokens: int | None = None

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
        limit = self.truncate_prompt_tokens
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("truncate_prompt_tokens must be a positive integer or None")
