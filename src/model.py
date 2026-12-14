"""The model is a small GPT-2 from Hugging Face."""

import copy

from transformers import GPT2Config, GPT2LMHeadModel

import tokenizer


def positions_from_mask(module, args, kwargs):
    """Number positions from the first real token, not from the first padding token."""
    mask = kwargs.get("attention_mask")
    # While generating with a cache, transformers already passes the right positions.
    if mask is not None and kwargs.get("position_ids") is None and kwargs.get("past_key_values") is None:
        kwargs["position_ids"] = (mask.cumsum(dim=-1) - 1).clamp(min=0)
    return args, kwargs


class LeftPaddedGPT2(GPT2LMHeadModel):
    """GPT-2 that handles prompts padded on the left.

    The fix is a hook on the inner transformer because TRL's training pass calls
    self.transformer directly and never runs this class's forward().
    """

    def __init__(self, config):
        super().__init__(config)
        self.transformer.register_forward_pre_hook(positions_from_mask, with_kwargs=True)


def new_model(vocab_size, n_layers=6, n_heads=8, embed_dim=512, context_length=1024):
    config = GPT2Config(
        vocab_size=vocab_size,
        n_layer=n_layers,
        n_head=n_heads,
        n_embd=embed_dim,
        n_positions=context_length,
        # No dropout: GRPO compares the model's probabilities before and after an update.
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        pad_token_id=tokenizer.PAD_ID,
        bos_token_id=tokenizer.BOS_ID,
        eos_token_id=tokenizer.EOS_ID,
    )
    return GPT2LMHeadModel(config)


def with_new_vocabulary(old_model, vocab_size):
    """A copy of the model with fresh token embeddings for a different vocabulary.
    All other weights are kept. Used when moving from NCA data to text."""
    config = copy.deepcopy(old_model.config)
    config.vocab_size = vocab_size
    model = GPT2LMHeadModel(config)

    vocabulary_weights = {"transformer.wte.weight", "lm_head.weight"}
    kept = {name: weight for name, weight in old_model.state_dict().items()
            if name not in vocabulary_weights}
    model.load_state_dict(kept, strict=False)
    return model
