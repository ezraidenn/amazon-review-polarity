"""Small helpers that keep the code working across transformers releases."""


def dtype_kwargs(dtype) -> dict:
    """`from_pretrained` keyword for the weights dtype (`dtype` since 4.56, `torch_dtype` before)."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}
