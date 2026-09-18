"""Uniform final-context budget, without changing native retrieval order."""
def trim_context(text,tokenizer,budget):
    ids=tokenizer.encode(text,add_special_tokens=False)
    if len(ids)<=budget:return text,len(ids),len(ids)
    # Slice the original text at a tokenizer offset; never synthesize a suffix.
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    end=encoded['offset_mapping'][budget-1][1]
    value=text[:end]
    while len(tokenizer.encode(value,add_special_tokens=False))>budget:
        value=value[:-1]
    return value,len(ids),len(tokenizer.encode(value,add_special_tokens=False))
