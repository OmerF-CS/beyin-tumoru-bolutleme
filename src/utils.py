"""Küçük yardımcılar."""


def tqdm(iterable=None, **kwargs):
    """tqdm kuruluysa ilerleme çubuğu, değilse olduğu gibi döndürür."""
    try:
        from tqdm import tqdm as _tqdm
        return _tqdm(iterable, **kwargs)
    except ImportError:
        return iterable
