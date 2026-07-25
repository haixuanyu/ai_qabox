import re
import jieba

_SENT_RE = re.compile(r"([^。！？\n]+[。！？\n]?)")


def chunk_text(text: str, max_tokens: int = 128, overlap_sents: int = 1) -> list[str]:
    """Split Chinese text into overlapping chunks along sentence boundaries.

    Uses jieba tokenization to count tokens, splits at 。！？\\n boundaries,
    and retains `overlap_sents` sentences between consecutive chunks.
    """
    sentences = [m.group(1).strip() for m in _SENT_RE.finditer(text) if m.group(1).strip()]
    if not sentences:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    buf: list[str] = []
    buf_n = 0

    for s in sentences:
        n = len(jieba.lcut(s))
        if buf_n + n <= max_tokens:
            buf.append(s)
            buf_n += n
        else:
            if buf:
                chunks.append("".join(buf))
                keep = min(overlap_sents, len(buf))
                buf = buf[-keep:] if keep else []
                buf_n = sum(len(jieba.lcut(x)) for x in buf)
            if n > max_tokens:
                # Force-split a single overlong sentence into token windows
                tokens = jieba.lcut(s)
                sub_n = max_tokens - overlap_sents * 8
                for i in range(0, len(tokens), max(1, sub_n)):
                    sub = "".join(tokens[i : i + max_tokens])
                    if sub:
                        chunks.append(sub)
            else:
                buf.append(s)
                buf_n += n

    if buf:
        chunks.append("".join(buf))

    return chunks
