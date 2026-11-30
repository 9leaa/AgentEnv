#decode->encode 会改变token序列
import sys
from transformers import AutoTokenizer

path = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(path)

def show(ids):
    return list(zip(ids, tok.convert_ids_to_tokens(ids)))

cases = ["hello", " 2024", "12345", "人工智能", "Hello,world"]
for text in cases:
    canon = tok.encode(text, add_special_tokens=False)          # 正常切分
    for cut in range(1, len(text)):                              # 在每个位置拆开
        ids = (tok.encode(text[:cut], add_special_tokens=False)
               + tok.encode(text[cut:], add_special_tokens=False))  # 非标准切分
        re_ids = tok.encode(tok.decode(ids), add_special_tokens=False)
        if re_ids != ids:
            print(f"{text!r} 在第 {cut} 个字符处拆开")
            print("  原 ids     :", show(ids))
            print("  解码再编码 :", show(re_ids))
            print("  长度", len(ids), "→", len(re_ids))
            break
    else:
        print(f"{text!r}: 没找到不一致的拆法")