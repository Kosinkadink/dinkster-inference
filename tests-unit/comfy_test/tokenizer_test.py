from pathlib import Path

from dinkster_inference.text_encoders import tokenizer


ENCODERS = Path(tokenizer.__file__).parent


def test_hydit_bert_tokenizer():
    bert = tokenizer.BertTokenizer.from_pretrained(ENCODERS / "hydit_clip_tokenizer")
    assert bert("")["input_ids"] == [101, 102]
    ids = bert('CAF\xc9\t\u4e16\u754c [MASK] \U0001f63a!?')["input_ids"]
    assert ids == [101, 8377, 686, 4518, 103, 100, 106, 136, 102]
    assert bert.decode(ids) == '[CLS] cafe \u4e16 \u754c [MASK] [UNK]!? [SEP]'
    assert bert.decode(ids, skip_special_tokens=True) == 'cafe \u4e16 \u754c!?'


def test_byt5_bytes_and_sentinels():
    byt5 = tokenizer.ByT5Tokenizer.from_pretrained(ENCODERS / "byt5_tokenizer")
    assert byt5("")["input_ids"] == [1]
    ids = byt5('\xe9 <pad><unk><extra_id_0>\u732b<extra_id_124></s>')["input_ids"]
    assert ids == [198, 172, 35, 0, 2, 259, 234, 143, 174, 383, 1]
    assert byt5.decode(ids) == '\xe9 <pad><unk><extra_id_0>\u732b<extra_id_124></s>'
    assert byt5.decode(ids, skip_special_tokens=True) == '\xe9 <extra_id_0>\u732b<extra_id_124>'
