"""Character-level tokenizer for CAT-CTC ASR baselines."""

from __future__ import annotations

import json
from pathlib import Path


class CharacterCTCTokenizer:
    """A simple character vocabulary for CTC training and greedy decoding."""

    BLANK_TOKEN = "<blank>"
    UNK_TOKEN = "<unk>"
    VOCAB_FILENAME = "ctc_vocab.json"
    CONFIG_FILENAME = "ctc_tokenizer_config.json"

    def __init__(self, vocab: list[str], lowercase: bool = False):
        if len(vocab) < 2:
            raise ValueError("CTC vocabulary must include at least blank and unk tokens.")
        if vocab[0] != self.BLANK_TOKEN or vocab[1] != self.UNK_TOKEN:
            raise ValueError(
                "CTC vocabulary must start with ['<blank>', '<unk>']."
            )
        self.vocab = list(vocab)
        self.lowercase = lowercase
        self.token_to_id = {token: idx for idx, token in enumerate(self.vocab)}

    @property
    def blank_token_id(self) -> int:
        return 0

    @property
    def unk_token_id(self) -> int:
        return 1

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def __len__(self) -> int:
        return self.vocab_size

    def normalize(self, text: str) -> str:
        text = str(text)
        if self.lowercase:
            text = text.lower()
        return text

    def encode(self, text: str, max_length: int | None = None) -> list[int]:
        text = self.normalize(text)
        token_ids = [self.token_to_id.get(ch, self.unk_token_id) for ch in text]
        if max_length is not None:
            token_ids = token_ids[:max_length]
        return token_ids

    def decode(self, token_ids: list[int] | tuple[int, ...]) -> str:
        chars = []
        for token_id in token_ids:
            if token_id in {self.blank_token_id, self.unk_token_id}:
                continue
            if 0 <= int(token_id) < self.vocab_size:
                chars.append(self.vocab[int(token_id)])
        return "".join(chars)

    def decode_ctc(self, token_ids: list[int] | tuple[int, ...]) -> str:
        collapsed = []
        prev = None
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id == prev:
                continue
            prev = token_id
            if token_id == self.blank_token_id:
                continue
            collapsed.append(token_id)
        return self.decode(collapsed)

    def save_pretrained(self, save_directory: str | Path):
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / self.VOCAB_FILENAME).write_text(
            json.dumps(self.vocab, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (save_dir / self.CONFIG_FILENAME).write_text(
            json.dumps({"lowercase": self.lowercase}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_pretrained(cls, directory: str | Path):
        load_dir = Path(directory)
        vocab = json.loads((load_dir / cls.VOCAB_FILENAME).read_text(encoding="utf-8"))
        config_path = load_dir / cls.CONFIG_FILENAME
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
        else:
            config = {"lowercase": False}
        return cls(vocab=vocab, lowercase=bool(config.get("lowercase", False)))

    @classmethod
    def build_from_texts(
        cls,
        texts: list[str],
        lowercase: bool = False,
    ):
        charset = set()
        for text in texts:
            value = str(text)
            if lowercase:
                value = value.lower()
            charset.update(value)
        vocab = [cls.BLANK_TOKEN, cls.UNK_TOKEN] + sorted(charset)
        return cls(vocab=vocab, lowercase=lowercase)

    @classmethod
    def build_from_manifests(
        cls,
        manifest_paths: list[str] | tuple[str, ...],
        lowercase: bool = False,
    ):
        texts = []
        for manifest_path in manifest_paths:
            if not manifest_path:
                continue
            with open(manifest_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        texts.append(parts[1])
        if not texts:
            raise ValueError("No text entries found while building the CTC vocabulary.")
        return cls.build_from_texts(texts=texts, lowercase=lowercase)
