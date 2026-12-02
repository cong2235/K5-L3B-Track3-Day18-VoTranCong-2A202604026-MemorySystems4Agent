from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Stable token estimator shared by both agents: ceil(chars / 4), 0 for blank text."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Persistent profile (User.md)
# ---------------------------------------------------------------------------
_LABEL_TO_KEY = {label: key for key, label in PROFILE_FIELDS.items()}
_LIST_KEYS = ("interests", "response_style")
_PROFILE_TITLE = "# User Profile"


def parse_profile(text: str) -> dict[str, str]:
    """Read `- Label: value` lines of User.md back into {field: value}."""

    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = re.match(r"^\s*-\s*([^:]+):\s*(.+?)\s*$", line)
        if match and match.group(1).strip() in _LABEL_TO_KEY:
            facts[_LABEL_TO_KEY[match.group(1).strip()]] = match.group(2)
    return facts


def render_profile(facts: dict[str, str]) -> str:
    lines = [_PROFILE_TITLE, ""]
    lines += [f"- {PROFILE_FIELDS[key]}: {facts[key]}" for key in PROFILE_FIELDS if facts.get(key)]
    return "\n".join(lines) + "\n"


def _merge_list(old: str, new: str) -> str:
    items: list[str] = []
    for part in (old + ", " + new).split(","):
        part = part.strip()
        if part and part.casefold() not in {i.casefold() for i in items}:
            items.append(part)
    if "3 bullet" in items and "bullet" in items:
        items.remove("bullet")
    return ", ".join(items)


def merge_profile(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Scalar facts are overwritten (latest correction wins); list-like facts are unioned."""

    merged = dict(old)
    for key, value in new.items():
        if key in _LIST_KEYS and merged.get(key):
            merged[key] = _merge_list(merged[key], value)
        else:
            merged[key] = value
    return merged


# Decay policy (B2): only low-stability facts fade; strength needs repetition to last.
DECAYABLE_KEYS = ("interests", "favorite_drink", "favorite_food", "pet")
DECAY_MIN_STRENGTH = 0.25


def fact_strength(entry: dict, turn: int, half_life: int) -> float:
    age = max(0, turn - int(entry["last"]))
    return min(1.0, 0.5 * int(entry["count"])) * 0.5 ** (age / max(1, half_life))


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: one markdown file per user under `root_dir`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        raw = unicodedata.normalize("NFC", str(user_id or "")).strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        slug = re.sub(r"[^\w\-]", "_", raw).strip("_") or "user"
        if slug != raw:  # sanitized ids get a hash so different raw ids never share a file
            slug += "-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        path = (self.root_dir / slug / "User.md").resolve()
        if not path.is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_bytes().decode("utf-8") if path.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))  # bytes: no CRLF translation on Windows
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def update_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Merge `updates` into User.md; leave the file untouched when nothing changes."""

        if not updates:
            return False
        old = self.facts(user_id)
        merged = merge_profile(old, updates)
        if merged == old:
            return False
        self.write_text(user_id, render_profile(merged))
        return True

    # -- Bonus B2: memory decay (deterministic turn clock, sidecar Meta.json) ------------------
    def meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("Meta.json")

    def read_meta(self, user_id: str) -> dict:
        path = self.meta_path(user_id)
        if not path.exists():
            return {"turn": 0, "facts": {}}
        return json.loads(path.read_bytes().decode("utf-8"))

    def tick(self, user_id: str, mentioned: list[str]) -> int:
        """Advance the user's turn clock by one and record which facts were just (re)stated."""

        meta = self.read_meta(user_id)
        meta["turn"] += 1
        for key in mentioned:
            entry = meta["facts"].setdefault(key, {"count": 0, "last": 0})
            entry["count"] += 1
            entry["last"] = meta["turn"]
        path = self.meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(meta, ensure_ascii=False).encode("utf-8"))
        return meta["turn"]

    def decay(self, user_id: str, half_life: int, min_strength: float = DECAY_MIN_STRENGTH) -> list[str]:
        """Forget decayable facts whose strength fell below `min_strength`; return forgotten keys.

        strength = min(1, 0.5 * mentions) * 0.5 ** (turns_since_last_mention / half_life).
        Identity/style fields (name, location, profession, response_style) never decay; they only
        change through corrections, so a still-true core fact is not forgotten by silence.
        """

        meta, facts = self.read_meta(user_id), self.facts(user_id)
        forgotten = []
        for key in DECAYABLE_KEYS:
            entry = meta["facts"].get(key)
            if key in facts and entry and fact_strength(entry, meta["turn"], half_life) < min_strength:
                forgotten.append(key)
        if forgotten:
            self.write_text(user_id, render_profile({k: v for k, v in facts.items() if k not in forgotten}))
            for key in forgotten:
                meta["facts"].pop(key, None)
            self.meta_path(user_id).write_bytes(json.dumps(meta, ensure_ascii=False).encode("utf-8"))
        return forgotten


# ---------------------------------------------------------------------------
# Fact extraction
# ---------------------------------------------------------------------------
_QUESTION_START = re.compile(r"^(nhắc lại|tóm tắt|hãy nhắc|thử nhớ lại|bạn thử nhớ lại|nếu biết thì thử mô tả)", re.I)
_QUESTION_WORDS = re.compile(r"\b(gì|như thế nào|là ai)\b|ở đâu|nhắc lại (?:giúp|cho) mình", re.I)
_NOISE_CLAUSE = re.compile(r"chỉ là|đùa|ví dụ cũ|nơi đi họp|bay ra họp|không phải nơi ở", re.I)
_PRON = r"(?:mình|tôi|em|tớ|anh|chị|con|cháu)"
_STOP = r"(?=\s+(?:nhưng|vì|và|khi|lúc|vào|mỗi|buổi|như|nhé|nha|rồi|cho|mà)\b|[.,;!?]|$)"
_NAME = re.compile(
    rf"(?:\b(?:họ )?tên(?: của)? {_PRON} là|\b{_PRON} tên(?: là)?)\s+([^,.;!?]+?)"
    r"(?=\s+(?:và|nhưng|hiện|đang|ở|sống|làm|nhé|nha|nhá|ạ|đó|chứ|mà|không phải)\b|[,.;!?]|$)",
    re.I,
)
# A clause about someone else ("sếp mình", "bạn của tôi", "vợ mình") is not a fact about the user.
_THIRD_PARTY = re.compile(
    r"\b(?:sếp|bạn thân|bạn|vợ|chồng|bố|mẹ|ba|má|anh trai|chị gái|em trai|em gái|con|đồng nghiệp|người yêu|"
    r"bạn gái|bạn trai|ông|bà|cô|chú|dì|cậu|hàng xóm|khách hàng)\s+(?:của\s+)?(?:mình|tôi|tớ)\b",
    re.I,
)
_FIRST_PERSON = re.compile(r"\b(?:mình|tôi|tớ)\b", re.I)
# Dislikes / negated likes must not become favourites or interests.
_NEGATED_LIKE = re.compile(r"(?:không|chẳng|chả|hết)\s+(?:còn\s+)?(?:thích|mê|uống|ăn)|ghét|chán|dị ứng", re.I)
# Capitalised words right after "mình là": a name, unless it is a job title (checked by the caller).
_NAME_IS = re.compile(
    r"(?i:(?:\bgọi\s+)?(?:mình|tôi|em|tớ))\s+(?i:là)\s+([A-ZĐ][\wÀ-ỹ]*(?:\s+[A-ZĐ][\wÀ-ỹ]*){0,3})"
    r"(?=\s+(?:và|nhé|nha|đang|hiện|ở|sống|làm)\b|[,.;!?]|$)"
)
# Locations: "ở/tại X", or a move verb ("chuyển/dọn ... về/đến/vào X"); "từ X"/"họp ở X"/"không còn ở X" are not.
_LOC_NEGATIVE = re.compile(
    r"(?:không(?:\s+còn)?(?:\s+(?:sống|làm việc))?|(?:họp|công tác|du lịch|chơi))\s+(?:ở|tại)\s*$", re.I
)
_LOC_LEAVE = re.compile(r"(?:từ|rời|khỏi|bỏ)\s*$", re.I)
_LOC_POSITIVE = re.compile(r"(?:ở|tại)\s*$", re.I)
_LOC_MOVE_TO = re.compile(r"(?:về|đến|tới|vào|ra|lên|xuống|sang)\s*$", re.I)
_MOVE = re.compile(r"\b(?:chuyển|dọn|định cư)\b", re.I)
_CAP = r"[A-ZĐ][\wÀ-ỹ]*(?:\s+[A-ZĐ][\wÀ-ỹ]*){0,3}"  # unknown place names: capitalised words
_LOC_GENERIC = re.compile(
    r"(?:sống ở|đang ở|hiện ở|giờ ở|(?:chuyển|dọn)\s+(?:về|đến|tới|vào|ra|lên|xuống)(?:\s+sống)?(?:\s+ở)?)\s+(" + _CAP + ")"
)
_ROLE = re.compile(
    r"\b([A-Za-z][\w+\-]*)\s+(engineer|developer|manager|scientist|designer|analyst|architect|researcher|"
    r"consultant|director|tester|specialist|administrator)\b",
    re.I,
)
_VN_JOBS = (
    "kỹ sư|giáo viên|giảng viên|bác sĩ|dược sĩ|y tá|lập trình viên|nhà phát triển|nhà thiết kế|nhà báo|"
    "nhà nghiên cứu|nghiên cứu viên|luật sư|kế toán|sinh viên|nhân viên|chuyên viên|quản lý|giám đốc|"
    "trưởng phòng|thợ|đầu bếp|tài xế|nông dân|họa sĩ|kiến trúc sư|phóng viên|biên tập viên|freelancer|founder"
)
_ROLE_VN = re.compile(
    r"\b((?:" + _VN_JOBS + r")(?:\s+(?!(?:cho|ở|tại|và|nhưng|chứ|nhé|nha|vì|rồi|từ|nữa|được|thôi|đã|mới|hiện|đang|ạ)\b)"
    r"[\wÀ-ỹ+\-]+){0,3})",
    re.I,
)
_ROLE_NEGATIVE = re.compile(r"không(?:\s+còn)?(?:\s+(?:làm|là))?\s*$", re.I)
_ROLE_POSITIVE = re.compile(r"(?:làm|là|sang|thành|nghề)\s*$", re.I)
_OF_ME = r"(?: của (?:mình|tôi|em|tớ))?"
_DRINK = re.compile(rf"(?:đồ uống|thức uống) yêu thích{_OF_ME} là\s+([^.,;!?]+)", re.I)
_DRINK_LIKE = re.compile(rf"(?:thích|hay|thường|nghiện|mê)\s+uống\s+([^.,;!?]+?){_STOP}", re.I)
_DRINK_WORD = re.compile(
    rf"(?:thích|hay|thường|nghiện|mê)\s+((?:trà|cà phê|cafe|coffee|nước|sinh tố|bia|rượu|sữa)\b[^.,;!?]*?){_STOP}", re.I
)
_FOOD = re.compile(rf"(?:món ăn|đồ ăn) yêu thích{_OF_ME} là\s+([^.,;!?]+)", re.I)
_FOOD_LIKE = re.compile(rf"(?:thích|hay|thường|mê)\s+ăn\s+([^.,;!?]+?){_STOP}", re.I)
_PET = re.compile(
    r"(?:nuôi|có)\s+(?:một\s+|1\s+)?(?:bé\s+|con\s+|chú\s+)?([^.,;!?]*?\btên\s+[^\s.,;!?]+)", re.I
)
_PET_PLAIN = re.compile(
    r"nuôi\s+(?:một\s+|1\s+)?(?:bé\s+|con\s+|chú\s+)([^.,;!?]+?)(?=\s+(?:ở|từ|và|nhưng|vì|rồi|nhé)\b|[.,;!?]|$)", re.I
)
_HOBBY = re.compile(
    r"(?:thích|mê|đam mê|hay)\s+((?:nghe|đọc|xem|chơi|chạy bộ|đi bộ|leo núi|bơi|đá bóng|vẽ|chụp ảnh|du lịch|nấu ăn)\b"
    rf"[^.,;!?]*?){_STOP}",
    re.I,
)
_STYLE_CONTEXT = re.compile(r"trả lời|giải thích|style", re.I)
_STYLE_RULES = (
    ("ngắn gọn", re.compile(r"ngắn gọn|\bngắn\b|\bgọn\b", re.I)),
    ("3 bullet", re.compile(r"3 bullet", re.I)),
    ("bullet", re.compile(r"bullet", re.I)),
    ("ví dụ thực chiến", re.compile(r"ví dụ", re.I)),
    ("trade-off", re.compile(r"trade-off", re.I)),
)
_INTEREST_TRIGGER = re.compile(r"thích|quan tâm|đang ôn|đang học|học thêm", re.I)
_INTEREST_RULES = (
    ("Python", re.compile(r"\bPython\b", re.I)),
    ("AI ứng dụng", re.compile(r"\bAI ứng dụng\b")),
    ("AI agent", re.compile(r"\bAI agent\b")),
    ("AI", re.compile(r"\bAI\b(?! (?:ứng dụng|agent))")),
    ("MLOps", re.compile(r"\bMLOps\b(?! engineer)", re.I)),
    ("RAG", re.compile(r"\bRAG\b")),
    ("machine learning", re.compile(r"machine learning", re.I)),
    ("deep learning", re.compile(r"deep learning", re.I)),
    ("data science", re.compile(r"data science", re.I)),
    ("NLP", re.compile(r"\bNLP\b")),
    ("LLM", re.compile(r"\bLLM\b")),
    ("Java", re.compile(r"\bJava\b")),
    ("JavaScript", re.compile(r"\bJavaScript\b")),
    ("Rust", re.compile(r"\bRust\b")),
    ("SQL", re.compile(r"\bSQL\b")),
    ("Docker", re.compile(r"\bDocker\b")),
    ("Kubernetes", re.compile(r"\bKubernetes\b")),
)


def is_question(sentence: str) -> bool:
    text = normalize_text(sentence)
    return text.endswith("?") or bool(_QUESTION_START.search(text) or _QUESTION_WORDS.search(text))


def _clean(value: str) -> str:
    return normalize_text(value).strip(" .,;:!")


def _extract_location(sentence: str) -> str | None:
    found = None
    for clause in re.split(r"[,;]", sentence):
        if _NOISE_CLAUSE.search(clause):
            continue
        candidates: list[tuple[int, str]] = []
        for name, pos in find_known_locations(clause):
            prefix = clause[:pos]
            if _LOC_NEGATIVE.search(prefix) or _LOC_LEAVE.search(prefix):
                continue
            if _LOC_POSITIVE.search(prefix) or (_MOVE.search(prefix) and _LOC_MOVE_TO.search(prefix)):
                candidates.append((pos, name))
        for match in _LOC_GENERIC.finditer(clause):  # place names outside KNOWN_LOCATIONS
            if not re.search(r"không(?:\s+còn)?\s*$", clause[: match.start()], re.I):
                candidates.append((match.start(1), match.group(1)))
        if candidates:
            found = max(candidates)[1]  # latest mention wins
    return found


def _extract_profession(sentence: str) -> str | None:
    found = None
    for clause in re.split(r"[,;]", sentence):
        if _NOISE_CLAUSE.search(clause):
            continue
        candidates: list[tuple[int, str]] = []
        for match in _ROLE.finditer(clause):
            candidates.append((match.start(), f"{match.group(1)} {match.group(2)}"))
        for match in _ROLE_VN.finditer(clause):
            candidates.append((match.start(), match.group(1).strip()))
        for pos, value in candidates:
            prefix = clause[:pos]
            if _ROLE_NEGATIVE.search(prefix):
                continue
            if _ROLE_POSITIVE.search(prefix):
                found = value
        # `found` keeps the last valid candidate in clause order
    return found


def extract_profile_updates(message: str) -> dict[str, str]:
    """Turn the assertive sentences of `message` into stable profile facts.

    Questions/queries are ignored; corrections ("không còn ở X, giờ ở Y") keep only the new
    value; jokes and meeting venues ("chỉ là câu đùa", "nơi đi họp") never replace real facts.
    Within one message a later sentence overrides an earlier one.
    """

    facts: dict[str, str] = {}
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        # drop clauses whose subject is another person; split likes from dislikes ("thích X nhưng ghét Y")
        clauses, about_other = [], False
        for clause in re.split(r"[,;]|\s+nhưng\s+", sentence):
            if _THIRD_PARTY.search(clause):
                about_other = True  # "Đồng nghiệp mình tên Tuấn, sống ở Hà Nội": the next clause is still Tuấn
            elif about_other and not _FIRST_PERSON.search(clause):
                continue
            else:
                about_other = False
                clauses.append(clause)
        if not clauses:
            continue
        sentence = ", ".join(c.strip() for c in clauses)
        liked = ", ".join(c for c in clauses if not _NEGATED_LIKE.search(c))
        if match := _NAME.search(sentence):
            facts["name"] = _clean(match.group(1))
        elif (match := _NAME_IS.search(sentence)) and not (_ROLE.search(sentence) or _ROLE_VN.search(sentence)):
            facts["name"] = _clean(match.group(1))  # "Mình là Hùng." / "Gọi mình là Hùng."
        if location := _extract_location(sentence):
            facts["location"] = location
        if profession := _extract_profession(sentence):
            facts["profession"] = profession
        if match := (_DRINK.search(liked) or _DRINK_LIKE.search(liked) or _DRINK_WORD.search(liked)):
            facts["favorite_drink"] = _clean(match.group(1))
        if match := (_FOOD.search(liked) or _FOOD_LIKE.search(liked)):
            facts["favorite_food"] = _clean(match.group(1))
        if match := (_PET.search(sentence) or _PET_PLAIN.search(sentence)):
            facts["pet"] = _clean(match.group(1))
        if match := _HOBBY.search(liked):
            facts["interests"] = _merge_list(facts.get("interests", ""), _clean(match.group(1)))
        if _STYLE_CONTEXT.search(sentence):
            styles = [label for label, pattern in _STYLE_RULES if pattern.search(sentence)]
            if styles:
                facts["response_style"] = _merge_list(facts.get("response_style", ""), ", ".join(styles))
        if _INTEREST_TRIGGER.search(liked):
            topics = [label for label, pattern in _INTEREST_RULES if pattern.search(liked)]
            if topics:
                facts["interests"] = _merge_list(facts.get("interests", ""), ", ".join(topics))
    return facts


# ---------------------------------------------------------------------------
# Bonus B1: confidence threshold
# ---------------------------------------------------------------------------
_HEDGE = re.compile(
    r"hình như|có lẽ|chắc là|chắc mình|không chắc|có thể|cân nhắc|dự định|định chuyển|sắp|giả sử|nếu|phân vân|tạm thời",
    re.I,
)
_HEDGE_FIELDS = ("name", "location", "profession", "favorite_drink", "favorite_food", "pet")
_EXPLICIT = {
    "name": re.compile(r"\btên\b", re.I),
    "location": re.compile(r"sống|đang ở|hiện|giờ|chuyển", re.I),
    "profession": re.compile(r"nghề|đang làm|làm|chuyển sang", re.I),
    "favorite_drink": re.compile(r"yêu thích", re.I),
    "favorite_food": re.compile(r"yêu thích", re.I),
}


def fact_confidence(field_name: str, sentence: str) -> float:
    """Heuristic confidence in [0, 1] that `sentence` states a stable fact for `field_name`.

    base 0.75; +0.2 when the sentence uses an explicit marker for the field ("tên mình là",
    "đang sống ở", "yêu thích là", "đang làm"); -0.4 for hedged identity-type facts ("hình như",
    "có lẽ", "nếu", "dự định", ...). Style/interest facts are not hedge-penalised because
    "nếu có thể hãy trả lời ngắn" is still a real preference.
    """

    score = 0.75
    marker = _EXPLICIT.get(field_name)
    if marker and marker.search(sentence):
        score += 0.2
    if field_name in _HEDGE_FIELDS and _HEDGE.search(sentence):
        score -= 0.4
    return round(max(0.0, min(1.0, score)), 2)


def extract_scored_updates(message: str) -> list[tuple[str, str, float]]:
    """(field, value, confidence) for every fact found, sentence by sentence, in order."""

    scored = []
    for sentence in split_sentences(message):
        for field_name, value in extract_profile_updates(sentence).items():
            scored.append((field_name, value, fact_confidence(field_name, sentence)))
    return scored


def extract_confident_updates(message: str, threshold: float = 0.7) -> dict[str, str]:
    """Like `extract_profile_updates`, but drop facts whose confidence is below `threshold`.

    A low-confidence later sentence never overrides an earlier confident one.
    """

    facts: dict[str, str] = {}
    for field_name, value, confidence in extract_scored_updates(message):
        if confidence < threshold:
            continue
        facts = merge_profile(facts, {field_name: value})
    return facts


# ---------------------------------------------------------------------------
# Offline answering (shared by Baseline and Advanced so only the memory scope differs)
# ---------------------------------------------------------------------------
_ASK_RULES = (
    ("name", re.compile(r"\btên\b", re.I)),
    ("location", re.compile(r"\bở\b|nơi ở|nơi sống|sống", re.I)),
    ("profession", re.compile(r"nghề|công việc|làm gì|làm nghề", re.I)),
    ("response_style", re.compile(r"style|phong cách|trả lời", re.I)),
    ("interests", re.compile(r"quan tâm|sở thích|chủ đề", re.I)),
    ("favorite_drink", re.compile(r"đồ uống|thức uống|uống gì", re.I)),
    ("favorite_food", re.compile(r"món ăn|đồ ăn|ăn gì", re.I)),
    ("pet", re.compile(r"nuôi|thú cưng", re.I)),
)
_SUMMARY_ASK = re.compile(r"là ai|tóm tắt|mô tả", re.I)


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Deterministic reply: answer recall questions from `facts`, otherwise acknowledge."""

    sentences = split_sentences(message)
    if not any(is_question(s) for s in sentences):
        return "Mình đã ghi nhận."
    text = " ".join(sentences)
    wanted = [key for key, pattern in _ASK_RULES if pattern.search(text)]
    if _SUMMARY_ASK.search(text):
        wanted += [k for k in ("name", "profession", "interests") if k not in wanted]
    if not wanted:
        return "Bạn muốn mình nhắc lại thông tin nào?"
    parts = [
        f"{PROFILE_FIELDS[key]}: {facts[key]}" if facts.get(key) else f"Chưa có thông tin về {PROFILE_FIELDS[key].lower()}"
        for key in PROFILE_FIELDS
        if key in wanted
    ]
    return "; ".join(parts) + "."


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------
_SNIPPET_CHARS = 60


def _snippet(message: dict[str, str]) -> str:
    return f"{message['role'][:1]}: {normalize_text(message['content'])[:_SNIPPET_CHARS]}"


def _render_summary(facts: dict[str, str], snippets: list[str], folded: int) -> str:
    parts = []
    if facts:
        parts.append("Facts: " + "; ".join(f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in PROFILE_FIELDS if k in facts))
    if folded:
        parts.append(f"Compacted {folded} older messages")
    if snippets:
        parts.append("Earlier: " + " / ".join(snippets))
    return " | ".join(parts)


def _fold(
    facts: dict[str, str], snippets: list[str], messages: list[dict[str, str]], max_items: int
) -> tuple[dict[str, str], list[str]]:
    facts = dict(facts)
    snippets = list(snippets)
    for message in messages:
        if message["role"] == "user":
            facts = merge_profile(facts, extract_confident_updates(message["content"]))
        snippet = _snippet(message)
        if snippet not in snippets:
            snippets.append(snippet)
    return facts, snippets[-max_items:]


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Heuristic summary: stable facts from user messages + short snippets of the last items."""

    facts, snippets = _fold({}, [], messages, max_items)
    return _render_summary(facts, snippets, len(messages))


@dataclass
class CompactMemoryManager:
    """Keep recent messages verbatim; fold older ones into a bounded summary.

    The summary inherits earlier state: facts accumulate across compactions (latest correction
    wins) and only the last few snippets are kept, so it stays short on very long threads.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_snippets: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "facts": {},
                "snippets": [],
                "folded": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        total = estimate_tokens(str(thread["summary"])) + sum(estimate_tokens(m["content"]) for m in messages)
        keep = max(0, self.keep_messages)
        if total <= self.threshold_tokens or len(messages) <= keep:
            return
        older, recent = messages[: len(messages) - keep], messages[len(messages) - keep :]
        facts, snippets = _fold(thread["facts"], thread["snippets"], older, self.max_snippets)  # type: ignore[arg-type]
        thread["facts"], thread["snippets"] = facts, snippets
        thread["folded"] = int(thread["folded"]) + len(older)  # type: ignore[call-overload]
        thread["summary"] = _render_summary(facts, snippets, int(thread["folded"]))  # type: ignore[call-overload]
        thread["messages"] = recent
        thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[call-overload]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[call-overload]
