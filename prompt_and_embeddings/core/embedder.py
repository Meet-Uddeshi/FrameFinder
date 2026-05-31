"""
embedder.py -- Text embedding using CLIP ViT-L/14 for vector similarity search.

Loads CLIP ViT-L/14 at MODEL_PATH. Uses get_text_features() which natively outputs
768-d projected vectors (projection_dim=768 in CLIP ViT-L/14 config). Returns a
768-d L2-normalized vector aligned with the pipeline's spatial_embedding (also generated
by CLIP ViT-L/14 get_image_features). temporial embedding comparison is additive.
For BGE-style models, falls back to prefix + mean pooling.

Spell correction:
    Uses pyspellchecker to fix misspelled words before embedding or POS splitting.
    "preson runing" -> "person running" before any further processing.
    Falls back gracefully if pyspellchecker is not installed.

Query expansion (synonyms):
    Uses NLTK WordNet to expand the query with synonyms so segments described with
    different wording still match. E.g. "car" is expanded with "vehicle",
    "automobile". The expanded text is used only for embedding; keyword extraction
    and display use the original query. Falls back to no expansion if NLTK/WordNet
    is not installed.

Split-query embedding (get_split_embeddings):
    Uses spaCy POS (Part-of-Speech) tagging to automatically detect which words in
    the query are verbs/actions (temporial part) and which are nouns/adjectives/objects
    (spatial part). Each part is embedded separately so that:
        spatial_embedding  column is compared against the appearance-focused query
        temporial_embedding column is compared against the action-focused query

    Example: "red car moving fast"
        spaCy POS tags: red=ADJ, car=NOUN, moving=VERB, fast=ADV
        spatial_part  -> "red car"        (ADJ + NOUN)
        temporial_part -> "moving fast"    (VERB + ADV)

    temporial POS tags: VERB, AUX, ADV (adverbs like "fast", "quickly")
    Spatial POS tags:  NOUN, PROPN, ADJ, NUM, DET, and anything else

    If no temporial words are found, both parts use the full query (safe fallback).
    If spaCy is not installed or model load fails, falls back to the full query for both.
"""

import torch
from transformers import AutoModel, AutoTokenizer
import os
import sys

# Ensure config is importable
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from config import settings
from logger import get_logger

logger = get_logger("TextEmbedder")

# BGE retrieval prefix (used only for BGE-style models)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# POS tags that belong to the temporial (action/motion) part of the query.
# VERB  -> action words (running, moving, driving)
# AUX   -> auxiliary verbs (is, was, has)
# ADV   -> adverbs that describe motion (fast, slowly, quickly)
_temporial_POS = {"VERB", "AUX", "ADV"}

# Lazy-loaded spaCy model. Loaded once on first call to split_query().
_spacy_nlp = None

# Lazy-loaded spell checker. Loaded once on first call to correct_spelling().
_spell_checker = None

# Lazy-loaded WordNet for synonym expansion. Loaded on first expand_query_synonyms().
_wordnet_available = None


def _ensure_wordnet():
    """
    Download and ensure NLTK WordNet is available for synonym expansion.
    Sets global _wordnet_available to True/False. Call once before using wordnet.
    """
    global _wordnet_available
    if _wordnet_available is not None:
        return _wordnet_available
    try:
        import nltk
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        _wordnet_available = True
        logger.info("WordNet loaded for query synonym expansion.")
    except Exception as e:
        logger.warning("NLTK WordNet not available for synonym expansion: %s", e)
        _wordnet_available = False
    return _wordnet_available


def expand_query_synonyms(text: str) -> str:
    """
    Expand query with synonyms from NLTK WordNet for better retrieval.
    Each word is looked up in WordNet; synonym lemma names are appended so the
    single embedding captures related wording. Expansion is limited to a few
    synonyms per word to avoid token overflow. Used only for embedding; original
    query is unchanged for keyword extraction and display.
    """
    if not text or not text.strip():
        return text
    if not _ensure_wordnet():
        return text
    try:
        from nltk.corpus import wordnet
        words = text.strip().split()
        out = []
        for w in words:
            key = w.lower()
            syns = set()
            for syn in wordnet.synsets(key):
                for lemma in syn.lemmas():
                    name = lemma.name().replace("_", " ").lower()
                    if name != key and name.isalnum():
                        syns.add(name)
            extras = list(syns)[:4]
            if extras:
                out.append(w + " " + " ".join(extras))
            else:
                out.append(w)
        expanded = " ".join(out)
        if expanded != text:
            logger.debug("Query expansion: '%s' -> '%s'", text, expanded)
        return expanded
    except Exception as e:
        logger.debug("Synonym expansion failed, using original query: %s", e)
        return text


def _load_spell_checker():
    """
    Load pyspellchecker lazily on first use.

    Falls back gracefully if pyspellchecker is not installed, in which case
    correct_spelling() returns the original text unchanged.

    Returns:
        SpellChecker instance, or None if unavailable.
    """
    global _spell_checker
    if _spell_checker is not None:
        return _spell_checker
    try:
        from spellchecker import SpellChecker
        _spell_checker = SpellChecker()
        logger.info("Spell checker (pyspellchecker) loaded.")
    except ImportError:
        logger.warning(
            "pyspellchecker not installed. Run: pip install pyspellchecker. "
            "Spell correction will be skipped."
        )
        _spell_checker = None
    return _spell_checker


def correct_spelling(text: str) -> str:
    """
    Correct misspelled words in the query text using pyspellchecker.

    Each word is checked individually. Misspelled words are replaced with the
    most likely correct spelling. Words that are already correct, or are proper
    nouns / abbreviations not in the dictionary, are left unchanged.

    Examples:
        "preson runing"  -> "person running"
        "red cra"        -> "red car"
        "persn on phne"  -> "person on phone"

    Falls back to the original text if pyspellchecker is unavailable.

    Args:
        text: Raw query string from the user.

    Returns:
        Spell-corrected query string.
    """
    spell = _load_spell_checker()
    if spell is None:
        return text

    words = text.strip().split()
    corrected_words = []
    for word in words:
        # get_candidates() returns possible corrections; correction() picks the best one.
        candidate = spell.correction(word)
        # Use original word if no correction found (e.g. proper nouns).
        corrected_words.append(candidate if candidate else word)

    corrected = " ".join(corrected_words)
    if corrected != text:
        logger.info(f"Spell correction: '{text}' -> '{corrected}'")
    return corrected


def _load_spacy():
    """
    Load the spaCy English model lazily on first use.

    Tries en_core_web_sm first (smallest, fastest). Falls back gracefully
    if spaCy is not installed or the model has not been downloaded, in which
    case split_query() will return the full query for both parts.

    Returns:
        spaCy Language object, or None if unavailable.
    """
    global _spacy_nlp
    if _spacy_nlp is not None:
        return _spacy_nlp
    try:
        import spacy
        _spacy_nlp = spacy.load("en_core_web_sm")
        logger.info("spaCy POS tagger loaded (en_core_web_sm).")
    except OSError:
        # Model not downloaded. Log instructions and fall back.
        logger.warning(
            "spaCy model 'en_core_web_sm' not found. "
            "Run: python -m spacy download en_core_web_sm. "
            "Falling back to full-query for both spatial and temporial embeddings."
        )
        _spacy_nlp = None
    except ImportError:
        logger.warning(
            "spaCy not installed. Run: pip install spacy. "
            "Falling back to full-query for both spatial and temporial embeddings."
        )
        _spacy_nlp = None
    return _spacy_nlp


def _device():
    """Resolve device string from settings (gpu -> cuda, fallback to cpu if no GPU)."""
    d = getattr(settings, "DEVICE", "gpu").strip().lower()
    if d == "gpu":
        d = "cuda"
    if d.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return d


def _mean_pool(last_hidden_state, attention_mask):
    """Mean pooling over token embeddings, ignoring padding. Returns (batch, hidden_size)."""
    mask = attention_mask.unsqueeze(-1).float()
    sum_emb = (last_hidden_state * mask).sum(dim=1)
    sum_mask = mask.sum(dim=1).clamp(min=1e-9)
    return sum_emb / sum_mask

def _is_clip_style_model(model):
    """Return True if model has get_text_features (CLIP/X-CLIP family)."""
    if hasattr(model, "get_text_features"):
        return True
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    return model_type in ("clip", "x_clip", "clip_text_model")


def _extract_tensor(out):
    """
    Extract a plain tensor from a model output that may be a ModelOutput object
    (e.g. BaseModelOutputWithPooling from X-CLIP get_text_features) or a raw tensor.
    Tries pooler_output first, then last_hidden_state CLS token.
    """
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0, :]
    raise RuntimeError("Cannot extract tensor from model output: %s" % type(out))


class TextEmbedder:
    def __init__(self):
        logger.info("Loading Text Encoder from %s ...", settings.MODEL_PATH)
        self.device = _device()
        try:
            if not os.path.isdir(settings.MODEL_PATH):
                raise FileNotFoundError("Model directory not found: %s" % settings.MODEL_PATH)

            self.tokenizer = AutoTokenizer.from_pretrained(
                settings.MODEL_PATH, local_files_only=True
            )
            self.model = AutoModel.from_pretrained(
                settings.MODEL_PATH, local_files_only=True
            )
            self.model.to(self.device)
            self.model.eval()

            self._is_clip = _is_clip_style_model(self.model)
            if self._is_clip:
                logger.info("Text Encoder (CLIP ViT-L/14) loaded successfully (768-d native).")
            else:
                logger.info("Text Encoder (BGE-style) loaded successfully (mean-pool path).")

            # Pre-load spaCy and spell checker so the first search request is not slow.
            _load_spacy()
            _load_spell_checker()

        except Exception as e:
            logger.error("Failed to load model: %s", e)
            raise

    def get_embedding(self, text: str):
        """
        Encode text into a 768-dimensional L2-normalized vector.
        For CLIP-family models uses get_text_features().
        For BGE-style models uses retrieval prefix + mean pooling.
        """
        try:
            if self._is_clip:
                return self._get_embedding_clip(text)
            return self._get_embedding_bge(text)
        except Exception as e:
            logger.error("Embedding generation failed: %s", e)
            raise

    def split_query(self, query_text: str):
        """
        Split a natural-language query into a spatial part and a temporial part
        using spaCy Part-of-Speech (POS) tagging.

        spaCy automatically detects word roles in the sentence:
            temporial words (VERB, AUX, ADV) -> action/motion part
            Spatial words  (NOUN, PROPN, ADJ, NUM, DET, other) -> appearance/object part

        Examples:
            "red car moving fast"
                red    ADJ  -> spatial
                car    NOUN -> spatial
                moving VERB -> temporial
                fast   ADV  -> temporial
                Result: spatial="red car", temporial="moving fast"

            "person running on road"
                person NOUN -> spatial
                running VERB -> temporial
                on     ADP  -> spatial (preposition)
                road   NOUN -> spatial
                Result: spatial="person on road", temporial="running"

            "blue sky"  (no verbs/adverbs)
                -> spatial="blue sky", temporial="blue sky" (full query fallback)

        Falls back to full query for both parts if spaCy is unavailable.

        Args:
            query_text: Raw user query string.

        Returns:
            Tuple (spatial_part, temporial_part) where each is a non-empty string.
        """
        nlp = _load_spacy()

        # If spaCy is unavailable, use full query for both (safe fallback).
        if nlp is None:
            logger.debug(f"spaCy unavailable, using full query for both parts: '{query_text}'")
            return query_text, query_text

        doc = nlp(query_text.strip())

        spatial_tokens = []
        temporial_tokens = []

        for token in doc:
            if token.is_space:
                continue
            if token.pos_ in _temporial_POS:
                temporial_tokens.append(token.text)
            else:
                spatial_tokens.append(token.text)

        spatial_part = " ".join(spatial_tokens).strip() if spatial_tokens else query_text
        temporial_part = " ".join(temporial_tokens).strip() if temporial_tokens else query_text

        logger.debug(
            f"Query split (spaCy POS): '{query_text}' "
            f"-> spatial='{spatial_part}', temporial='{temporial_part}'"
        )
        return spatial_part, temporial_part

    def get_split_embeddings(self, query_text: str):
        """
        Generate two separate 768-d embeddings from a query using spaCy POS splitting:
            - spatial_vector:  embedding of the spatial part (objects/scene/appearance)
            - temporial_vector: embedding of the temporial part (actions/motion)

        Each vector is L2-normalized and ready for comparison against the respective
        DB columns (spatial_embedding and temporial_embedding).

        If the query has no action words (no VERB/ADV), both vectors are identical
        (full query embedding), which is safe and equivalent to the old behaviour.

        Args:
            query_text: Raw user query string.

        Returns:
            Tuple (spatial_vector, temporial_vector) where each is a list of 768 floats.
        """
        # Step 1: Fix spelling before any further processing.
        query_text = correct_spelling(query_text)
        # Step 2: Expand with synonyms for embedding only (better recall).
        query_for_embed = expand_query_synonyms(query_text)
        spatial_part, temporial_part = self.split_query(query_for_embed)
        spatial_vector = self.get_embedding(spatial_part)
        # Avoid running the model twice when both parts are the same text.
        if spatial_part == temporial_part:
            temporial_vector = spatial_vector
        else:
            temporial_vector = self.get_embedding(temporial_part)
        logger.info(
            f"Split embeddings: spatial='{spatial_part}', temporial='{temporial_part}'"
        )
        return spatial_vector, temporial_vector

    def _get_embedding_clip(self, text: str):
        """
        Encode text with CLIP ViT-L/14 text encoder; returns 768-d L2-normalized vector.

        get_text_features() returns a plain (1, 768) tensor. _extract_tensor() handles
        both plain tensors and ModelOutput objects. Falls back to text_model +
        text_projection path if dimensions are unexpected.
        """
        inputs = self.tokenizer(
            [text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self.device)

        need_dim = getattr(settings, "VECTOR_DIM", 768)

        with torch.no_grad():
            raw_out = self.model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            text_embeds = _extract_tensor(raw_out)

            if text_embeds.shape[-1] != need_dim:
                if hasattr(self.model, "text_model") and hasattr(self.model, "text_projection"):
                    text_out = self.model.text_model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        return_dict=True,
                    )
                    pooled = getattr(text_out, "pooler_output", None)
                    if pooled is None:
                        pooled = text_out.last_hidden_state[:, 0, :]
                    text_embeds = self.model.text_projection(pooled)
                else:
                    raise RuntimeError(
                        "Text embedding dim %d != VECTOR_DIM %d and no fallback path available."
                        % (text_embeds.shape[-1], need_dim)
                    )

            # L2-normalize to match how pipeline embeddings are stored.
            norm = text_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            text_embeds = text_embeds / norm

        return text_embeds[0].cpu().tolist()

    def _get_embedding_bge(self, text: str):
        """Encode text with BGE: retrieval prefix + mean pooling over last hidden state."""
        prefixed = BGE_QUERY_PREFIX + text
        inputs = self.tokenizer(
            [prefixed],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
        return pooled[0].cpu().tolist()
