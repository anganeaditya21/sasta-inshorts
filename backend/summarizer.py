"""
Summarization Engine: Interfaces with fine-tuned BART model.
Provides fast cached inference with length-controlled beam search decoding.
"""

import os
import sys
import torch
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

class SummarizationService:
    def __init__(self, model_dir: str = "models/bart_news_summary"):
        self.model_dir = model_dir
        self.device = torch.device("cpu")
        self.tokenizer = None
        self.model = None
        self._is_loaded = False

    def load_model(self):
        if self._is_loaded:
            return
        
        from transformers import BartForConditionalGeneration, BartTokenizer
        if os.path.exists(self.model_dir):
            print(f"Loading summarization model from {self.model_dir}...", flush=True)
            self.tokenizer = BartTokenizer.from_pretrained(self.model_dir)
            self.model = BartForConditionalGeneration.from_pretrained(self.model_dir).to(self.device)
            self.model.eval()
            self._is_loaded = True
            print("Model successfully loaded into memory.", flush=True)
        else:
            print(f"Warning: {self.model_dir} not found. Running in fallback mode.", flush=True)

    def is_ready(self) -> bool:
        return self._is_loaded

    def summarize(self, text: str, min_length: int = 50, max_length: int = 80, length_penalty: float = 1.0) -> str:
        text = text.strip()
        if not text:
            return ""

        if not self._is_loaded:
            self.load_model()

        if self.model is not None and self.tokenizer is not None:
            inputs = self.tokenizer(
                [text],
                max_length=512,
                truncation=True,
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                summary_ids = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    num_beams=4,
                    min_length=min_length,
                    max_length=max_length,
                    length_penalty=length_penalty,
                    no_repeat_ngram_size=3,
                    early_stopping=True
                )

            summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
            
            # Post-processing: ensure clean terminal punctuation
            if summary and not summary.endswith(('.', '!', '?', '"', "'")):
                # Check if there is an earlier sentence boundary
                last_period = max(summary.rfind('.'), summary.rfind('!'), summary.rfind('?'))
                if last_period > len(summary) * 0.6:
                    summary = summary[:last_period + 1]
                else:
                    summary += "."
            return summary
        else:
            # Fallback heuristic: Lead-3
            sents = nltk.sent_tokenize(text)
            return " ".join(sents[:3]) if sents else text[:250]

# Singleton instance
summarizer_service = SummarizationService()
