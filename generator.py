class Generator:
    def __init__(self, model="google/flan-t5-small", device="cpu", isopenai=False):
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        # Keep the original flag for callers that select a local causal model.
        self.isopenai = isopenai
        model_class = AutoModelForCausalLM if isopenai else AutoModelForSeq2SeqLM
        self.model = model_class.from_pretrained(model)
        self.device = device
        self.model.to(device)
        self.model.eval()

    def generate(self, query, docs, max_new_tokens=200):
        """Accept plain passages or (passage, score) pairs from either retriever."""
        passages = [doc if isinstance(doc, str) else doc[0] for doc in docs]
        if not passages:
            return "I don’t know"
        context = "\n\n".join(passages)
        # Retain instructions and question if the context needs truncation.
        prompt = (
            'Answer only from the context. If the answer is missing, say "I don’t know".\n'
            f"Question: {query}\nContext:\n{context}"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        tokens = outputs[0]
        if self.isopenai:
            # Decoder-only models echo the prompt before the completion.
            tokens = tokens[inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(tokens, skip_special_tokens=True)
