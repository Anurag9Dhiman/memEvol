from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import os

try:
    import google.generativeai as genai
except ImportError:
    genai = None

class FusionModel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model_provider = getattr(cfg, 'model_provider', 'hf')
        
        if self.model_provider == 'gemini':
            if not genai:
                raise ImportError("google-generativeai not installed. Run: pip install google-generativeai")
            
            api_key = getattr(cfg, 'api_key', None) or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Gemini API key not found. Set it in config or GOOGLE_API_KEY env var.")
            
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(cfg.lm_model)
            self.pipe = None
            
        elif cfg.use_hf_lm:
            import torch
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.lm_model)
            self.lm = AutoModelForCausalLM.from_pretrained(
                cfg.lm_model, 
                torch_dtype=torch.float16,
                device_map="auto"
            )
            self.pipe = pipeline("text-generation", model=self.lm, tokenizer=self.tokenizer)
        else:
            self.pipe = None

    def fuse(self, query, items):
        if self.model_provider == 'gemini':
            try:
                prompt = f"Query: {query}\n\nRelevant Memories:\n" + "\n".join([f"- {it.content} (Trace: {it.trace})" for it in items]) + "\n\nAnswer the query using the memories:"
                response = self.model.generate_content(prompt)
                return response.text
            except Exception as e:
                return f"Error generating response: {e}"
                
        elif self.pipe:
            prompt = "Query: " + query + "\nHints:\n" + "\n".join([it.trace for it in items])
            res = self.pipe(prompt, max_length=128, do_sample=False)[0]['generated_text']
            return res
        else:
            return " || ".join([it.trace for it in items[:3]])