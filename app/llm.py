import requests


class OllamaLLM:
    def __init__(
        self,
        model: str = "llama3.2:1b",
        generate_url: str = "http://localhost:11434/api/generate",
    ):
        self.model = model
        self.generate_url = generate_url

    def generate_answer(self, prompt: str) -> str:
        """
        Sends a prompt to Ollama and returns the generated answer.
        """

        response = requests.post(
            self.generate_url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
            },
            timeout=120,
        )

        response.raise_for_status()

        data = response.json()

        return data["response"].strip()