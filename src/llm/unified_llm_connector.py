import os
from litellm import completion
from dotenv import load_dotenv,find_dotenv

load_dotenv(find_dotenv())


class LLMConnector:
    def __init__(self, model_str:str):
        self.service_provider = model_str.split(";")[0]
        self.model_name = model_str.split(";")[1]
        self.llm_base_url = os.getenv('LLM_BASE_URL',None)

        if self.service_provider.lower() == 'azure':
            # Set environment variables for LiteLLM
            os.environ["AZURE_API_KEY"] = os.getenv("AZURE_KEY")
            os.environ["AZURE_API_BASE"] = os.getenv("AZURE_OPENAI_ENDPOINT")
        elif self.service_provider.lower() == 'google':
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv("GOOGLE_VERTEX_CREDENTIAL")
            os.environ["VERTEX_PROJECT"] = os.getenv("GOOGLE_VERTEX_PROJECT")
            os.environ["VERTEX_LOCATION"] = os.getenv("GOOGLE_VERTEX_LOCATION")
        else:
            pass

    def _generate_litellm_model_name(self):
        if self.service_provider.lower() == 'azure':
            return f'{self.service_provider.lower()}/{self.model_name.lower()}'
        elif self.service_provider.lower() == 'google':
            return f'vertex_ai/{self.model_name.lower()}'
        elif self.service_provider.lower() == 'ollama':
            return f'ollama/{self.model_name.lower()}'
        else:
            return None

    def chat_completion(self, messages: list): 
        model = self._generate_litellm_model_name()
        if (self.llm_base_url is not None) and (self.service_provider.lower() == 'ollama'):
            response = completion(
            model=model,
            messages=messages,
            base_url=self.llm_base_url
            )
        else:
            response = completion(
                model=model,
                messages=messages
            )
        return response.choices[0].message.content