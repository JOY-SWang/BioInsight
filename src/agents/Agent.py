from abc import ABC, abstractmethod
from .utils import *

import warnings
warnings.filterwarnings("ignore")

class Agent(ABC):
  def __init__(self, name, model_name, **kwargs):
    self.supported_base_models = ["gpt-4o", "llama3_2", "o4-mini", "gpt-4.1"]
    self.agent_name = name
    self.model_name = model_name
    self.config = kwargs
    self.model = self._load_model(model_name)
    print(f"{self.agent_name} with {model_name} loaded.")
    
  def _load_model(self, model_name):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = self.config.get("cuda_device", "0")
    
    # OpenAI family
    if "gpt" in model_name or "o4" in model_name or "o3" in model_name:
      from openai import OpenAI
      import dotenv
      import httpx

      dotenv.load_dotenv()
      OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
      # Defaults are conservative for slow TLS / HTTP proxies (see httpx.ConnectTimeout).
      connect_s = float(os.getenv("OPENAI_CONNECT_TIMEOUT", "120"))
      read_s = float(os.getenv("OPENAI_READ_TIMEOUT", "600"))
      max_retries = int(os.getenv("OPENAI_MAX_RETRIES", "5"))
      timeout = httpx.Timeout(read_s, connect=connect_s, write=read_s, pool=connect_s)
      client = OpenAI(
          api_key=OPENAI_API_KEY,
          timeout=timeout,
          max_retries=max_retries,
      )
      return client

    # vLLM for opensource models
    elif model_name in self.supported_base_models:
      from vllm import LLM
      llm = LLM(
        model=model_name,
        tokenizer=model_name,
        device="cuda",
        gpu_memory_utilization=0.95,
        tensor_parallel_size=self.config.get("tensor_parallel_size", 1),
      )
      return llm
    
    else:
      raise ValueError(f"Model {model_name} not supported. Supported models: {self.supported_base_models}")

  # Sampling temperature is not sent by default. The gpt-5.6 family rejects
  # any value but its default with HTTP 400, so pinning one here would make the
  # model an argument the pipeline cannot vary -- and varying the model is what
  # the projector-capability arm needs. Every model in the family is left at its
  # own default instead. A caller that needs repeatable output from a model that
  # accepts one -- the benchmark arms on gpt-4o-mini -- passes ``temperature``.

  @staticmethod
  def _chat_max_output_kw(model_name: str):
    """gpt-5+ chat completions require max_completion_tokens; older models use max_tokens.

    GPT-4o / GPT-4o-mini / GPT-5 chat family cap completion tokens at 16,384.
    Passing a larger max_tokens causes HTTP 400 invalid_value.
    """
    if "gpt-5" in model_name:
      return {"max_completion_tokens": 16384}
    if "gpt-4.1" in model_name:
      return {"max_tokens": 8000}
    # gpt-4o, gpt-4o-mini, and other current chat models
    return {"max_tokens": 16384}

  @staticmethod
  def _safe_chat_text(text) -> str:
    """Ensure message strings are JSON-safe (no NUL; valid UTF-8)."""
    if text is None:
      return ""
    s = text if isinstance(text, str) else str(text)
    return s.replace("\x00", "").encode("utf-8", errors="replace").decode("utf-8")

  def _record_usage(self, response):
    """Append this call's token counts to the usage log, if one is configured.

    What a run costs was never measured -- every figure before this was an
    estimate from one replayed stage. The log records counts only: which agent,
    which of its methods made the call, the model, and the tokens. No prompt and
    no output text, so it can be shared without sharing the evidence. A usage
    log that cannot be written must never stop a run that already has its
    answer.
    """
    import json
    import os
    import sys
    path = os.environ.get("BIOINSIGHT_USAGE_LOG")
    usage = getattr(response, "usage", None)
    if not path or usage is None:
      return
    details = getattr(usage, "completion_tokens_details", None)
    record = {
        "agent": getattr(self, "agent_name", ""),
        # The agent method that asked, e.g. revise_coherence: two frames up is
        # the task method, one up is t2t_generate itself.
        "caller": sys._getframe(2).f_code.co_name,
        "model": self.model_name,
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0,
    }
    try:
      with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    except OSError:
      pass

  def t2t_generate(self, user_prompt, system_prompt="You are a helpful assistant."):
    
    model_name = self.model_name
    
    if "gpt" in model_name:
      model = self.model
      sampling = ({} if self.config.get("temperature") is None
                  else {"temperature": self.config["temperature"]})
      response = model.chat.completions.create(
          model=model_name,
          messages=[
              {"role": "system", "content": self._safe_chat_text(system_prompt)},
              {"role": "user", "content": self._safe_chat_text(user_prompt)},
          ],
          **self._chat_max_output_kw(model_name),
          **sampling,
      )
      self._record_usage(response)
      return response.choices[0].message.content.strip()
    
    if "o4" in model_name:
      model = self.model
      response = model.responses.create(
          model=model_name,
          reasoning={"effort": "medium", "summary": "auto"},
          input=[
              {"role": "system", "content": system_prompt},
              {"role": "user", "content": user_prompt}
          ],
      )
      return response.output_text
    
    elif model_name in self.supported_base_models:
      model, processor = self.model
      messages = [
          {"role": "system", "content": system_prompt},
          {"role": "user", "content": [
              {"type": "text", "text": user_prompt}
          ]}
      ]
      input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
      inputs = processor(
          None,
          input_text,
          add_special_tokens=False,
          return_tensors="pt"
          ).to(model.device)

      output = model.generate(**inputs, max_new_tokens=8000)
      response = processor.decode(output[:, inputs["input_ids"].shape[-1]:][0], skip_special_tokens=True)
      return response.strip()
    else:
      raise ValueError(f"Model {model_name} not supported. Supported models: {self.supported_base_models}")
      
  def v2t_generate(self, user_prompt, image_path, system_prompt="You are a helpful assistant."):
      import base64
      
      with open(image_path, "rb") as image_file:
        image_url = base64.b64encode(image_file.read()).decode('utf-8')
      model_name = self.model_name
      
      if "gpt" in model_name:
        model = self.model
        response = model.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": self._safe_chat_text(system_prompt)},
                {"role": "user", "content": [
                      {"type": "text",
                       "text": self._safe_chat_text(user_prompt)},
                      {
                          "type": "image_url",
                          "image_url": {
                              "url": f"data:image/jpeg;base64,{image_url}", },
                      },
                  ]},
            ],
            **self._chat_max_output_kw(model_name),
        )
        return response.choices[0].message.content.strip()
      elif model_name in self.supported_base_models:
        model, processor = self.model
        messages = [
          {"role": "system", "content": system_prompt},
          {"role": "user", "content": [
              {"type": "image"},
              {"type": "text", "text": user_prompt}
          ]}
       ]
      input_img = Image.open(image_path)
      input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
      inputs = processor(
          input_img,
          input_text,
          add_special_tokens=False,
          return_tensors="pt"
      ).to(model.device)
      output = model.generate(**inputs, max_new_tokens=1000)
      response = processor.decode(output[:, inputs["input_ids"].shape[-1]:][0], skip_special_tokens=True)
      return response.strip()
  
  @abstractmethod
  def act(self, *args, **kwargs):
    pass