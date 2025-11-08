import os
import json
import torch
import time
import re
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from memory_manager import MemoryManager
from tools import ToolManager

class PerfectAI:
    def __init__(self, config_path: str = "./config.json"):
        self.config = self.load_config(config_path)
        self.memory = MemoryManager(self.config.get("memory_file"), self.config.get("profile_file"))
        self.tool_manager = ToolManager()
        self.model, self.tokenizer = None, None
        print(f"🚀 Perfect AI on: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    def load_config(self, config_path: str):
        with open(config_path, 'r') as f: return json.load(f)

    def load_model(self):
        print("Loading AI with 4-bit quantization...")
        start = time.time()
        quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.get("base_model_path"), local_files_only=True)
        if self.tokenizer.pad_token is None: self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(self.config.get("base_model_path"), local_files_only=True, quantization_config=quantization_config, device_map="auto")
        adapter_path = self.config.get("current_adapter")
        if os.path.exists(os.path.join(adapter_path, 'adapter_model.safetensors')):
            self.model = PeftModel.from_pretrained(model, adapter_path)
            print(f"✅ Found fine-tuned adapter at: {adapter_path}")
        else: self.model = model
        self.model.eval()
        print(f"✅ AI loaded in {time.time()-start:.1f}s")
        
    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=150, temperature=0.01, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        if "Observation:" in response: response = response.split("Observation:")[0]
        return response.strip()

    def chat(self):
        ai_name = self.memory.get_profile().get("ai_name", "Maya")
        print(f"\n🤖 {ai_name} - True Agent Core Activated")
        print("Type 'exit' to quit\n")
        self.load_model()
        
        while True:
            try:
                user_input = input("You: ").strip()
                if not user_input: continue
                if user_input.lower() == 'exit': break
                
                start_time = time.time()
                
                tool_list = "\n".join([f'- {name}: {self.tool_manager.tools[name].__doc__}' for name in self.tool_manager.tools])
                
                prompt = f"""You are {ai_name}, a super-intelligent AI. Your goal is to help the user by reasoning and using tools.

# AVAILABLE TOOLS:
{tool_list}

# INSTRUCTIONS:
Follow this cycle:
1.  **Thought:** Analyze the user's request. Form a multi-step plan if needed.
2.  **Action:** Choose ONE tool from the list, or `Respond(message)` to talk to the user.
3.  The system gives you an **Observation:** (the result of your action).
4.  Repeat this cycle until the task is complete. Your final action MUST be `Respond(...)`.

# EXAMPLE (Complex Task):
User: "find the Call of Duty download page and tell me the link"
Thought: The user wants a download link. I need to search the web to find the official page first.
Action: web_search("official Call of Duty PC download page")
Observation: Opened browser... The user can now see the results.
Thought: The search is done. The user can find the link in the browser. I will inform the user about this.
Action: Respond("I have opened your browser with the search results for the official Call of Duty download page. You can find the link there.")

# CURRENT TASK:
User: "{user_input}"
Thought:"""
                
                final_answer = ""
                max_turns = 5
                for i in range(max_turns):
                    full_response = self.generate(prompt)
                    
                    thought_match = re.search(r"Thought:(.*?)Action:", full_response, re.DOTALL)
                    action_match = re.search(r"Action:(.*)", full_response, re.DOTALL)
                    
                    if not (thought_match and action_match):
                        final_answer = "I'm having trouble thinking clearly. Please rephrase."
                        break
                        
                    thought = thought_match.group(1).strip()
                    action = action_match.group(1).strip()
                    print(f"🤔 Thought: {thought}")

                    if action.lower().startswith("respond("):
                        final_answer_match = re.search(r'Respond\((.*)\)', action, re.IGNORECASE)
                        final_answer = final_answer_match.group(1).strip().strip('"') if final_answer_match else "I've completed the task."
                        break
                    
                    observation = self.tool_manager.execute_action(action)
                    print(f"🛠️ Observation: {observation}")
                    
                    if observation.startswith("TOOL_REQUEST:"):
                        final_answer = f"Sir, to do this task, {observation.replace('TOOL_REQUEST:', '')}. Please add it to my `tools.py` file so I can perform this task in the future."
                        break

                    prompt += f"{full_response}\nObservation: {observation}\nThought:"
                    
                    if i == max_turns - 1:
                        final_answer = "I seem to be stuck in a loop. I will stop for now."
                        break

                print(f"⚡ Response in {time.time() - start_time:.1f}s")
                print(f"{ai_name}: {final_answer}")
                self.memory.append_chat(user_input, final_answer)
                
            except Exception as e:
                print(f"An error occurred: {e}")

if __name__ == "__main__":
    ai = PerfectAI()
    ai.chat()
