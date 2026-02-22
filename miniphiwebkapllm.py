# Install required libraries (run these in terminal first):
# pip install torch==2.1.2
# pip install transformers==4.36.2
# pip install requests==2.31.0
# pip install beautifulsoup4==4.12.3
# pip install accelerate==0.26.1

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import requests
from bs4 import BeautifulSoup
import time

def initialize_model():
    """Initialize the Phi-2 model and tokenizer"""
    print("Loading model and tokenizer (this may take a few minutes)...")
    
    model_name = "microsoft/phi-2"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map=None
    )
    
    model = model.to('cpu')
    return model, tokenizer

def scrape_website(url):
    """Scrape text content from a given URL"""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, "html.parser")
        
        for script in soup(["script", "style"]):
            script.decompose()
            
        text_elements = soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'article'])
        website_text = "\n".join(element.get_text().strip() for element in text_elements)
        
        website_text = " ".join(website_text.split())
        return website_text
        
    except Exception as e:
        print(f"Error scraping website: {e}")
        return ""

def generate_response(model, tokenizer, prompt, max_length=500):
    """Generate a response using the model"""
    try:
        # Format the prompt
        formatted_prompt = f"Based on the following text, please answer the question.\n\nText: {prompt}\n\nAnswer:"
        
        # Tokenize input
        inputs = tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = inputs['input_ids'].to('cpu')  # Changed this line
        attention_mask = inputs['attention_mask'].to('cpu')  # Added attention mask
        
        # Generate with strict limits for memory management
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_length=max_length,
                num_beams=1,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response.split("Answer:")[-1].strip()
        
    except Exception as e:
        print(f"Error generating response: {e}")
        return "Sorry, I couldn't generate a response."

def main():
    print("Initializing Mini LLM with Phi-2 model...")
    
    try:
        model, tokenizer = initialize_model()
    except Exception as e:
        print(f"Error initializing model: {e}")
        return
    
    while True:
        url = input("\nEnter the URL to analyze (or 'quit' to exit): ")
        if url.lower() == 'quit':
            break
            
        print("Scraping website content...")
        website_text = scrape_website(url)
        if not website_text:
            continue
            
        print("\nWebsite content loaded! You can now ask questions about it.")
        
        while True:
            question = input("\nEnter your question (or 'new' for new URL, 'quit' to exit): ")
            if question.lower() == 'new':
                break
            if question.lower() == 'quit':
                return
                
            print("\nGenerating response...")
            start_time = time.time()
            
            # Reduced context size even further for stability
            combined_prompt = f"{website_text[:1500]}\n\nQuestion: {question}"
            
            response = generate_response(model, tokenizer, combined_prompt)
            
            print(f"\nResponse (generated in {time.time() - start_time:.2f} seconds):")
            print(response)

if __name__ == "__main__":
    main()