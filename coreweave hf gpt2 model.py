# Install the required libraries
# pip install transformers

# Import the necessary modules
from transformers import pipeline, set_seed

# Load a pre-trained model and tokenizer
generator = pipeline('text-generation', model='gpt2')
set_seed(42)  # Set a seed for reproducibility

# Define a prompt and generate some text
prompt = "Once upon a time, there was a"
generated_text = generator(prompt, max_length=50, num_return_sequences=1, do_sample=True)[0]['generated_text']
print(generated_text)